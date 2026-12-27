import asyncio
import hashlib
from fractions import Fraction
from io import BytesIO
from types import SimpleNamespace

import pytest
import torch
from aiohttp import web
from aiohttp.test_utils import TestServer
from PIL import Image

from comfy.cli_args import args

if not torch.cuda.is_available():
    args.cpu = True

import comfy.model_management as mm  # noqa: E402
import execution  # noqa: E402
import nodes  # noqa: E402
from comfy_api.latest import InputImpl, Types, io  # noqa: E402
from comfy_api_nodes import (  # noqa: E402
    nodes_anthropic,
    nodes_bytedance,
    nodes_ideogram,
    nodes_meta,
    nodes_openai,
    nodes_pruna,
    nodes_topaz,
)
from comfy_api_nodes.apis.anthropic import AnthropicMessagesResponse  # noqa: E402
from comfy_api_nodes.apis.ideogram import IdeogramLayerizeResponse  # noqa: E402
from comfy_api_nodes.apis.openai import OpenAIResponse  # noqa: E402
from comfy_api_nodes.apis.topaz import Resolution  # noqa: E402
from comfy_api_nodes.util import client, svg_layering, upload_helpers  # noqa: E402
from comfy_api_nodes.util._helpers import sleep_with_interrupt  # noqa: E402
from comfy_api_nodes.util.common_exceptions import ProcessingInterrupted  # noqa: E402
from server import PromptServer  # noqa: E402

NODE = type("Node", (), {"hidden": SimpleNamespace(
    unique_id="1", auth_token_comfy_org=None, api_key_comfy_org="key", comfy_usage_source=None
)})


@pytest.fixture(autouse=True)
def clean_state(monkeypatch):
    monkeypatch.setattr(PromptServer, "instance", SimpleNamespace(send_progress_text=lambda *a, **k: None), raising=False)
    yield
    mm.interrupt_current_processing(False)


def returns(value=None):
    async def stub(*args, **kwargs):
        return value
    return stub


def with_server(monkeypatch, handler, call, timeout=8):
    """Answer every request with `handler` while awaiting `call()`."""
    async def run():
        app = web.Application()
        app.router.add_route("*", "/{path:.*}", handler)
        async with TestServer(app, shutdown_timeout=0.1) as server:
            monkeypatch.setattr(args, "comfy_api_base", str(server.make_url("/")))
            return await asyncio.wait_for(call(), timeout)
    return asyncio.run(run())


def test_cancelled_partner_node_ends_the_prompt_as_interrupted(monkeypatch):
    class Waiting(io.ComfyNode):
        @classmethod
        def define_schema(cls):
            return io.Schema(node_id="Waiting", inputs=[], outputs=[], is_output_node=True)

        @classmethod
        async def execute(cls):
            mm.interrupt_current_processing()
            await sleep_with_interrupt(5, cls)

    monkeypatch.setitem(nodes.NODE_CLASS_MAPPINGS, "Waiting", Waiting)
    server = SimpleNamespace(client_id=None, last_node_id=None, send_sync=lambda *a: None)
    executor = execution.PromptExecutor(server, cache_args={"ram": 0, "ram_inactive": 0})
    run = asyncio.run(executor.execute_async({"1": {"class_type": "Waiting", "inputs": {}}}, "p", {}, ["1"]))
    assert not run.success
    assert [event for event, _ in run.status_messages if event.startswith("execution_")][-1] == "execution_interrupted"


def test_cancel_stops_a_hanging_status_poll_and_the_provider_task(monkeypatch):
    requests = []

    async def handler(request):
        requests.append(request.path)
        if request.path == "/status":
            mm.interrupt_current_processing()
            await asyncio.sleep(60)
        return web.json_response({})

    with pytest.raises(ProcessingInterrupted):
        with_server(monkeypatch, handler, lambda: client.poll_op_raw(
            NODE, client.ApiEndpoint("/status"), status_extractor=lambda r: r["status"],
            cancel_endpoint=client.ApiEndpoint("/cancel", "POST"),
        ))
    assert requests == ["/status", "/cancel"]


def test_cancel_stops_the_download_of_a_json_answer(monkeypatch):
    async def handler(request):
        response = web.StreamResponse(headers={"Content-Type": "application/json"})
        await response.prepare(request)
        await response.write(b'{"image": "')
        mm.interrupt_current_processing()
        await asyncio.sleep(60)

    with pytest.raises(ProcessingInterrupted):
        with_server(monkeypatch, handler, lambda: client.sync_op_raw(NODE, client.ApiEndpoint("/image", "POST"), data={}))


def test_cancel_while_a_job_is_submitted_still_cancels_the_provider_task(monkeypatch):
    requests = []

    async def handler(request):
        requests.append((request.method, request.path))
        if request.method == "POST":
            await asyncio.sleep(0.2)  # after the first interrupt check of the request
            mm.interrupt_current_processing()
        return web.json_response({"request_id": "job", "status": "IN_PROGRESS"})

    with pytest.raises(ProcessingInterrupted):
        with_server(monkeypatch, handler, lambda: client.router_op_raw(NODE, "m", data={}))
    assert requests[0] == ("POST", "/v2/models/m/requests")
    assert requests[-1] == ("PUT", "/v2/models/m/requests/job/cancel")


def short_video():
    data = BytesIO()
    InputImpl.VideoFromComponents(Types.VideoComponents(images=torch.zeros(2, 64, 64, 3), frame_rate=Fraction(24))).save_to(data)
    return InputImpl.VideoFromFile(data)


TOPAZ_UPLOADS = {
    "video job": lambda video: nodes_topaz._run_video_job(
        NODE, video.get_stream_source(), video, [], Resolution(width=64, height=64), 24
    ),
    "V1": lambda video: nodes_topaz.TopazVideoEnhance.execute.__func__(NODE, video, False, "", "", interpolation_enabled=True),
    "V2": lambda video: nodes_topaz.TopazVideoEnhanceV2.execute.__func__(
        NODE, video, {"upscaler_model": "Starlight Precise 2.5", "upscaler_resolution": "FullHD (1080p)"},
        {"interpolation_model": "Disabled"},
    ),
}


@pytest.mark.parametrize("start", TOPAZ_UPLOADS.values(), ids=TOPAZ_UPLOADS)
def test_cancel_stops_a_topaz_upload(monkeypatch, start):
    async def handler(request):
        if request.method == "PUT":
            mm.interrupt_current_processing()
            await asyncio.sleep(60)
        return web.json_response({"requestId": "r", "uploadId": "u", "urls": [str(request.url.with_path("/upload"))]})

    video = short_video()
    with pytest.raises(ProcessingInterrupted):
        with_server(monkeypatch, handler, lambda: start(video))


@pytest.fixture
def seedance(monkeypatch):
    """Run the Seedance reference node and return the uploaded images and the prompt that would be sent."""
    def run(batches, model="Seedance 2.0"):
        uploads, requests = [], []

        async def upload(cls, image, **kwargs):
            uploads.append(image)
            return f"asset://{len(uploads)}"

        async def submit(cls, endpoint, data=None, **kwargs):
            requests.append(data)
            return SimpleNamespace(id="task")

        monkeypatch.setattr(nodes_bytedance, "_seedance_virtual_library_upload_image_asset", upload)
        monkeypatch.setattr(nodes_bytedance, "_resolve_reference_assets", returns(({"a": "asset://a"}, {}, {})))
        monkeypatch.setattr(nodes_bytedance, "sync_op", submit)
        monkeypatch.setattr(nodes_bytedance, "poll_op", returns(SimpleNamespace(content=SimpleNamespace(video_url="u"))))
        monkeypatch.setattr(nodes_bytedance, "download_url_to_video_output", returns())
        hidden = SimpleNamespace(dynprompt=None, unique_id="1")
        monkeypatch.setattr(nodes_bytedance.ByteDance2ReferenceNodeV2, "hidden", hidden)
        asyncio.run(nodes_bytedance.ByteDance2ReferenceNodeV2.execute({
            "model": model, "prompt": "asset1 waves", "resolution": "720p", "ratio": "16:9", "duration": 5,
            "generate_audio": False, "reference_assets": {"asset_1": "a"},
            "reference_images": {f"image_{i}": batch for i, batch in enumerate(batches, 1)},
        }, 0, False))
        return uploads, requests[0].content
    return run


def test_seedance_sends_every_image_of_a_reference_batch(seedance):
    batch, single = torch.rand(3, 300, 300, 3), torch.rand(1, 300, 300, 3)
    uploads, content = seedance([batch, single])
    assert torch.equal(torch.cat(uploads), torch.cat([batch, single]))
    assert [item.image_url.url for item in content[1:]] == ["asset://1", "asset://2", "asset://3", "asset://4", "asset://a"]
    assert content[0].text == "Image 5 waves"


def test_seedance_counts_batched_images_against_the_limit(seedance):
    with pytest.raises(ValueError, match="Too many reference images: 10 "):
        seedance([torch.zeros(9, 300, 300, 3)])


def test_pruna_rejects_a_batch_in_a_single_photo_input(monkeypatch):
    for name in ("upload_file_to_comfyapi", "upload_image_to_comfyapi", "_generate_video"):
        monkeypatch.setattr(nodes_pruna, name, returns("url"))
    images = {"image_1": torch.zeros(1, 64, 64, 3), "image_2": torch.zeros(2, 64, 64, 3)}
    model = {
        "model": "p-video-2-pro-reference", "prompt": "a fox", "images": images, "videos": {}, "audios": {}, "keep_audio": False,
        "duration": "5", "resolution": "480p", "mode": "speed", "aspect_ratio": "16:9", "enhance_prompt": True, "seed": 0,
    }
    with pytest.raises(ValueError, match="'image_2' takes one image, got a batch of 2"):
        asyncio.run(nodes_pruna.PrunaReferenceToVideoNode.execute(model))
    with pytest.raises(ValueError, match="'image_2' takes one image, got a batch of 2"):
        asyncio.run(nodes_pruna.PrunaReplaceNode.execute(short_video(), images, "", "480p", 0))


def test_seedance_encodes_a_reference_video_once(monkeypatch):
    video, uploads, requests = short_video().as_trimmed(0, 0.05), [], []
    encodes = []
    save_to = video.save_to
    monkeypatch.setattr(video, "save_to", lambda *a, **k: encodes.append(1) or save_to(*a, **k))

    async def fake_upload(cls, url, file, **kwargs):
        file.seek(0)
        uploads.append((kwargs["content_type"], file.read()))

    async def fake_sync_op(cls, endpoint, data=None, **kwargs):
        requests.append(data)
        return SimpleNamespace(asset_id="a", upload_url="put", download_url="get")

    monkeypatch.setattr(upload_helpers, "upload_file", fake_upload)
    monkeypatch.setattr(upload_helpers, "sync_op", fake_sync_op)
    monkeypatch.setattr(nodes_bytedance, "sync_op", fake_sync_op)
    monkeypatch.setattr(nodes_bytedance, "_wait_for_asset_active", returns())
    asyncio.run(nodes_bytedance._seedance_virtual_library_upload_video_asset(NODE, video))
    assert len(encodes) == 1
    assert uploads[0][0] == requests[0].content_type == "video/mp4"
    assert requests[1].hash == hashlib.sha256(uploads[0][1]).hexdigest()


def svg_scene(transform=""):
    """Three overlapping image layers, and the parts in a different order."""
    boxes = [(0, 0, 64, 64), (8, 8, 32, 32), (24, 24, 32, 32)]
    parts = [Image.new("RGB", (32, 32), color) for color in ((200, 0, 0), (0, 200, 0), (0, 0, 200))]
    render = Image.new("RGBA", (64, 64))
    images = ""
    for i, ((x, y, w, h), part) in enumerate(zip(boxes, parts)):
        render.paste(part.resize((w, h)), (x, y))
        images += f'<image href="{i}" x="{x}" y="{y}" width="{w}" height="{h}"/>'
    svg = f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64"><g transform="{transform}">{images}</g></svg>'
    return svg, [parts[2], parts[0], parts[1]], render


def test_svg_layer_matching_scores_each_assignment_once(monkeypatch):
    scored = []
    composite = svg_layering.LayerMatcher.composite

    def counted(self, assign):
        scored.append(frozenset(assign.items()))
        return composite(self, assign)

    monkeypatch.setattr(svg_layering.LayerMatcher, "composite", counted)
    assert svg_layering.LayerMatcher(*svg_scene()).solve() == {"0": 1, "1": 2, "2": 0}
    assert len(scored) == len(set(scored))


@pytest.mark.parametrize("transform, offset", [
    ("translate(10 -5)", (10, -5)), ("translate(10-5)", (10, -5)), ("translate(.5.25)", (0.5, 0.25)),
    ("matrix(1 0 0 1-5 3)", (-5, 3)), ("matrix(1,0,0,1,1e1,-2.5E-1)", (10, -0.25)),
])
def test_svg_transform_accepts_compact_numbers(transform, offset):
    assert svg_layering.parse_transform(transform).tolist() == [[1, 0, offset[0]], [0, 1, offset[1]], [0, 0, 1]]


def test_ideogram_layerize_keeps_the_layers_that_have_an_image(monkeypatch):
    layers = [{"box": {"x": i, "y": 0}, "image": image} for i, image in enumerate(
        ({"url": "background"}, None, {"url": None}, {"url": "good"})
    )]
    document = {"canvas": {"width": 4, "height": 4}, "layers": layers}
    response = IdeogramLayerizeResponse.model_validate({"data": [{"document": document}]})
    fetched = []

    async def fetch(cls, urls):
        fetched.extend(urls)
        return urls

    monkeypatch.setattr(nodes_ideogram, "sync_op", returns(response))
    monkeypatch.setattr(nodes_ideogram, "_ideogram_layer_images", fetch)
    model = {"image": torch.zeros(1, 4, 4, 3), "prompt": "", "resolution": "auto"}
    background, images, stack = asyncio.run(nodes_ideogram.IdeogramLayerizeApi.execute(model)).args
    assert (background, images, fetched) == ("background", ["good"], ["background", "good"])
    assert [(layer["name"], layer["x"]) for layer in stack["layers"]] == [("background", 0), ("layer 1", 3)]


@pytest.mark.parametrize("answer, message", [
    ({"status": "failed", "error": {"code": "invalid_image", "message": "The image could not be read."}},
     "OpenAI could not answer: The image could not be read."),
    ({"status": "completed", "output": [{"type": "message", "content": [{"type": "refusal", "refusal": "I can't help with that."}]}]},
     "OpenAI declined to answer: I can't help with that."),
    ({"status": "completed", "output": []}, "OpenAI returned no text output."),
])
def test_openai_chat_tells_why_there_is_no_answer(monkeypatch, answer, message):
    monkeypatch.setattr(nodes_openai, "router_op", returns(OpenAIResponse.model_validate(answer)))
    model = {"model": "any", "prompt": "x", "system_prompt": "", "max_output_tokens": 1024, "reasoning_effort": "low"}
    with pytest.raises(ValueError) as error:
        asyncio.run(nodes_openai.OpenAIChatNodeV2.execute(model))
    assert str(error.value) == message


def test_error_page_that_is_not_utf8_is_retried(monkeypatch):
    pages = [web.Response(status=502, body="<h1>Passerelle indisponible, r\xe9essayez</h1>".encode("latin-1"), content_type="text/html")]

    async def handler(request):
        return pages.pop() if pages else web.json_response({"ok": True})

    def request():
        return client.sync_op_raw(NODE, client.ApiEndpoint("/x"), max_retries=1, retry_delay=0)

    assert with_server(monkeypatch, handler, request) == {"ok": True}


@pytest.mark.parametrize("node", ["MetaMuseVideoApi", "MetaMuseVideoEditApi", "MetaMuseVideoExtendApi"])
def test_muse_video_checks_the_prompt_before_uploading(monkeypatch, node):
    for name in ("_encode_input_videos", "_upload_references"):
        monkeypatch.setattr(nodes_meta, name, lambda *args: pytest.fail("the media was handled before the prompt was checked"))
    with pytest.raises(Exception, match="Field 'prompt' cannot be shorter than 1 characters"):
        asyncio.run(getattr(nodes_meta, node).execute({"prompt": "", "video": None}))


def claude(monkeypatch, **answer):
    monkeypatch.setattr(nodes_anthropic, "router_op", returns(AnthropicMessagesResponse.model_validate(answer)))
    return asyncio.run(nodes_anthropic.ClaudeNode.execute("x", {"model": next(iter(nodes_anthropic.CLAUDE_MODELS)), "max_tokens": 1024, "reasoning_effort": "high"}, 0))


def test_claude_reports_an_answer_lost_to_the_token_limit(monkeypatch):
    with pytest.raises(ValueError, match="Increase max_tokens"):
        claude(monkeypatch, stop_reason="max_tokens", content=[{"type": "thinking", "thinking": "hm"}])
    cut = claude(monkeypatch, stop_reason="max_tokens", content=[{"type": "text", "text": "Once upon"}])
    assert cut.args == ("Once upon",)
    assert claude(monkeypatch, stop_reason="end_turn", content=[]).args == ("Empty response from Claude model.",)
