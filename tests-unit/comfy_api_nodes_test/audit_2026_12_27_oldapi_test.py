import asyncio
import base64
import dataclasses
import importlib
import inspect
import json
import pkgutil
from fractions import Fraction
from io import BytesIO
from types import SimpleNamespace

import aiohttp
import av
import pytest
import torch
from aiohttp import web
from aiohttp.test_utils import TestServer
from PIL import Image

from comfy.cli_args import args

if not torch.cuda.is_available():
    args.cpu = True

import comfy.model_management as mm  # noqa: E402
import comfy_api_nodes  # noqa: E402
from comfy_api.latest import InputImpl, Types, _io  # noqa: E402
from comfy_api_nodes import (  # noqa: E402
    nodes_bfl,
    nodes_bytedance,
    nodes_creatify,
    nodes_hitpaw,
    nodes_kling,
    nodes_krea,
    nodes_luma,
    nodes_meshy,
    nodes_minimax,
    nodes_openrouter,
    nodes_pika,
    nodes_pixverse,
    nodes_quiver,
    nodes_recast,
    nodes_recraft,
    nodes_reve,
    nodes_sonilo,
    nodes_tripo,
    nodes_veed,
    nodes_wan,
    nodes_wavespeed,
)
from comfy_api_nodes.util import ApiEndpoint, client, upload_helpers  # noqa: E402
from comfy_api_nodes.util.common_exceptions import ProcessingInterrupted  # noqa: E402
from server import PromptServer  # noqa: E402


class Sent(Exception):
    """Ends a node as soon as its request is recorded."""


def request_of(monkeypatch, module, call, op="router_op"):
    """Run a node up to its paid request and return the request body."""
    requests = []

    async def send(*args, data=None, **kwargs):
        requests.append(data)
        raise Sent

    monkeypatch.setattr(module, op, send)
    with pytest.raises(Sent):
        asyncio.run(call())
    return requests[0]


def test_flux_ultra_accepts_a_linked_aspect_ratio(monkeypatch):
    node = nodes_bfl.FluxProUltraImageNode
    assert node.validate_inputs(aspect_ratio=None) is True  # the value of a linked input before execution
    with pytest.raises(ValueError, match="Aspect ratio"):
        node.validate_inputs(aspect_ratio="9:1")
    assert request_of(monkeypatch, nodes_bfl, lambda: node.execute("p", "16:9")).aspect_ratio == "16:9"
    with pytest.raises(ValueError, match="Aspect ratio"):
        asyncio.run(node.execute("p", "9:1"))


@pytest.mark.parametrize("width, height, borders", [(1024, 512, (512, 256, 128, 64)), (4096, 2048, (362, 181, 90, 45))])
def test_flux_expand_scales_the_borders_with_the_image(monkeypatch, width, height, borders):
    image = torch.zeros(1, height, width, 3)
    request = request_of(monkeypatch, nodes_bfl, lambda: nodes_bfl.FluxProExpandNode.execute(
        image, "p", False, top=128, bottom=64, left=512, right=256, steps=50, guidance=60
    ))
    sent = Image.open(BytesIO(base64.b64decode(request.image)))
    assert sent.width * sent.height <= 2048 * 2048 and sent.width == 2 * sent.height
    assert (request.left, request.right, request.top, request.bottom) == borders


@pytest.fixture
def uploads(monkeypatch):
    """The content of every file a node uploads."""
    files = []

    async def upload(cls, file, *args, **kwargs):
        files.append(file.getvalue())
        return f"url{len(files)}"

    for module in (upload_helpers, nodes_openrouter, nodes_veed):
        monkeypatch.setattr(module, "upload_file_to_comfyapi", upload, raising=False)
    return files


def test_kling_try_on_shows_why_the_request_was_rejected(monkeypatch, uploads):
    async def reject(*args, response_model, **kwargs):
        return response_model(code=1102, message="Account balance not enough", request_id="r")

    monkeypatch.setattr(nodes_kling, "sync_op", reject)
    image = torch.zeros(1, 64, 64, 3)
    with pytest.raises(Exception, match="1102, Message: Account balance not enough"):
        asyncio.run(nodes_kling.KlingTryOnNode.execute(image, image, True, 0))


def test_single_image_inputs_upload_one_image_of_a_batch(monkeypatch, uploads):
    images = torch.zeros(3, 320, 320, 3)
    texture = {"should_texture": "true", "texture_prompt": "", "texture_image": images}
    requests = [
        request_of(monkeypatch, nodes_kling, lambda: nodes_kling.ImageToVideoWithAudio.execute(
            "kling-v2-6", images, "p", "pro", 5, False), op="sync_op").image,
        request_of(monkeypatch, nodes_meshy, lambda: nodes_meshy.MeshyTextureNode.execute(
            "meshy-7", "task", True, False, "", "2k", images)).texture_image_url,
        request_of(monkeypatch, nodes_meshy, lambda: nodes_meshy.MeshyImageToModelNode.execute(
            "meshy-7", images, {"should_remesh": "false"}, "auto", texture, "", 0, False)).image_url,
    ]
    assert requests == ["url1", "url2", "url4"]
    assert len(uploads) == 4


def test_tripo_texture_keeps_each_view_on_its_side(monkeypatch, uploads):
    front, left, back, right = (torch.full((1, 8, 8, 3), i / 4) for i in range(4))
    reference = {
        "reference": "multiview", "image_front": torch.cat([front, front]), "image_left": left, "image_back": back, "image_right": right,
    }

    async def send(cls, endpoint, data=None, **kwargs):
        if endpoint.method == "GET":
            return SimpleNamespace(data=SimpleNamespace(type="image_to_model"))
        raise Sent

    monkeypatch.setattr(nodes_tripo, "sync_op", send)
    with pytest.raises(Sent):
        asyncio.run(nodes_tripo.texture_model(
            None, model_task_id="t", pbr=True, texture_seed=0, texture_quality=None, texture_alignment=None, texture_prompt="",
            model_version=None, style_image=None, reference=reference, part_names="",
        ))
    assert [Image.open(BytesIO(file)).getpixel((0, 0))[0] for file in uploads] == [0, 63, 127, 191]


@pytest.mark.parametrize("images, error", [
    (["rejected"], "Code: Sensitive, message: No such image"),
    (["rejected"] * 3, "Code: Sensitive, message: No such image"),
    (["ok", "rejected"], "Only 1 of 2 images were generated before error: .*No such image"),
])
def test_seedream_shows_why_images_were_rejected(monkeypatch, images, error):
    items = {"ok": {"url": "u"}, "rejected": {"error": {"code": "Sensitive", "message": "No such image"}}}

    async def answer(*args, response_model, **kwargs):
        return response_model(model="m", created=1, data=[items[image] for image in images])

    monkeypatch.setattr(nodes_bytedance, "sync_op", answer)
    model = next(name for name, model_id in nodes_bytedance.SEEDREAM_MODELS.items() if model_id == "seedream-4-5-251128")
    with pytest.raises(RuntimeError, match=error):
        asyncio.run(nodes_bytedance.ByteDanceSeedreamNode.execute(model, "p"))
    with pytest.raises(RuntimeError, match=error):
        asyncio.run(nodes_bytedance.ByteDanceSeedreamNodeV3.execute("p", {"model": model, "fail_on_partial": True}))


def stream_sonilo(monkeypatch, handler):
    """Read the music that `handler` serves."""
    monkeypatch.setattr(PromptServer, "instance", SimpleNamespace(send_progress_text=lambda *a, **k: None), raising=False)
    node = type("Node", (), {"hidden": SimpleNamespace(
        unique_id="1", auth_token_comfy_org=None, api_key_comfy_org="key", comfy_usage_source=None
    )})

    async def run():
        app = web.Application()
        app.router.add_post("/music", handler)
        async with TestServer(app, shutdown_timeout=0.1) as server:
            monkeypatch.setattr(args, "comfy_api_base", str(server.make_url("/")))
            endpoint = ApiEndpoint(path="/music", method="POST")
            form = aiohttp.FormData({"prompt": "p"})
            return await asyncio.wait_for(nodes_sonilo._stream_sonilo_music(node, endpoint, form), 8)

    return asyncio.run(run())


@pytest.mark.parametrize("silent", ["before the answer", "during the answer"])
def test_cancel_stops_a_silent_sonilo_request(monkeypatch, silent):
    async def handler(request):
        response = web.StreamResponse()
        if silent == "during the answer":
            await response.prepare(request)
            await response.write(b"{}\n")
            await asyncio.sleep(0.2)  # lets the node wait for the next line
        mm.interrupt_current_processing()
        await asyncio.sleep(60)
        return response

    try:
        with pytest.raises(ProcessingInterrupted):
            stream_sonilo(monkeypatch, handler)
    finally:
        mm.interrupt_current_processing(False)


def test_cancel_stops_a_steady_sonilo_stream(monkeypatch):
    lines = []

    async def handler(request):
        response = web.StreamResponse()
        await response.prepare(request)
        for i in range(20):
            await response.write(b'{"type": "audio_chunk", "data": "YWI="}\n')
            lines.append(i)
            if i == 2:
                mm.interrupt_current_processing()
            await asyncio.sleep(0.05)
        return response

    try:
        with pytest.raises(ProcessingInterrupted):
            stream_sonilo(monkeypatch, handler)
    finally:
        mm.interrupt_current_processing(False)
    assert len(lines) < 20


def test_sonilo_joins_the_streamed_audio(monkeypatch):
    async def handler(request):
        lines = [{"type": "audio_chunk", "data": base64.b64encode(data).decode()} for data in (b"ab", b"cd")]
        return web.Response(text="\n".join(json.dumps(line) for line in [*lines, {"type": "complete"}]))

    assert stream_sonilo(monkeypatch, handler) == b"abcd"


def test_long_video_jobs_are_polled_for_four_hours(monkeypatch):
    limits = []

    async def poll(*args, max_poll_attempts, **kwargs):
        limits.append(max_poll_attempts)
        raise Sent

    async def submit(*args, **kwargs):
        return {"request_id": "r"}

    monkeypatch.setattr(client, "poll_op_raw", poll)
    monkeypatch.setattr(client, "sync_op_raw", submit)
    model = {"model": "happywan-prime", "resolution": "4K", "audio": True, "watermark": False}
    with pytest.raises(Sent):
        asyncio.run(nodes_wan._happywan_generate(None, model, "p", [], task_type="reference", ratio="16:9", duration=5))
    with pytest.raises(Sent):
        asyncio.run(client.router_op_raw(None, "m", data={}))

    async def created(*args, response_model, **kwargs):
        return SimpleNamespace(code=200, data=SimpleNamespace(job_id="j"))

    async def upload(*args, **kwargs):
        return "url"

    monkeypatch.setattr(nodes_hitpaw, "sync_op", created)
    monkeypatch.setattr(nodes_hitpaw, "upload_video_to_comfyapi", upload)
    monkeypatch.setattr(nodes_hitpaw, "poll_op", poll)
    video = SimpleNamespace(get_duration=lambda: 5.0, get_dimensions=lambda: (64, 64))
    with pytest.raises(Sent):
        asyncio.run(nodes_hitpaw.HitPawVideoEnhance.execute(
            {"model": next(iter(nodes_hitpaw.VIDEO_MODELS_MODELS_MAP)), "resolution": "original"}, video
        ))
    assert limits == [2880, 1440, 1440]


def clip(frames=24, audio=True):
    generator = torch.Generator().manual_seed(0)
    return Types.VideoComponents(
        images=torch.rand(frames, 64, 64, 3, generator=generator), frame_rate=Fraction(4),
        audio={"waveform": torch.zeros(1, 1, 8000 * frames // 4), "sample_rate": 8000} if audio else None,
    )


def test_openrouter_measures_the_video_it_uploads(monkeypatch, uploads):
    source = BytesIO()
    InputImpl.VideoFromComponents(clip()).save_to(source)
    video = InputImpl.VideoFromFile(source)
    slug = "meta/muse-ember"
    spec = dataclasses.replace(nodes_openrouter._MODELS_BY_SLUG[slug], max_video_bytes=len(source.getvalue()) // 2)
    monkeypatch.setitem(nodes_openrouter._MODELS_BY_SLUG, slug, spec)

    def execute(video):
        return nodes_openrouter.OpenRouterLLMNode.execute("p", {"model": slug, "videos": {"video_1": video}}, 0)

    request = request_of(monkeypatch, nodes_openrouter, lambda: execute(video.as_trimmed(0, 1)))
    assert request.messages[-1].content[0].video_url.url == "url1"
    assert len(uploads) == 1 and InputImpl.VideoFromFile(BytesIO(uploads[0])).get_duration() == pytest.approx(1, abs=0.3)
    with pytest.raises(ValueError, match="exceeds the"):
        asyncio.run(execute(video))
    assert len(uploads) == 1


VEED_NODES = {
    "clean": lambda video: nodes_veed.VeedCleanVideoAudioNode.execute(video, 1.0, {"loudness": "keep"}),
    "dub": lambda video: nodes_veed.VeedDubbingNode.execute(
        {"model": "standard", "video": video, "target_language": "English", "source_language": "auto"}
    ),
}


def count_encodes(monkeypatch, video):
    encodes = []
    save_to = video.save_to
    monkeypatch.setattr(video, "save_to", lambda *a, **k: encodes.append(1) or save_to(*a, **k))
    return encodes


@pytest.mark.parametrize("execute", VEED_NODES.values(), ids=VEED_NODES)
def test_veed_encodes_a_generated_video_once(monkeypatch, uploads, execute):
    video = InputImpl.VideoFromComponents(clip(4))
    encodes = count_encodes(monkeypatch, video)
    request = request_of(monkeypatch, nodes_veed, lambda: execute(video), op="sync_op")
    assert request.video_url == "url1"
    assert len(encodes) == 1
    with av.open(BytesIO(uploads[0])) as container:
        assert container.streams.video and container.streams.audio
    with pytest.raises(ValueError, match="no audio track"):
        asyncio.run(execute(InputImpl.VideoFromComponents(clip(4, audio=False))))
    assert len(uploads) == 1


@pytest.mark.parametrize("execute", [*VEED_NODES.values(), lambda video: nodes_openrouter.OpenRouterLLMNode.execute(
    "p", {"model": "meta/muse-ember", "videos": {"video_1": video}}, 0)], ids=[*VEED_NODES, "openrouter"])
def test_a_video_that_cannot_be_converted_gets_a_helpful_error(monkeypatch, uploads, execute):
    video = InputImpl.VideoFromComponents(clip(8))

    def save_to(*args, **kwargs):
        raise av.error.InvalidDataError(1, "avcodec_send_packet()")

    monkeypatch.setattr(video, "save_to", save_to)
    with pytest.raises(ValueError, match="Could not convert the input video to MP4 for upload"):
        asyncio.run(execute(video))
    assert uploads == []


def test_flashvsr_encodes_once_and_accepts_mkv(monkeypatch, uploads):
    video = InputImpl.VideoFromComponents(clip())
    encodes = count_encodes(monkeypatch, video)
    execute = nodes_wavespeed.WavespeedFlashVSRNode.execute
    request_of(monkeypatch, nodes_wavespeed, lambda: execute(video, "1080p"))
    assert len(encodes) == 1

    mkv = BytesIO()
    with av.open(mkv, "w", format="matroska") as container:
        stream = container.add_stream("libx264", rate=4)
        stream.width = stream.height = 64
        for _ in range(24):
            container.mux(stream.encode(av.VideoFrame(64, 64, "yuv420p")))
        container.mux(stream.encode())
    assert request_of(monkeypatch, nodes_wavespeed, lambda: execute(InputImpl.VideoFromFile(mkv), "1080p")).video == "url2"
    assert InputImpl.VideoFromFile(BytesIO(uploads[1])).get_container_format().startswith("mov,mp4")


DEFAULTS_FROM_SCHEMA = {
    "ViduTextToVideoNode", "ViduImageToVideoNode", "ViduReferenceVideoNode", "ViduStartEndToVideoNode",
    "Rodin3D_Regular", "Rodin3D_Detail", "Rodin3D_Smooth", "Rodin3D_Sketch", "Rodin3D_Gen2", "Rodin3D_Gen25_Image",
    "Rodin3D_Gen25_Text", "TripoConversionNode", "ByteDanceTextToVideoNode", "ByteDanceImageToVideoNode",
    "ByteDanceFirstLastFrameNode",
}


def test_optional_inputs_can_be_left_out():
    """validate_prompt accepts a prompt without its optional inputs, so execute() needs defaults for them."""
    async def node_classes(module):
        return await (await module.comfy_entrypoint()).get_node_list()

    missing = []
    for info in pkgutil.iter_modules(comfy_api_nodes.__path__):
        if not info.name.startswith("nodes_"):
            continue
        for node in asyncio.run(node_classes(importlib.import_module(f"comfy_api_nodes.{info.name}"))):
            parameters = inspect.signature(node.execute).parameters
            for schema_input in node.GET_SCHEMA().inputs:
                parameter = parameters.get(schema_input.id)
                if not schema_input.optional or parameter is None or isinstance(schema_input, _io.DynamicInput):
                    continue  # an empty Autogrow input is passed as {}
                if parameter.default is parameter.empty:
                    missing.append(f"{node.__name__}.{schema_input.id}")
                elif node.__name__ in DEFAULTS_FROM_SCHEMA:
                    options = getattr(schema_input, "options", None)
                    default = schema_input.default if schema_input.default is not None else options[0] if options else ""
                    assert parameter.default == default, f"{node.__name__}.{schema_input.id}"
    assert missing == []


BATCH = {"image_1": torch.zeros(1, 512, 512, 3), "image_2": torch.zeros(2, 512, 512, 3)}
VIDEO = SimpleNamespace(get_duration=lambda: 6.0, get_dimensions=lambda: (512, 512), get_frame_count=lambda: 124, get_frame_rate=lambda: 24)
REFERENCES = {
    "prompt": "p", "reference_images": BATCH, "reference_videos": {}, "reference_audios": {}, "ratio": "16:9", "video": VIDEO,
    "resume_time": 2.0, "start_time": 1.0, "duration": 5,
}
NUMBERED_REFERENCE_NODES = {
    "MiniMax H3": lambda: nodes_minimax.MinimaxHailuo03ReferenceNode.execute({**REFERENCES, "model": "MiniMax H3"}, 0, False),
    "MiniMax H3 Max": lambda: nodes_minimax.MinimaxHailuo03ReferenceNode.execute({**REFERENCES, "model": "MiniMax H3 Max"}, 0, False),
    "MiniMax H3 Context IR": lambda: nodes_minimax.MinimaxHailuo03ContextIRNode.execute({**REFERENCES, "model": "MiniMax H3"}),
    "MiniMax H3 Regenerate": lambda: nodes_minimax.MinimaxHailuo03RegenerateNode.execute({**REFERENCES, "model": "MiniMax H3"}, VIDEO, False),
    "MiniMax H3 Max Recast": lambda: nodes_minimax.MinimaxHailuo03MaxRecastNode.execute(REFERENCES),
    "MiniMax H3 Max Insert": lambda: nodes_minimax.MinimaxHailuo03MaxInsertVideoNode.execute(REFERENCES),
    "Wan 2.7 Edit": lambda: nodes_wan.Wan2VideoEditApi.execute(REFERENCES, VIDEO, 0, "auto", False),
    "Wan 2.7 Reference": lambda: nodes_wan.Wan2ReferenceVideoApi.execute(REFERENCES, 0, False),
    "HappyHorse Edit": lambda: nodes_wan.HappyHorseVideoEditApi.execute(REFERENCES, VIDEO, 0, False),
    "HappyHorse Reference": lambda: nodes_wan.HappyHorseReferenceVideoApi.execute(REFERENCES, 0, False),
    "Luma": lambda: nodes_luma.LumaImageNode.execute(
        "p", {"model": "uni-1", "aspect_ratio": "auto", "style": "auto", "web_search": False, "image_ref": BATCH}, 0),
    "Reve": lambda: nodes_reve.ReveImageRemixNode.execute(BATCH, "p", {}, {}, False, 0),
    "PixVerse V6": lambda: nodes_pixverse.PixverseV6FusionVideoNode.execute({}, BATCH, {}, {"model": "PixVerse V6",
        "prompt": "p", "negative_prompt": "", "aspect_ratio": "16:9", "quality": "540p", "duration_seconds": 5, "seed": 0,
        "generate_audio": False, "off_peak": False}),
    "PixVerse V7": lambda: nodes_pixverse.PixverseV7ReferenceToVideoNode.execute({"images": BATCH, "aspect_ratio": "16:9"}),
    "Creatify": lambda: nodes_creatify.CreatifyBorealH3ReferenceVideoNode.execute(BATCH, {}, {}, "p", "768p", "auto", 5, "auto", 0),
    "Krea 3": lambda: nodes_krea.Krea3ImageNode.execute({"prompt": "p", "thinking_mode": "fast", "images": BATCH}),
    "Pika": lambda: nodes_pika.PikaH3FlexReferenceVideoNode.execute(BATCH, {}, {}, "p", True, "768p", "auto", 5, True, 0),
    "Recast": lambda: nodes_recast.RecastProNode.execute(VIDEO, BATCH, "", False, "720p", 0),
}


@pytest.mark.parametrize("execute", NUMBERED_REFERENCE_NODES.values(), ids=NUMBERED_REFERENCE_NODES)
def test_numbered_reference_inputs_reject_a_batch(uploads, execute):
    with pytest.raises(ValueError, match="'image_2' takes one image, got a batch of 2"):
        asyncio.run(execute())
    assert uploads == []


@pytest.mark.parametrize("execute, limit, op", [
    (lambda images: nodes_quiver.QuiverTextToSVGNode.execute("p", {"model": "arrow-2"}, 0, reference_images=images), 4, "sync_op"),
    (lambda images: nodes_quiver.QuiverTextToSVGNodeV2.execute({"model": "arrow-2.5", "prompt": "p", "reference_images": images}), 14, "sync_op"),
    (lambda images: nodes_quiver.QuiverTextToSVGNodeV3.execute({"model": "arrow-2.5", "prompt": "p", "reference_images": images}), 14, "router_op"),
    (lambda images: nodes_quiver.QuiverIconsNode.execute("cat", "arrow-2.5", style_reference_images=images), 14, "router_op"),
])
def test_quiver_sends_every_image_of_a_reference_batch(monkeypatch, uploads, execute, limit, op):
    images = {"ref_0": torch.zeros(1, 8, 8, 3), "ref_1": torch.ones(2, 8, 8, 3)}
    request = request_of(monkeypatch, nodes_quiver, lambda: execute(images), op=op)
    references = request.style.references if hasattr(request, "style") else request.references
    assert [reference.url for reference in references] == ["url1", "url2", "url3"]
    assert [Image.open(BytesIO(file)).getpixel((0, 0))[0] for file in uploads] == [0, 255, 255]
    with pytest.raises(ValueError, match=f"At most {limit} reference images are allowed; got {limit + 1}"):
        asyncio.run(execute({"ref_0": torch.zeros(limit + 1, 8, 8, 3)}))
    assert len(uploads) == 3


def test_recraft_style_sends_every_image_of_a_batch(monkeypatch):
    sent = []

    async def send(*args, files, **kwargs):
        sent.extend(files)
        return SimpleNamespace(id="style")

    monkeypatch.setattr(nodes_recraft, "sync_op", send)
    images = {"image0": torch.zeros(1, 8, 8, 3), "image1": torch.ones(2, 8, 8, 3)}
    asyncio.run(nodes_recraft.RecraftCreateStyleNode.execute("realistic_image", images))
    assert [name for name, _ in sent] == ["file1", "file2", "file3"]
    assert [Image.open(BytesIO(data)).getpixel((0, 0))[0] for _, data in sent] == [0, 255, 255]
    with pytest.raises(ValueError, match="At most 5 images are allowed; got 6"):
        asyncio.run(nodes_recraft.RecraftCreateStyleNode.execute("realistic_image", {"image0": torch.zeros(6, 8, 8, 3)}))
