import asyncio
import base64
from io import BytesIO
from types import SimpleNamespace

import pytest
import torch
from PIL import Image

from comfy.cli_args import args

if not torch.cuda.is_available():
    args.cpu = True

from comfy_api_nodes import (  # noqa: E402
    nodes_bfl,
    nodes_bytedance,
    nodes_kling,
    nodes_meshy,
    nodes_tripo,
)
from comfy_api_nodes.util import upload_helpers  # noqa: E402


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

    for module in (upload_helpers,):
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
