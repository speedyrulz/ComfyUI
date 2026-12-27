import asyncio
import base64
from io import BytesIO

import pytest
import torch
from PIL import Image

from comfy.cli_args import args

if not torch.cuda.is_available():
    args.cpu = True

from comfy_api_nodes import (  # noqa: E402
    nodes_bfl,
)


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
