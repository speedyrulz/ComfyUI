import asyncio

import pytest
import torch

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
