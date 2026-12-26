import copy

import pytest
import torch

from comfy.cli_args import args as cli_args

if not torch.cuda.is_available():
    cli_args.cpu = True

import comfy.model_management  # noqa: E402
from comfy.weight_adapter import LoKrAdapter, OFTAdapter  # noqa: E402
from comfy.weight_adapter.bypass import BypassInjectionManager  # noqa: E402

CPU = torch.device("cpu")


@pytest.fixture(autouse=True)
def _cpu_only(monkeypatch):
    monkeypatch.setattr(comfy.model_management, "get_torch_device", lambda: CPU)
    monkeypatch.setattr(comfy.model_management, "lora_compute_dtype", lambda device: torch.float32)


def _adapter(cls, seed=0, alpha=1.5, **shapes):
    g = torch.Generator().manual_seed(seed)
    return cls.load("m", {"m.{}".format(k): 0.5 * torch.randn(s, generator=g) for k, s in shapes.items()}, alpha, None, set())


def _merge(adapter, weight, strength=1.0):
    return adapter.calculate_weight(weight.detach().clone(), "m.weight", strength, 1.0, None, lambda a: a)


TUCKER = {"lokr_w1": (2, 2), "lokr_w2_a": (3, 4), "lokr_w2_b": (3, 3), "lokr_t2": (3, 3, 3, 3)}


def test_tucker_lokr_is_merged(caplog):
    adapter = _adapter(LoKrAdapter, **TUCKER)
    w1, _, alpha, _, _, w2_a, w2_b, t2, _ = adapter.weights
    weight = torch.randn(8, 6, 3, 3, generator=torch.Generator().manual_seed(1))

    w2 = torch.einsum("ijkl,ip,jr->prkl", t2, w2_a, w2_b).flatten(1)
    diff = alpha / 3 * torch.einsum("ab,pq->apbq", w1, w2).reshape(weight.shape)
    torch.testing.assert_close(_merge(adapter, weight), weight + diff)
    torch.testing.assert_close(adapter.to_train()(weight).detach(), weight + diff)
    assert not caplog.records


def _run_bypass(layer, adapter, x, strength):
    manager = BypassInjectionManager()
    manager.add_adapter("0.weight", adapter, strength=strength)
    injection = manager.create_injections(torch.nn.Sequential(layer))[0]
    injection.inject(None)
    try:
        return layer(x)
    finally:
        injection.eject(None)


@pytest.mark.parametrize("cls,shapes,layer,x_shape", [
    (OFTAdapter, {"oft_blocks": (2, 4, 4)}, torch.nn.Linear(6, 8, bias=False), (3, 6)),
    (OFTAdapter, {"oft_blocks": (2, 4, 4), "rescale": (8, 1, 1, 1)}, torch.nn.Conv2d(6, 8, 3, bias=False), (2, 6, 5, 5)),
    (LoKrAdapter, {"lokr_w1": (2, 2), "lokr_w2_a": (4, 3), "lokr_w2_b": (3, 9)}, torch.nn.Conv1d(6, 8, 3), (2, 6, 5)),
    (LoKrAdapter, {"lokr_w1": (2, 2), "lokr_w2_a": (4, 3), "lokr_w2_b": (3, 27)}, torch.nn.Conv2d(6, 8, 3, stride=2, padding=1), (2, 6, 7, 7)),
    (LoKrAdapter, {"lokr_w1": (2, 2), "lokr_w2_a": (4, 3), "lokr_w2_b": (3, 3)}, torch.nn.Conv2d(6, 8, 1), (2, 6, 5, 5)),
    (LoKrAdapter, TUCKER, torch.nn.Conv2d(6, 8, 3, stride=2, padding=1), (2, 6, 7, 7)),
], ids=["oft_linear", "oft_conv", "lokr_conv1d", "lokr_conv2d", "lokr_conv1x1", "lokr_tucker"])
def test_oft_and_split_lokr_bypass_match_merge(cls, shapes, layer, x_shape):
    adapter = _adapter(cls, **shapes)
    x = torch.randn(x_shape, generator=torch.Generator().manual_seed(2))
    merged = copy.deepcopy(layer)
    merged.weight.data = _merge(adapter, layer.weight, 0.5)
    expected = merged(x)
    assert (expected - layer(x)).abs().max() > 1e-2

    torch.testing.assert_close(_run_bypass(layer, adapter, x, 0.5), expected, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(_run_bypass(layer, adapter.to_train(), x, 0.5), expected, atol=1e-4, rtol=1e-4)
