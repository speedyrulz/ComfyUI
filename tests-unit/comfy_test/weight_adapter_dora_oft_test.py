import pytest
import torch

from comfy.cli_args import args as cli_args

if not torch.cuda.is_available():
    cli_args.cpu = True

from comfy.weight_adapter.lora import LoRAAdapter  # noqa: E402

EPS = torch.finfo(torch.float32).eps


def _randn(*shape, seed):
    return torch.randn(*shape, generator=torch.Generator().manual_seed(seed))


def _row_norm(w):
    return w.flatten(1).norm(dim=1).reshape(w.shape[0], *[1] * (w.dim() - 1))


def _col_norm(w):
    return w.transpose(0, 1).flatten(1).norm(dim=1).reshape(1, w.shape[1], *[1] * (w.dim() - 2))


def _merge(adapter, weight, strength):
    return adapter.calculate_weight(weight.clone(), "layer.weight", strength, 1.0, None, lambda a: a)


def _lora_dora(shape, dora_shape):
    out, inp, *k = shape
    rank, alpha = 2, 3.0
    up = _randn(out, rank, *[1] * len(k), seed=1)
    down = _randn(rank, inp, *k, seed=2)
    weight = _randn(*shape, seed=3)
    dora_scale = _randn(*dora_shape, seed=4).abs() + 0.5
    sd = {"n.lora_up.weight": up, "n.lora_down.weight": down}
    adapter = LoRAAdapter.load("n", sd, alpha, dora_scale, set())
    merged = weight + (alpha / rank) * (up.flatten(1) @ down.flatten(1)).reshape(shape)
    return adapter, weight, merged, dora_scale


@pytest.mark.parametrize("strength", [1.0, 0.5])
@pytest.mark.parametrize("shape,dora_shape", [((8, 6), (8, 1)), ((6, 6), (6, 1)), ((8, 6, 3, 3), (8, 1, 1, 1))])
def test_c1_dora_output_axis_norms_merged_weight(shape, dora_shape, strength):
    adapter, weight, merged, m = _lora_dora(shape, dora_shape)
    full = merged * m / (_row_norm(merged) + EPS)
    expected = weight + strength * (full - weight)
    torch.testing.assert_close(_merge(adapter, weight, strength), expected)


@pytest.mark.parametrize("strength", [1.0, 0.5])
@pytest.mark.parametrize("shape,dora_shape", [((8, 6), (1, 6)), ((6, 6), (1, 6)), ((8, 6, 3, 3), (1, 6, 1, 1))])
def test_c1_dora_input_axis_unchanged(shape, dora_shape, strength):
    adapter, weight, merged, m = _lora_dora(shape, dora_shape)
    full = merged * m / (_col_norm(merged) + EPS)
    expected = weight + strength * (full - weight)
    torch.testing.assert_close(_merge(adapter, weight, strength), expected)
