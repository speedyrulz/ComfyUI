import logging

import pytest
import torch
import torch.nn.functional as F

from comfy.cli_args import args as cli_args

if not torch.cuda.is_available():
    cli_args.cpu = True

from comfy.weight_adapter.boft import BOFTAdapter  # noqa: E402
from comfy.weight_adapter.lora import LoRAAdapter  # noqa: E402
from comfy.weight_adapter.oft import OFTAdapter  # noqa: E402

EPS = torch.finfo(torch.float32).eps


def _randn(*shape, seed):
    return torch.randn(*shape, generator=torch.Generator().manual_seed(seed))


def _row_norm(w):
    return w.flatten(1).norm(dim=1).reshape(w.shape[0], *[1] * (w.dim() - 1))


def _col_norm(w):
    return w.transpose(0, 1).flatten(1).norm(dim=1).reshape(1, w.shape[1], *[1] * (w.dim() - 2))


def _rotation(blocks):
    # Cayley transform per block; the merge contracts on the first block index (as LyCORIS),
    # so the full rotation applied to W is block_diag(r).T
    q = blocks - blocks.transpose(1, 2)
    eye = torch.eye(blocks.shape[1])
    r = (eye + q) @ (eye - q).inverse()
    return torch.block_diag(*r).T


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


def _oft(shape, rescale=True, dora_scale=None, alpha=None, seed=5):
    blocks = _randn(2, 4, 4, seed=seed) * 0.3
    weight = _randn(*shape, seed=6)
    rho = _randn(shape[0], *[1] * (len(shape) - 1), seed=7).abs() + 0.5 if rescale else None
    return OFTAdapter(set(), (blocks, rho, alpha, dora_scale)), weight, blocks, rho


def _oft_expected(weight, blocks, rho, strength):
    rot = strength * _rotation(blocks) + (1 - strength) * torch.eye(weight.shape[0])
    out = (rot @ weight.flatten(1)).reshape(weight.shape)
    return out if rho is None else rho * out


@pytest.mark.parametrize("strength", [1.0, 0.5])
@pytest.mark.parametrize("shape", [(8, 6), (8, 6, 3, 3)])
def test_c6_oft_rescale_applied(shape, strength):
    adapter, weight, blocks, rho = _oft(shape)
    torch.testing.assert_close(_merge(adapter, weight, strength), _oft_expected(weight, blocks, rho, strength))


def test_c6_oft_rescale_matches_bypass():
    adapter, weight, _, _ = _oft((8, 6))
    x = _randn(1, 6, seed=8)
    adapter.multiplier = 0.5
    torch.testing.assert_close(F.linear(x, _merge(adapter, weight, 0.5)), adapter.g(F.linear(x, weight)))


def test_c6_oft_rescale_bf16_weight():
    adapter, weight, blocks, rho = _oft((8, 6))
    weight = weight.to(torch.bfloat16)
    merged = _merge(adapter, weight, 1.0)
    assert merged.dtype == torch.bfloat16
    torch.testing.assert_close(merged.float(), _oft_expected(weight.float(), blocks, rho, 1.0), atol=5e-2, rtol=2e-2)


@pytest.mark.parametrize("strength", [1.0, 0.5])
@pytest.mark.parametrize("shape", [(8, 6), (8, 6, 3, 3)])
def test_c6_oft_without_rescale_unchanged(shape, strength):
    adapter, weight, blocks, _ = _oft(shape, rescale=False)
    torch.testing.assert_close(_merge(adapter, weight, strength), _oft_expected(weight, blocks, None, strength))


@pytest.mark.parametrize("strength", [1.0, 0.5])
def test_c6_oft_rescale_with_dora(strength):
    # input-axis DoRA: a per-row rescale would cancel in an output-axis norm
    m = _randn(1, 6, seed=9).abs() + 0.5
    adapter, weight, blocks, rho = _oft((8, 6), dora_scale=m)
    full = _oft_expected(weight, blocks, rho, 1.0)
    expected = weight + strength * (full * m / (_col_norm(full) + EPS) - weight)
    torch.testing.assert_close(_merge(adapter, weight, strength), expected)


@pytest.mark.parametrize("alpha", [0, None])
def test_c9_oft_dora_keeps_rotation(alpha):
    m = _randn(8, 1, seed=9).abs() + 0.5
    results = []
    for seed in (5, 10):
        adapter, weight, blocks, _ = _oft((8, 6), rescale=False, dora_scale=m, alpha=alpha, seed=seed)
        rotated = _rotation(blocks) @ weight
        merged = _merge(adapter, weight, 1.0)
        torch.testing.assert_close(merged, rotated * m / (_row_norm(rotated) + EPS))
        results.append(merged)
    assert not torch.allclose(results[0], results[1])


@pytest.mark.parametrize("alpha", [0, None])
def test_c9_boft_dora_keeps_rotation(alpha, caplog):
    weight = _randn(8, 6, seed=11)
    blocks = _randn(2, 2, 4, 4, seed=12) * 0.3
    m = _randn(8, 1, seed=13).abs() + 0.5
    plain = _merge(BOFTAdapter(set(), (blocks, None, alpha, None)), weight, 1.0)
    with caplog.at_level(logging.ERROR):
        merged = _merge(BOFTAdapter(set(), (blocks, None, alpha, m)), weight, 1.0)
    assert not [r for r in caplog.records if r.levelno >= logging.ERROR]
    torch.testing.assert_close(merged, plain * m / (_row_norm(plain) + EPS))


@pytest.mark.parametrize("dtype,tol", [(torch.bfloat16, 5e-2), (torch.float16, 1e-2)])
def test_boft_half_weight_strength(dtype, tol, caplog):
    weight = _randn(8, 6, seed=11)
    adapter = BOFTAdapter(set(), (_randn(2, 2, 4, 4, seed=12) * 0.3, None, None, None))
    reference = _merge(adapter, weight, 0.5)
    half = weight.to(dtype)
    with caplog.at_level(logging.ERROR):
        merged = _merge(adapter, half, 0.5)
    assert not [r for r in caplog.records if r.levelno >= logging.ERROR]
    assert merged.dtype == dtype
    assert not torch.equal(merged, half)
    torch.testing.assert_close(merged.float(), reference, atol=tol, rtol=tol)
