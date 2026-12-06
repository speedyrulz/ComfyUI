import logging

import pytest
import torch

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
