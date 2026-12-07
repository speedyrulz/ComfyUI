import pytest
import torch

from comfy.cli_args import args as cli_args

if not torch.cuda.is_available():
    cli_args.cpu = True

import comfy.model_patcher  # noqa: E402
import comfy.samplers  # noqa: E402
from comfy_extras.nodes_apg import APG  # noqa: E402

CPU = torch.device("cpu")
PARAMS = [(0.5, 0.0), (1.0, 2.0), (0.5, 2.0)]


def make_hook(eta, norm_threshold, momentum):
    patcher = comfy.model_patcher.ModelPatcher(torch.nn.Linear(1, 1), CPU, CPU)
    out = APG.execute(patcher, eta, norm_threshold, momentum).args[0]
    return out.model_options["sampler_pre_cfg_function"][-1]


def run_step(hook, cond, uncond, scale, sigma):
    sigma = torch.full((cond.shape[0],), sigma, dtype=cond.dtype)
    args = {"conds_out": [cond, uncond], "conds": [object(), object()], "sigma": sigma, "cond_scale": scale}
    out = hook(args)
    x = torch.zeros_like(cond)
    return comfy.samplers.cfg_function(None, out[0], out[1], scale, x, sigma)


def rand(gen, shape):
    return torch.randn(shape, generator=gen, dtype=torch.float64)


def paper_apg(cond, uncond, scale, eta, norm_threshold):
    shape = (-1,) + (1,) * (cond.ndim - 1)
    diff = cond - uncond
    if norm_threshold > 0:
        norm = diff.flatten(1).norm(dim=1).reshape(shape)
        diff = diff * torch.clamp(norm_threshold / norm, max=1.0)
    unit = cond / cond.flatten(1).norm(dim=1).reshape(shape)
    parallel = (diff * unit).flatten(1).sum(dim=1).reshape(shape) * unit
    orthogonal = diff - parallel
    return cond + (scale - 1) * (orthogonal + eta * parallel)


@pytest.mark.parametrize("shape", [(2, 4, 3, 5, 6), (2, 4, 16), (2, 4, 5, 6)])
@pytest.mark.parametrize("eta, norm_threshold", PARAMS)
def test_apg_reduces_over_all_non_batch_dims(shape, eta, norm_threshold):
    gen = torch.Generator().manual_seed(0)
    cond, uncond = rand(gen, shape), rand(gen, shape)
    result = run_step(make_hook(eta, norm_threshold, 0.0), cond, uncond, 6.0, 1.0)
    torch.testing.assert_close(result, paper_apg(cond, uncond, 6.0, eta, norm_threshold))


def test_apg_audio_batch_items_are_independent():
    gen = torch.Generator().manual_seed(1)
    cond, uncond = rand(gen, (2, 4, 16)), rand(gen, (2, 4, 16))
    result = run_step(make_hook(0.5, 2.0, 0.0), cond, uncond, 6.0, 1.0)
    for i in range(2):
        single = run_step(make_hook(0.5, 2.0, 0.0), cond[i:i + 1], uncond[i:i + 1], 6.0, 1.0)
        torch.testing.assert_close(result[i:i + 1], single)


def test_apg_audio_batch_of_one():
    gen = torch.Generator().manual_seed(2)
    cond, uncond = rand(gen, (1, 4, 16)), rand(gen, (1, 4, 16))
    result = run_step(make_hook(0.5, 2.0, 0.0), cond, uncond, 6.0, 1.0)
    torch.testing.assert_close(result, paper_apg(cond, uncond, 6.0, 0.5, 2.0))
