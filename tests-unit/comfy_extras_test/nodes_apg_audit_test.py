import pytest
import torch

from comfy.cli_args import args as cli_args

if not torch.cuda.is_available():
    cli_args.cpu = True

import comfy.model_patcher  # noqa: E402
import comfy.samplers  # noqa: E402
from comfy_extras.nodes_apg import APG  # noqa: E402

CPU = torch.device("cpu")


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


def rand(gen, shape=(2, 4, 5, 6)):
    return torch.randn(shape, generator=gen, dtype=torch.float64)


@pytest.mark.parametrize("scale", [4.0, 7.5])
def test_apg_default_eta_matches_plain_cfg(scale):
    gen = torch.Generator().manual_seed(0)
    cond, uncond = rand(gen), rand(gen)
    result = run_step(make_hook(1.0, 0.0, 0.0), cond, uncond, scale, 1.0)
    torch.testing.assert_close(result, uncond + scale * (cond - uncond))


@pytest.mark.parametrize("eta, norm_threshold", [(1.0, 0.0), (0.5, 2.0), (2.0, 5.0)])
def test_apg_scale_one_returns_cond(eta, norm_threshold):
    gen = torch.Generator().manual_seed(1)
    cond, uncond = rand(gen), rand(gen)
    result = run_step(make_hook(eta, norm_threshold, 0.0), cond, uncond, 1.0, 1.0)
    torch.testing.assert_close(result, cond)


def paper_apg(cond, uncond, scale, eta, norm_threshold, avg, momentum):
    diff = cond - uncond
    if momentum != 0:
        avg = diff if avg is None else diff + momentum * avg
        diff = avg
    if norm_threshold > 0:
        norm = diff.flatten(1).norm(dim=1).reshape(-1, 1, 1, 1)
        diff = diff * torch.clamp(norm_threshold / norm, max=1.0)
    unit = cond / cond.flatten(1).norm(dim=1).reshape(-1, 1, 1, 1)
    parallel = (diff * unit).flatten(1).sum(dim=1).reshape(-1, 1, 1, 1) * unit
    orthogonal = diff - parallel
    return cond + (scale - 1) * (orthogonal + eta * parallel), avg


def test_apg_matches_paper_over_steps():
    gen = torch.Generator().manual_seed(2)
    eta, norm_threshold, momentum, scale = 0.5, 2.0, -0.5, 6.0
    hook = make_hook(eta, norm_threshold, momentum)
    avg = None
    for sigma in (3.0, 2.0, 1.0):
        cond, uncond = rand(gen), rand(gen)
        expected, avg = paper_apg(cond, uncond, scale, eta, norm_threshold, avg, momentum)
        result = run_step(hook, cond, uncond, scale, sigma)
        torch.testing.assert_close(result, expected)


def test_apg_single_cond_is_unchanged():
    cond = rand(torch.Generator().manual_seed(3))
    hook = make_hook(1.0, 5.0, 0.0)
    args = {"conds_out": [cond], "conds": [object()], "sigma": torch.ones(2), "cond_scale": 5.0}
    out = hook(args)
    assert len(out) == 1
    assert out[0] is cond
