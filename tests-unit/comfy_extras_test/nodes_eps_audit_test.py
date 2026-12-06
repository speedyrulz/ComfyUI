import pytest
import torch

from comfy.cli_args import args as cli_args

if not torch.cuda.is_available():
    cli_args.cpu = True

import comfy.model_sampling  # noqa: E402
from comfy.k_diffusion.sampling import sigma_to_half_log_snr  # noqa: E402
from comfy_extras.nodes_eps import TemporalScoreRescaling, compute_tsr_rescaling_factor  # noqa: E402


class EPS_MS(comfy.model_sampling.ModelSamplingDiscrete, comfy.model_sampling.EPS):
    pass


class CONST_MS(comfy.model_sampling.ModelSamplingDiscreteFlow, comfy.model_sampling.CONST):
    pass


class StubPatcher:
    def __init__(self, model_sampling):
        self.model_sampling = model_sampling

    def get_model_object(self, name):
        return self.model_sampling


class StubCurrModel:
    def __init__(self, model_sampling):
        self.current_patcher = StubPatcher(model_sampling)


class StubModel:
    def clone(self):
        return self

    def set_model_sampler_post_cfg_function(self, fn, disable_cfg1_optimization=False):
        self.post = fn


def old_tsr(args, tsr_k, tsr_variance):
    denoised = args["denoised"]
    x = args["input"]
    sigma = args["sigma"]
    curr_model = args["model"]
    if tsr_k == 1 or sigma == 0:
        return denoised
    model_sampling = curr_model.current_patcher.get_model_object("model_sampling")
    half_log_snr = sigma_to_half_log_snr(sigma, model_sampling)
    snr = (2 * half_log_snr).exp()
    if snr == 0:
        return denoised
    rescaling_r = compute_tsr_rescaling_factor(snr, tsr_k, tsr_variance)
    alpha = sigma * half_log_snr.exp()
    return torch.lerp(x / alpha, denoised, rescaling_r)


def post_cfg(tsr_k=0.95, tsr_sigma=1.0):
    m = StubModel()
    TemporalScoreRescaling.execute(m, tsr_k, tsr_sigma)
    return m.post


MODEL_SAMPLINGS = {"eps": (EPS_MS, [0.0, 0.5, 3.0, 14.6]), "const": (CONST_MS, [0.0, 0.3, 0.5, 1.0])}


def make_args(model_sampling, sigma, shape):
    torch.manual_seed(0)
    return {"denoised": torch.randn(shape), "input": torch.randn(shape), "sigma": sigma, "model": StubCurrModel(model_sampling)}


@pytest.mark.parametrize("kind", ["eps", "const"])
@pytest.mark.parametrize("shape", [(1, 4, 8, 8), (1, 4, 3, 8, 8)])
def test_t1_tsr_batch_one_unchanged(kind, shape):
    ms_class, sigmas = MODEL_SAMPLINGS[kind]
    ms = ms_class(None)
    fn = post_cfg()
    for s in sigmas:
        args = make_args(ms, torch.tensor([s]), shape)
        new = fn(args)
        assert torch.equal(new, old_tsr(args, 0.95, 1.0))


def test_t1_tsr_const_sigma_one_returns_denoised():
    ms = CONST_MS(None)
    fn = post_cfg()
    for b in (1, 2):
        args = make_args(ms, torch.ones(b), (b, 4, 8, 8))
        out = fn(args)
        assert not torch.isnan(out).any()
        assert torch.equal(out, args["denoised"])


@pytest.mark.parametrize("kind", ["eps", "const"])
@pytest.mark.parametrize("shape", [(2, 4, 8, 8), (2, 4, 3, 8, 8)])
def test_t1_tsr_batch_two_is_per_sample(kind, shape):
    ms_class, sigmas = MODEL_SAMPLINGS[kind]
    ms = ms_class(None)
    fn = post_cfg()
    pairs = [(sigmas[1], sigmas[1]), (sigmas[1], sigmas[2]), (sigmas[0], sigmas[2]), (sigmas[3], sigmas[1])]
    for s0, s1 in pairs:
        args = make_args(ms, torch.tensor([s0, s1]), shape)
        out = fn(args)
        expected = torch.cat([old_tsr({"denoised": args["denoised"][i:i + 1], "input": args["input"][i:i + 1], "sigma": args["sigma"][i:i + 1], "model": args["model"]}, 0.95, 1.0) for i in range(2)])
        assert out.shape == shape
        assert torch.equal(out, expected)
