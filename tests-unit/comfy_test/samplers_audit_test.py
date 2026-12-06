import math

import pytest
import torch

from comfy.cli_args import args as cli_args

if not torch.cuda.is_available():
    cli_args.cpu = True

import comfy.sampler_helpers  # noqa: E402
import comfy.samplers  # noqa: E402


class FakePatcher:
    load_device = torch.device("cpu")

    def __init__(self):
        self.model_options = {"transformer_options": {}}
        self.cleanups = 0

    def model_dtype(self):
        return torch.float32

    def pre_run(self):
        pass

    def cleanup(self):
        self.cleanups += 1


@pytest.fixture
def guider(monkeypatch):
    cleanup_calls = []
    monkeypatch.setattr(comfy.sampler_helpers, "prepare_sampling", lambda model, shape, conds, model_options: ("inner", conds, ["loaded"]))
    monkeypatch.setattr(comfy.sampler_helpers, "prepare_model_patcher_multigpu_clones", lambda *args: [])
    monkeypatch.setattr(comfy.sampler_helpers, "cleanup_models", lambda conds, models: cleanup_calls.append((conds, models)))
    g = comfy.samplers.CFGGuider(FakePatcher())
    g.conds = {"positive": []}
    g.cleanup_calls = cleanup_calls
    return g


def test_s5_outer_sample_cleans_up_when_sampling_raises(guider, monkeypatch):
    error = RuntimeError("interrupted")

    def inner_sample(*args, **kwargs):
        raise error

    monkeypatch.setattr(guider, "inner_sample", inner_sample)
    with pytest.raises(RuntimeError) as excinfo:
        guider.outer_sample(torch.zeros(1, 4, 8, 8), torch.zeros(1, 4, 8, 8), None, torch.tensor([1.0, 0.0]))

    assert excinfo.value is error
    assert guider.cleanup_calls == [({"positive": []}, ["loaded"])]
    assert guider.model_patcher.cleanups == 1
    assert not hasattr(guider, "inner_model")
    assert not hasattr(guider, "loaded_models")


def test_s5_outer_sample_cleans_up_once_on_success(guider, monkeypatch):
    out = torch.ones(1, 4, 8, 8)
    monkeypatch.setattr(guider, "inner_sample", lambda *args, **kwargs: out)

    result = guider.outer_sample(torch.zeros(1, 4, 8, 8), torch.zeros(1, 4, 8, 8), None, torch.tensor([1.0, 0.0]))

    assert result is out
    assert guider.cleanup_calls == [({"positive": []}, ["loaded"])]
    assert guider.model_patcher.cleanups == 1
    assert not hasattr(guider, "inner_model")
    assert not hasattr(guider, "loaded_models")


def old_kl_optimal_scheduler(n, sigma_min, sigma_max):
    adj_idxs = torch.arange(n, dtype=torch.float).div_(n - 1)
    sigmas = adj_idxs.new_zeros(n + 1)
    sigmas[:-1] = (adj_idxs * math.atan(sigma_min) + (1 - adj_idxs) * math.atan(sigma_max)).tan_()
    return sigmas


def test_s7_kl_optimal_one_step_is_finite():
    sigmas = comfy.samplers.kl_optimal_scheduler(1, 0.03, 14.6)
    assert sigmas.shape == (2,)
    assert torch.isfinite(sigmas).all()
    assert sigmas[0].item() == pytest.approx(14.6, rel=1e-5)
    assert sigmas[1].item() == 0.0


@pytest.mark.parametrize("n", [2, 10, 30])
def test_s7_kl_optimal_unchanged_for_two_or_more_steps(n):
    assert torch.equal(comfy.samplers.kl_optimal_scheduler(n, 0.03, 14.6), old_kl_optimal_scheduler(n, 0.03, 14.6))
