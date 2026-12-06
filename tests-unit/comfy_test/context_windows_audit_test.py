import pytest
import torch

from comfy.cli_args import args as cli_args

if not torch.cuda.is_available():
    cli_args.cpu = True

import comfy.context_windows as cw  # noqa: E402


class FakeLatentFormat:
    temporal_downscale_ratio = 4


class FakeModel:
    latent_format = FakeLatentFormat()

    def context_window_modality_dims(self, *args):
        return [2]

    def resize_cond_for_context_window(self, *args, **kwargs):
        return None

    def memory_required(self, *args, **kwargs):
        return 1.0


@pytest.mark.parametrize("batch", [1, 2])
def test_s1_video_windows_keep_per_batch_timestep(batch):
    calls = []

    def calc_cond_batch(model, conds, x_in, timestep, model_options):
        calls.append(timestep)
        return [torch.zeros_like(x_in) for _ in conds]

    handler = cw.IndexListContextHandler(cw.get_matching_context_schedule("standard_static"), cw.get_matching_fuse_method("pyramid"),
                                         context_length=8, context_overlap=2, dim=2, causal_window_fix=False)
    x = torch.randn(batch, 4, 20, 4, 4)
    t = torch.full((batch,), 0.5)
    model_options = {"transformer_options": {"sample_sigmas": torch.tensor([1.0, 0.5, 0.0])}}
    conds = [[{"model_conds": {}}], None]

    handler.execute(calc_cond_batch, FakeModel(), conds, x, t, model_options)

    assert len(calls) > 1
    for timestep in calls:
        assert torch.equal(timestep, t)


def old_create_weights_overlap_linear(length, full_length, idxs, context_overlap, **kwargs):
    weights_torch = torch.ones((length))
    if min(idxs) > 0:
        ramp_up = torch.linspace(1e-37, 1, context_overlap)
        weights_torch[:context_overlap] = ramp_up
    if max(idxs) < full_length-1:
        ramp_down = torch.linspace(1, 1e-37, context_overlap)
        weights_torch[-context_overlap:] = ramp_down
    return weights_torch


@pytest.mark.parametrize("start", [0, 16, 48])
def test_s3_overlap_linear_zero_overlap_is_all_ones(start):
    w = cw.create_weights_overlap_linear(16, full_length=64, idxs=list(range(start, start + 16)), context_overlap=0)
    assert torch.equal(w, torch.ones(16))


@pytest.mark.parametrize("overlap", [1, 2, 4])
@pytest.mark.parametrize("start", [0, 16, 48])
def test_s3_overlap_linear_nonzero_overlap_unchanged(overlap, start):
    idxs = list(range(start, start + 16))
    new = cw.create_weights_overlap_linear(16, full_length=64, idxs=idxs, context_overlap=overlap)
    old = old_create_weights_overlap_linear(16, full_length=64, idxs=idxs, context_overlap=overlap)
    assert torch.equal(new, old)
