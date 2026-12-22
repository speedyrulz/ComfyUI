from types import SimpleNamespace

import pytest
import torch

from comfy.cli_args import args as cli_args

if not torch.cuda.is_available():
    cli_args.cpu = True

import comfy.conds  # noqa: E402
import comfy.context_windows as cw  # noqa: E402
import comfy.controlnet  # noqa: E402
import comfy.k_diffusion.sampling  # noqa: E402
import comfy.memory_management  # noqa: E402
import comfy.model_sampling  # noqa: E402
import comfy.ops  # noqa: E402
import comfy.sampler_helpers  # noqa: E402
import comfy.samplers  # noqa: E402
import comfy.t2i_adapter.adapter  # noqa: E402
import nodes  # noqa: E402
from comfy.extra_samplers import uni_pc  # noqa: E402
from comfy.ldm.modules.diffusionmodules.openaimodel import apply_control  # noqa: E402


def area_and_mult(conditioning, shape):
    x = torch.zeros(shape)
    conds = comfy.sampler_helpers.convert_cond(conditioning)
    comfy.samplers.resolve_areas_and_cond_masks_multidim(conds, x.shape[2:], "cpu")
    conds[0]["model_conds"] = {}
    return comfy.samplers.get_area_and_mult(conds[0], x, torch.tensor([1.0]))


def right_half_mask():
    mask = torch.zeros(1, 128, 256)
    mask[:, :, 128:] = 1.0
    return mask


COND = [[torch.zeros(1, 4, 8), {}]]
VIDEO_SHAPES = [(1, 16, 1, 16, 32), (1, 16, 5, 16, 32)]


@pytest.mark.parametrize("shape", [(1, 4, 16, 32)] + VIDEO_SHAPES)
def test_core1_percentage_area_matches_pixel_area(shape):
    percentage = nodes.ConditioningSetAreaPercentage().append(COND, 0.5, 1.0, 0.5, 0.0, 1.0)[0]
    pixels = nodes.ConditioningSetArea().append(COND, 128, 128, 128, 0, 1.0)[0]

    result = area_and_mult(percentage, shape)
    expected = area_and_mult(pixels, shape)

    assert result.area == expected.area
    assert result.input_x.shape == shape[:-1] + (16,)
    assert torch.equal(result.mult, expected.mult)


@pytest.mark.parametrize("shape", VIDEO_SHAPES)
def test_core3_image_mask_with_area_on_video(shape):
    mask = torch.zeros(1, 128, 256)
    mask[:, :64, 128:] = 1.0
    c = nodes.ConditioningSetArea().append(COND, 128, 128, 128, 0, 1.0)[0]
    c = nodes.ConditioningSetMask().append(c, mask, "default", 0.5)[0]

    result = area_and_mult(c, shape)

    expected = torch.zeros(1, 16, shape[2], 16, 16)
    expected[:, :, :, :8] = 0.5
    assert result.input_x.shape == expected.shape
    assert torch.equal(result.mult.expand_as(expected), expected)


@pytest.mark.parametrize("shape", [(1, 4, 16, 32)] + VIDEO_SHAPES)
def test_core2_mask_bounds(shape):
    c = nodes.ConditioningSetMask().append(COND, right_half_mask(), "mask bounds", 1.0)[0]

    result = area_and_mult(c, shape)

    frames = list(shape[2:-2])
    assert result.area == frames + [16, 16] + [0] * len(frames) + [0, 16]
    assert result.input_x.shape == shape[:-1] + (16,)
    assert torch.equal(result.mult.expand_as(result.input_x), torch.ones_like(result.input_x))


@pytest.mark.parametrize("batch", [1, 2, 3, 4])
def test_core4_mask_batch_cycles_over_latent_batch(batch):
    masks = torch.stack([torch.full((128, 256), 0.25), torch.full((128, 256), 0.75)])
    c = nodes.ConditioningSetMask().append(COND, masks, "default", 1.0)[0]

    result = area_and_mult(c, (batch, 4, 16, 32))

    expected = torch.tensor([0.25, 0.75, 0.25, 0.75])[:batch].reshape(-1, 1, 1, 1).expand(batch, 4, 16, 32)
    assert torch.equal(result.mult, expected)


@pytest.mark.parametrize("uncond", [[], [{"area": (8, 8, 0, 0)}]])
def test_core6_control_on_positive_without_full_size_negative(uncond):
    before = [c.copy() for c in uncond]

    comfy.samplers.apply_empty_x_to_equal_area([{"control": "cnet"}], uncond, "control", lambda cnets, i: cnets[i])

    assert uncond == before


@pytest.mark.parametrize("variant", ["bh1", "bh2"])
@pytest.mark.parametrize("sigmas", [[14.0, 0.0], [14.0, 3.0]])
def test_core8_unipc_single_step(variant, sigmas):
    noise = 0.7 + sigmas[0] * torch.randn(2, 4, 8, 8, generator=torch.manual_seed(0))
    steps = []

    out = uni_pc.sample_unipc(lambda x, sigma, **kwargs: torch.full_like(x, 0.7), noise, torch.tensor(sigmas), extra_args={},
                              callback=lambda d: steps.append(d["i"]), disable=True, variant=variant)

    assert steps == [0]
    assert torch.allclose(out, 0.7 + (noise - 0.7) * sigmas[1] / sigmas[0], atol=1e-2)


@pytest.mark.parametrize("sigmas, expected", [([5.0], 2.0), ([5.0, 0.0], 0.7)])
def test_core9_lcm_short_sigmas(sigmas, expected):
    class Model:
        inner_model = SimpleNamespace(model_patcher=SimpleNamespace(get_model_object=lambda name: None))

        def __call__(self, x, sigma, **kwargs):
            return torch.full_like(x, 0.7)

    x = torch.full((1, 4, 4, 4), 2.0)
    out = comfy.k_diffusion.sampling.sample_lcm(Model(), x, torch.tensor(sigmas), extra_args={"seed": 1}, disable=True)

    assert torch.equal(out, torch.full_like(x, expected))


def run_windows(schedule, length, overlap, stride, frames, step=0, dim=2, conds=None, causal_window_fix=True):
    calls = []

    def calc_cond_batch(model, conds, x_in, timestep, model_options):
        calls.append((x_in, conds[0][0]["model_conds"]))
        return [x_in.clone() for _ in conds]

    model = SimpleNamespace(latent_format=SimpleNamespace(temporal_downscale_ratio=4),
                            context_window_modality_dims=lambda *args: [dim],
                            resize_cond_for_context_window=lambda *args, **kwargs: None,
                            memory_required=lambda *args, **kwargs: 1.0)
    handler = cw.IndexListContextHandler(cw.get_matching_context_schedule(schedule), cw.get_matching_fuse_method("pyramid"),
                                         context_length=length, context_overlap=overlap, context_stride=stride, dim=dim, causal_window_fix=causal_window_fix)
    shape = [1, 4, 2, 2]
    shape.insert(dim, frames)
    x = torch.arange(1.0, frames + 1).reshape([-1] + [1] * (4 - dim)).expand(shape) if dim == 2 else torch.ones(frames, 4, 2, 2)
    sigmas = torch.linspace(1, 0, 9)
    out = handler.execute(calc_cond_batch, model, [[{"model_conds": conds or {}}]], x, sigmas[step].repeat(x.shape[0]),
                          {"transformer_options": {"sample_sigmas": sigmas}})[0]
    return x, out, calls


@pytest.mark.parametrize("frames", [24, 33])
@pytest.mark.parametrize("step", [0, 1, 2, 3])
def test_core10_strided_window_longer_than_video(frames, step):
    x, out, _ = run_windows(cw.ContextSchedules.UNIFORM_STANDARD, 21, 4, 2, frames, step)
    assert torch.allclose(out, x)


def test_core10_strided_window_that_fits_is_kept():
    handler = SimpleNamespace(context_length=8, context_overlap=2, context_stride=2, _step=0)
    windows = cw.create_windows_uniform_standard(32, handler, {})
    assert list(range(0, 16, 2)) in windows


@pytest.mark.parametrize("stride", [2, 3])
@pytest.mark.parametrize("frames, length, overlap", [(18, 8, 2), (37, 16, 4)])
def test_core10_strided_windows_cover_every_frame(frames, length, overlap, stride):
    x, out, _ = run_windows(cw.ContextSchedules.UNIFORM_STANDARD, length, overlap, stride, frames, step=2)
    assert torch.allclose(out, x)


@pytest.mark.parametrize("schedule", [cw.ContextSchedules.STATIC_STANDARD, cw.ContextSchedules.UNIFORM_STANDARD, cw.ContextSchedules.UNIFORM_LOOPED])
@pytest.mark.parametrize("overlap", [8, 10])
def test_core11_overlap_not_below_length(schedule, overlap):
    x, out, _ = run_windows(schedule, 8, overlap, 1, 20)
    assert torch.allclose(out, x)


@pytest.mark.parametrize("causal_window_fix, expected", [(True, [14, 15, 15]), (False, [14, 14, 14])])
def test_core12_svd_frame_count_includes_causal_anchor(causal_window_fix, expected):
    conds = {"num_video_frames": comfy.conds.CONDConstant(25)}
    _, _, calls = run_windows(cw.ContextSchedules.STATIC_STANDARD, 14, 4, 1, 25, dim=0, conds=conds, causal_window_fix=causal_window_fix)
    assert [x.shape[0] for x, _ in calls] == expected
    assert [c["num_video_frames"].cond for _, c in calls] == expected


def make_t2i_adapter(hint):
    model = comfy.t2i_adapter.adapter.Adapter_light(cin=192, channels=[8, 16, 32, 32], nums_rb=1)
    for p in model.parameters():
        torch.nn.init.constant_(p, 0.01)
    runs = []
    model.register_forward_hook(lambda *args: runs.append(1))
    adapter = comfy.controlnet.T2IAdapter(model, 3, 8, "nearest-exact", device=torch.device("cpu"))
    adapter.set_cond_hint(hint, 1.0, (0.0, 1.0))
    adapter.timestep_range = (1000.0, 0.0)
    return adapter, runs


def t2i_control(adapter, batch, batched_number):
    return adapter.get_control(torch.zeros(batch, 4, 8, 8), torch.ones(batch), {}, batched_number, {})


def test_core13_t2i_adapter_follows_batch_size():
    hint = torch.rand(2, 3, 64, 64, generator=torch.manual_seed(0))
    adapter, _ = make_t2i_adapter(hint)
    t2i_control(adapter, 4, 2)
    control = t2i_control(adapter, 2, 1)
    expected = t2i_control(make_t2i_adapter(hint)[0], 2, 1)

    features = [x for x in control["input"] if x is not None]
    assert len(features) > 0
    for x, y in zip(features, [x for x in expected["input"] if x is not None], strict=True):
        assert x.shape[0] == 2
        assert torch.allclose(x, y)
    h = torch.zeros_like(features[-1])
    assert torch.equal(apply_control(h.clone(), {"input": [features[-1]]}, "input"), features[-1])


def test_core13_single_hint_keeps_cached_features():
    adapter, runs = make_t2i_adapter(torch.rand(1, 3, 64, 64))
    for batch, batched_number in ((4, 2), (2, 1), (4, 2)):
        t2i_control(adapter, batch, batched_number)
    assert len(runs) == 1


def test_core15_lazy_linear_missing_weight_shape(monkeypatch):
    monkeypatch.setattr(comfy.memory_management, "aimdo_enabled", True)
    linear = comfy.ops.disable_weight_init.Linear(8, 3)
    linear.load_state_dict({"bias": torch.ones(3)}, strict=False)

    assert linear.weight.shape == (3, 8)
    assert torch.equal(linear(torch.zeros(1, 8)), torch.ones(1, 3))
