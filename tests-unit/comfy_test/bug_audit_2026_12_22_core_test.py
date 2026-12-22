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
