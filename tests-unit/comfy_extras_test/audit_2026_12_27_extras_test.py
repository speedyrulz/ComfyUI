import math

import pytest
import torch

from comfy.cli_args import args as cli_args

if not torch.cuda.is_available():
    cli_args.cpu = True

import comfy.sampler_helpers  # noqa: E402
from comfy_extras import compositor_blend, nodes_dataset, nodes_post_processing  # noqa: E402
from comfy_extras import nodes_latent  # noqa: E402


@pytest.mark.parametrize("degrees,expected", [(90, (128, -128, 768, 1024)), (180, (0, 0, 1024, 768)), (270, (128, -128, 768, 1024)), (360, (0, 0, 1024, 768))])
def test_layer_rotated_by_a_right_angle_keeps_its_size(degrees, expected):
    assert compositor_blend.placed_bounds(0, 0, 1024, 768, math.radians(degrees)) == expected
    x, y, w, h = compositor_blend.placed_bounds(0, 0, 1024, 768, math.radians(degrees + 1))
    assert w > expected[2] and h > expected[3]


def test_text_nodes_output_text_and_not_a_list():
    assert nodes_dataset.TruncateTextNode.execute("Hello World", max_length=5).args[0] == "Hello"
    assert not nodes_dataset.TruncateTextNode.define_schema().outputs[0].is_output_list
    assert nodes_dataset.MergeTextListsNode.execute(["a", "b"]).args[0] == ["a", "b"]
    assert nodes_dataset.MergeTextListsNode.define_schema().outputs[0].is_output_list


def masked_latent(columns, width=16, fill=0.0):
    """A latent whose mask, in pixels, repaints the given latent columns."""
    mask = torch.zeros(1, 1, 64, width * 8)
    mask[..., columns.start * 8:columns.stop * 8] = 1.0
    return {"samples": torch.full((1, 4, 8, width), fill), "noise_mask": mask}


def repainted_columns(latent):
    """Latent columns that the sampler repaints, for each image of the batch."""
    samples = latent["samples"]
    mask = comfy.sampler_helpers.prepare_mask(latent["noise_mask"], samples.shape, "cpu")
    assert mask.shape[0] == samples.shape[0]
    return [m.amax(dim=tuple(range(m.ndim - 1))).nonzero().flatten().tolist() for m in mask]


@pytest.mark.parametrize("batch", [lambda a, b: nodes_post_processing.batch_latents([a, b]), lambda a, b: nodes_latent.LatentBatch.execute(a, b).args[0]])
def test_batch_latents_keeps_the_mask_of_every_latent(batch):
    left, right, unmasked = masked_latent(range(0, 8)), masked_latent(range(8, 16)), {"samples": torch.zeros(2, 4, 8, 16)}
    assert repainted_columns(batch(left, right)) == [[*range(8)], [*range(8, 16)]]
    assert repainted_columns(batch(left, unmasked)) == [[*range(8)], [*range(16)], [*range(16)]]
    assert repainted_columns(batch(unmasked, right)) == [[*range(16)], [*range(16)], [*range(8, 16)]]
    out = batch(unmasked, unmasked)
    assert "noise_mask" not in out and out["batch_index"] == [0, 1, 0, 1]


def test_batch_latents_joins_masks_of_video_latents():
    a = {"samples": torch.zeros(1, 4, 3, 8, 8), "noise_mask": torch.zeros(1, 1, 64, 64)}
    b = {"samples": torch.zeros(1, 4, 3, 8, 8), "noise_mask": torch.ones(1, 1, 3, 8, 8)}
    mask = nodes_post_processing.batch_latents([a, b])["noise_mask"]
    assert mask.shape == (2, 1, 3, 8, 8) and mask[0].max() == 0 and mask[1].min() == 1
