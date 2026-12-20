import numpy as np
import pytest
import torch

from comfy.cli_args import args

if not torch.cuda.is_available():
    args.cpu = True

from comfy_api_nodes.util.conversions import tensor_to_pil  # noqa: E402


def test_tensor_to_pil_clips_out_of_range_values():
    image = torch.tensor([[[1.02, -0.02, 0.5]]])
    assert np.array(tensor_to_pil(image)).tolist() == [[[255, 0, 127]]]


def test_tensor_to_pil_in_range_values_unchanged():
    image = torch.rand(8, 8, 3)
    expected = (image.numpy() * 255).astype(np.uint8)
    assert np.array_equal(np.array(tensor_to_pil(image)), expected)


@pytest.mark.parametrize("shape", [(1, 16, 3), (16, 1, 3), (1, 16, 4)])
def test_tensor_to_pil_one_pixel_wide_or_high(shape):
    image = tensor_to_pil(torch.rand(*shape))
    assert image.size == (shape[1], shape[0])
