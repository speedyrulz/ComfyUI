

import numpy as np
import pytest
import torch

from comfy.cli_args import args

if not torch.cuda.is_available():
    args.cpu = True

from comfy_api_nodes.util.conversions import tensor_to_pil  # noqa: E402


@pytest.mark.parametrize("shape", [(1, 4, 6, 1), (4, 6, 1), (1, 4, 1, 1)])
def test_tensor_to_pil_encodes_one_channel_masks(shape):
    mask = torch.zeros(shape)
    mask[..., 0, :, 0] = 1.0
    image = tensor_to_pil(mask)
    assert image.mode == "L"
    assert np.array_equal(np.array(image), mask.reshape(4, -1).numpy() * 255)
