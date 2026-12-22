import asyncio

import numpy as np
import pytest
import torch

from comfy.cli_args import args

if not torch.cuda.is_available():
    args.cpu = True

from comfy_api_nodes import nodes_recraft  # noqa: E402
from comfy_api_nodes.util.conversions import tensor_to_bytesio  # noqa: E402
from comfy_api_nodes.util.conversions import tensor_to_pil  # noqa: E402


@pytest.mark.parametrize("shape", [(1, 4, 6, 1), (4, 6, 1), (1, 4, 1, 1)])
def test_tensor_to_pil_encodes_one_channel_masks(shape):
    mask = torch.zeros(shape)
    mask[..., 0, :, 0] = 1.0
    image = tensor_to_pil(mask)
    assert image.mode == "L"
    assert np.array_equal(np.array(image), mask.reshape(4, -1).numpy() * 255)


def test_recraft_inpainting_repeats_a_single_mask_over_the_image_batch(monkeypatch):
    sent = []

    async def fake_request(cls, image, mask, **kwargs):
        sent.append(mask)
        return [tensor_to_bytesio(image)]

    monkeypatch.setattr(nodes_recraft, "handle_recraft_file_request", fake_request)
    mask = torch.zeros(1, 8, 8)
    mask[:, :4] = 1.0
    out = asyncio.run(
        nodes_recraft.RecraftImageInpaintingNode.execute(
            image=torch.stack([torch.zeros(8, 8, 3), torch.ones(8, 8, 3)]), mask=mask, prompt="p", n=1, seed=0
        )
    )
    assert len(sent) == 2
    assert all(torch.equal(m, mask.unsqueeze(-1)) for m in sent)
    assert out.args[0].mean(dim=(1, 2, 3)).tolist() == [0.0, 1.0]
