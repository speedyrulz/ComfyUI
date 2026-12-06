from unittest.mock import MagicMock

import pytest
import torch

from comfy.cli_args import args as cli_args

if not torch.cuda.is_available():
    cli_args.cpu = True

from comfy_extras.nodes_wan import Wan22ImageToVideoLatent, WanInfiniteTalkToVideo  # noqa: E402


class StubVAE:
    def encode(self, px):
        f, h, w, c = px.shape
        return torch.ones(1, 48, (f - 1) // 4 + 1, h // 16, w // 16)


def test_d2_wan22_latent_without_start_image_honours_batch_size():
    out = Wan22ImageToVideoLatent.execute(StubVAE(), 256, 256, 9, 4).result[0]
    assert out["samples"].shape == (4, 48, 3, 16, 16)
    assert not out["samples"].any()


def test_d2_wan22_latent_batch_one_and_start_image_unchanged():
    out = Wan22ImageToVideoLatent.execute(StubVAE(), 256, 256, 9, 1).result[0]
    assert out["samples"].shape == (1, 48, 3, 16, 16)
    assert "noise_mask" not in out
    start_image = torch.rand(1, 256, 256, 3)
    single = Wan22ImageToVideoLatent.execute(StubVAE(), 256, 256, 9, 1, start_image).result[0]
    batched = Wan22ImageToVideoLatent.execute(StubVAE(), 256, 256, 9, 3, start_image).result[0]
    assert batched["samples"].shape[0] == 3 and torch.equal(batched["samples"][2:], single["samples"])
    assert torch.equal(batched["noise_mask"][1:2], single["noise_mask"])


def test_d1_infinite_talk_requires_start_image_or_previous_frames():
    audio = {"encoded_audio_all_layers": [torch.zeros(1, 100, 512) for _ in range(3)]}
    cond = [[torch.zeros(1, 4, 8), {}]]
    with pytest.raises(ValueError):
        WanInfiniteTalkToVideo.execute({"mode": "single_speaker"}, MagicMock(), MagicMock(), cond, cond, MagicMock(), 256, 256, 9, audio, 9)
