import pytest
import torch

from comfy.cli_args import args as cli_args

if not torch.cuda.is_available():
    cli_args.cpu = True

from comfy_extras.nodes_wandancer import WanDancerEncodeAudio, WanDancerVideo  # noqa: E402


class StubVAE:
    def encode(self, px):
        f, h, w, c = px.shape
        return torch.randn(1, 16, (f - 1) // 4 + 1, h // 8, w // 8)


def _concat_mask(width, height, length, mask):
    pos = [[torch.zeros(1, 4), {}]]
    neg = [[torch.zeros(1, 4), {}]]
    img = torch.rand(1, height, width, 3)
    out = WanDancerVideo.execute(pos, neg, StubVAE(), width, height, length, start_image=img, mask=mask)
    return out[0][0][1]["concat_mask"]


def _expected_concat_mask(mask, latent_h, latent_w):
    expected = 1 - torch.nn.functional.interpolate(mask.unsqueeze(0), size=(latent_h, latent_w), mode="nearest-exact")
    expected = torch.cat([torch.repeat_interleave(expected[:, 0:1], repeats=4, dim=1), expected[:, 1:]], dim=1)
    return expected.view(1, expected.shape[1] // 4, 4, latent_h, latent_w).transpose(1, 2)


def test_n3_dancer_mask_non_square_latent_layout():
    height, width, length = 64, 96, 9
    mask = torch.rand(length, height, width).round()
    concat_mask = _concat_mask(width, height, length, mask)
    assert concat_mask.shape == (1, 4, 3, 8, 12)
    assert torch.equal(concat_mask, _expected_concat_mask(mask, 8, 12))


def test_n3_dancer_mask_square_latent_unchanged():
    size, length = 64, 9
    mask = torch.rand(length, size, size).round()
    concat_mask = _concat_mask(size, size, length, mask)
    expected = _expected_concat_mask(mask, 8, 8)
    assert torch.equal(concat_mask, expected)


def test_n6_dancer_encode_audio_short_audio():
    audio = {"waveform": torch.randn(1, 1, 22050), "sample_rate": 22050}
    audio_encoder_output, _ = WanDancerEncodeAudio.execute(149, 1.0, audio)
    feature = audio_encoder_output["audio_feature"]
    assert audio_encoder_output["fps"] == pytest.approx(30.0 / max(int(feature.shape[1] / 149 + 0.5), 1))


def test_n6_dancer_encode_audio_long_audio_unchanged():
    audio = {"waveform": torch.randn(1, 1, 22050 * 8), "sample_rate": 22050}
    audio_encoder_output, _ = WanDancerEncodeAudio.execute(40, 1.0, audio)
    frames = audio_encoder_output["audio_feature"].shape[1]
    assert audio_encoder_output["fps"] == float(30 / int(frames / 40 + 0.5))
