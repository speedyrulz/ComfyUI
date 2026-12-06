import torch

from comfy.cli_args import args as cli_args

if not torch.cuda.is_available():
    cli_args.cpu = True

import comfy_extras.nodes_post_processing  # noqa: E402,F401  (nodes_latent alone hits a circular import)
from comfy_extras.nodes_latent import LatentInterpolate  # noqa: E402


def _interpolate(s1, s2, ratio):
    return LatentInterpolate.execute({"samples": s1}, {"samples": s2}, ratio).args[0]["samples"]


def test_x3_latent_interpolate_batch_matches_per_sample():
    torch.manual_seed(0)
    s1 = torch.randn(2, 4, 8, 8)
    s2 = torch.randn(2, 4, 8, 8)
    out = _interpolate(s1, s2, 0.3)
    for i in range(2):
        assert torch.allclose(out[i], _interpolate(s1[i:i + 1], s2[i:i + 1], 0.3)[0], atol=1e-6)


def test_x3_latent_interpolate_batch_equal_to_channels_matches_per_sample():
    torch.manual_seed(0)
    s1 = torch.randn(4, 4, 8, 8)
    s2 = torch.randn(4, 4, 8, 8)
    out = _interpolate(s1, s2, 0.3)
    for i in range(4):
        assert torch.allclose(out[i], _interpolate(s1[i:i + 1], s2[i:i + 1], 0.3)[0], atol=1e-6)


def test_x3_latent_interpolate_ratio_one_returns_first_latent():
    torch.manual_seed(0)
    s1 = torch.randn(2, 4, 8, 8)
    assert torch.allclose(_interpolate(s1, torch.randn(2, 4, 8, 8), 1.0), s1, atol=1e-5)


def test_x3_latent_interpolate_video_latent_batch_one():
    torch.manual_seed(0)
    s1 = torch.randn(1, 4, 3, 8, 8)
    out = _interpolate(s1, torch.randn(1, 4, 3, 8, 8), 1.0)
    assert out.shape == s1.shape
    assert torch.allclose(out, s1, atol=1e-5)
