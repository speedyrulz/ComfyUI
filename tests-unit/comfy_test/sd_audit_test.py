from types import SimpleNamespace

import pytest
import torch

from comfy.cli_args import args as cli_args

if not torch.cuda.is_available():
    cli_args.cpu = True

import comfy.sd  # noqa: E402
import comfy.utils  # noqa: E402


def _encode(a):
    return torch.nn.functional.avg_pool2d(a, 8)[:, :1].repeat(1, 4, 1, 1) * 0.5 + a.mean()


def _vae():
    return SimpleNamespace(
        first_stage_model=SimpleNamespace(encode=_encode),
        process_input=lambda x: x,
        vae_dtype=torch.float32,
        device=torch.device("cpu"),
        output_device=torch.device("cpu"),
        vae_output_dtype=lambda: torch.float32,
        downscale_ratio=8,
        latent_channels=4,
    )


def _old_encode_tiled(p, tile_x, tile_y, overlap):
    s = comfy.utils.tiled_scale(p, _encode, tile_x, tile_y, overlap, upscale_amount=1 / 8, out_channels=4)
    s += comfy.utils.tiled_scale(p, _encode, tile_x * 2, tile_y // 2, overlap, upscale_amount=1 / 8, out_channels=4)
    s += comfy.utils.tiled_scale(p, _encode, tile_x // 2, tile_y * 2, overlap, upscale_amount=1 / 8, out_channels=4)
    s /= 3.0
    return s


@pytest.mark.parametrize("tile,overlap", [(64, 32), (64, 64), (128, 64), (512, 256), (512, 300)])
def test_b1_encode_tiled_overlap_at_least_half_tile(tile, overlap):
    pixels = torch.rand(1, 3, 1024, 768, generator=torch.Generator().manual_seed(0))
    with torch.inference_mode():
        out = comfy.sd.VAE.encode_tiled_(_vae(), pixels, tile_x=tile, tile_y=tile, overlap=overlap)
        expected = _old_encode_tiled(pixels, tile, tile, tile // 4)
    assert torch.isfinite(out).all()
    assert torch.equal(out, expected)


@pytest.mark.parametrize("size,tile_x,tile_y,overlap", [
    ((1024, 768), 512, 512, 64),
    ((1024, 768), 64, 64, 24),
    ((320, 768), 256, 128, 56),
    ((200, 200), 512, 512, 300),  # fits in every tile, overlap unused
    ((1200, 64), 128, 512, 96),  # non-square tile that works with a large overlap
])
def test_b1_encode_tiled_working_cases_unchanged(size, tile_x, tile_y, overlap):
    pixels = torch.rand(2, 3, *size, generator=torch.Generator().manual_seed(1))
    with torch.inference_mode():
        out = comfy.sd.VAE.encode_tiled_(_vae(), pixels, tile_x=tile_x, tile_y=tile_y, overlap=overlap)
        expected = _old_encode_tiled(pixels, tile_x, tile_y, overlap)
    assert torch.isfinite(expected).all()
    assert torch.equal(out, expected)


def test_a3_1_diffusion_model_fallback_keeps_options(monkeypatch):
    seen = {}

    def fake_load(sd, model_options={}, metadata=None, disable_dynamic=False):
        seen.update(model_options=model_options, metadata=metadata, disable_dynamic=disable_dynamic)
        return "model"

    monkeypatch.setattr(comfy.sd, "load_diffusion_model_state_dict", fake_load)
    monkeypatch.setattr(comfy.sd.model_detection, "model_config_from_unet", lambda *args, **kwargs: None)
    options = {"dtype": torch.float16, "load_device": torch.device("cpu")}
    out = comfy.sd.load_state_dict_guess_config({"x.weight": torch.zeros(2, 2)}, model_options=options, metadata={"a": "b"}, disable_dynamic=True)
    assert out[0] == "model"
    assert seen["model_options"] is options
    assert seen["disable_dynamic"] is True
    assert seen["metadata"] == {"a": "b"}
