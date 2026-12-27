import pytest
import torch

from comfy.cli_args import args as cli_args

if not torch.cuda.is_available():
    cli_args.cpu = True

import comfy.samplers  # noqa: E402
import nodes  # noqa: E402
from comfy_extras import nodes_direct3d_v3, nodes_images, nodes_mask, nodes_post_processing, nodes_string  # noqa: E402


def test_mask_composite_paste_outside_destination_is_noop():
    destination = torch.rand(1, 64, 64)
    source = torch.ones(1, 32, 32)
    for x, y in ((70, 0), (0, 70), (64, 64)):
        out = nodes_mask.MaskComposite.execute(destination, source, x, y, "add").result[0]
        assert torch.equal(out, destination)


def test_mask_composite_partial_paste_unchanged():
    destination = torch.zeros(1, 8, 8)
    source = torch.ones(1, 4, 4)
    out = nodes_mask.MaskComposite.execute(destination, source, 6, 6, "add").result[0]
    expected = torch.zeros(1, 8, 8)
    expected[:, 6:, 6:] = 1.0
    assert torch.equal(out, expected)


@pytest.mark.parametrize("feather", [0, 16])
@pytest.mark.parametrize("x,y", [(80, 0), (0, 80), (64, 0), (0, 64)])
def test_latent_composite_paste_outside_is_noop(x, y, feather):
    to = {"samples": torch.rand(1, 4, 8, 8)}
    frm = {"samples": torch.rand(1, 4, 4, 4)}
    out = nodes.LatentComposite().composite(to, frm, x, y, feather=feather)[0]
    assert torch.equal(out["samples"], to["samples"])


def test_latent_composite_inside_unchanged():
    to = {"samples": torch.zeros(1, 4, 8, 8)}
    frm = {"samples": torch.ones(1, 4, 4, 4)}
    out = nodes.LatentComposite().composite(to, frm, 32, 32)[0]["samples"]
    expected = torch.zeros(1, 4, 8, 8)
    expected[:, :, 4:, 4:] = 1.0
    assert torch.equal(out, expected)


@pytest.mark.parametrize("node", [nodes_post_processing.Blur, nodes_post_processing.Sharpen])
def test_blur_sharpen_radius_larger_than_image(node):
    image = torch.rand(1, 16, 16, 3)
    kwargs = {"blur_radius": 31} if node is nodes_post_processing.Blur else {"sharpen_radius": 31, "alpha": 1.0}
    out = node.execute(image, sigma=1.0, **kwargs).result[0]
    assert out.shape == image.shape


def test_blur_small_radius_matches_reflect_padding(monkeypatch):
    monkeypatch.setattr(comfy.model_management, "get_torch_device", lambda: torch.device("cpu"))
    image = torch.rand(1, 16, 16, 3, generator=torch.Generator().manual_seed(0))
    out = nodes_post_processing.Blur.execute(image, 3, 1.0).result[0]
    kernel = nodes_post_processing.gaussian_kernel(7, 1.0, device=image.device, dtype=image.dtype).repeat(3, 1, 1).unsqueeze(1)
    padded = torch.nn.functional.pad(image.movedim(-1, 1), (3, 3, 3, 3), "reflect")
    expected = torch.nn.functional.conv2d(padded, kernel, padding=3, groups=3)[:, :, 3:-3, 3:-3].movedim(1, -1)
    assert torch.allclose(out, expected, rtol=0, atol=1e-6)


def test_image_scale_by_tiny_scale():
    out = nodes.ImageScaleBy().upscale(torch.rand(1, 32, 32, 3), "nearest-exact", 0.01)[0]
    assert out.shape == (1, 1, 1, 3)


def test_image_scale_by_normal_scale_unchanged():
    out = nodes.ImageScaleBy().upscale(torch.rand(1, 32, 32, 3), "nearest-exact", 0.5)[0]
    assert out.shape == (1, 16, 16, 3)


def test_latent_upscale_by_tiny_scale():
    out = nodes.LatentUpscaleBy().upscale({"samples": torch.rand(1, 4, 8, 8)}, "nearest-exact", 0.01)[0]
    assert out["samples"].shape == (1, 4, 1, 1)


def test_scale_to_total_pixels_small_target():
    out = nodes_post_processing.ImageScaleToTotalPixels.execute(torch.rand(1, 512, 512, 3), "nearest-exact", 0.01, 256).result[0]
    assert out.shape == (1, 256, 256, 3)


def test_scale_to_total_pixels_normal_unchanged():
    out = nodes_post_processing.ImageScaleToTotalPixels.execute(torch.rand(1, 512, 512, 3), "nearest-exact", 1.0, 64).result[0]
    assert out.shape == (1, 1024, 1024, 3)


@pytest.mark.parametrize("shape,size", [((1, 4000, 1, 3), 64), ((1, 64, 64, 3), 0)])
def test_scale_to_max_dimension_never_empty(shape, size):
    out = nodes_images.ImageScaleToMaxDimension.execute(torch.rand(*shape), "area", size).result[0]
    assert out.shape[1] >= 1 and out.shape[2] >= 1


def test_scale_to_max_dimension_normal_unchanged():
    out = nodes_images.ImageScaleToMaxDimension.execute(torch.rand(1, 100, 50, 3), "area", 64).result[0]
    assert out.shape == (1, 64, 32, 3)


@pytest.mark.parametrize("resize_type,key,value", [
    ("scale by multiplier", "multiplier", 0.01),
    ("scale longer dimension", "longer_size", 0),
    ("scale shorter dimension", "shorter_size", 0),
])
def test_resize_image_mask_never_empty(resize_type, key, value):
    resize = {"resize_type": nodes_post_processing.ResizeType(resize_type), key: value}
    out = nodes_post_processing.ResizeImageMaskNode.execute(torch.rand(1, 32, 32, 3), "area", resize).result[0]
    assert out.shape[1] >= 1 and out.shape[2] >= 1


def test_resize_image_mask_extreme_aspect_never_empty():
    resize = {"resize_type": nodes_post_processing.ResizeType("scale shorter dimension"), "shorter_size": 1}
    out = nodes_post_processing.ResizeImageMaskNode.execute(torch.rand(1, 4000, 1, 3), "area", resize).result[0]
    assert out.shape[1] >= 1 and out.shape[2] >= 1


def test_json_extract_string_objects_and_arrays_are_json():
    text = '{"a": true, "b": {"c": 1}, "h": [1, "é"], "d": "x", "e": null, "f": 1.5, "g": "é"}'
    extract = lambda key: nodes_string.JsonExtractString.execute(text, key).result[0]
    assert extract("a") == "True"
    assert extract("b") == '{"c": 1}'
    assert extract("h") == '[1, "é"]'
    assert extract("d") == "x"
    assert extract("e") == ""
    assert extract("f") == "1.5"
    assert extract("g") == "é"


class _Stop(Exception):
    pass


def test_direct3d_conditioning_accepts_2d_mask(monkeypatch):
    captured = {}

    def fake_encode_views(clip_vision, views, stages):
        captured["views"] = views
        raise _Stop

    monkeypatch.setattr(nodes_direct3d_v3, "_encode_views", fake_encode_views)
    images = torch.rand(1, 16, 16, 3)
    with pytest.raises(_Stop):
        nodes_direct3d_v3.Direct3DV3Conditioning.execute(None, "512", None, images, front_mask=torch.rand(8, 8))
    assert captured["views"][0][1].shape == (1, 16, 16)


def test_image_crop_to_mask_accepts_2d_mask():
    images = torch.rand(1, 64, 64, 3)
    mask = torch.zeros(64, 64)
    mask[16:48, 16:48] = 1.0
    out = nodes_images.ImageCropToMask.execute(images, mask, 32, 32, 1.0, 0, "#000000")
    assert out is not None


def test_ksampler_does_not_modify_callers_sigmas(monkeypatch):
    captured = {}

    def fake_sample(model, noise, positive, negative, cfg, device, sampler, sigmas, *args, **kwargs):
        captured["sigmas"] = sigmas
        return noise

    monkeypatch.setattr(comfy.samplers, "sample", fake_sample)
    ks = comfy.samplers.KSampler.__new__(comfy.samplers.KSampler)
    ks.model = None
    ks.device = "cpu"
    ks.sampler = "euler"
    ks.model_options = {}
    sigmas = torch.tensor([4.0, 3.0, 2.0, 1.0, 0.5, 0.0])
    original = sigmas.clone()
    ks.sample(torch.zeros(1, 4, 8, 8), None, None, 1.0, last_step=3, force_full_denoise=True, sigmas=sigmas)
    assert torch.equal(sigmas, original)
    assert captured["sigmas"].tolist() == [4.0, 3.0, 2.0, 0.0]
