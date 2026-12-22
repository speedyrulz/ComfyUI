import io
from fractions import Fraction
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from PIL import Image

from comfy.cli_args import args as cli_args

if not torch.cuda.is_available():
    cli_args.cpu = True

import comfy.utils  # noqa: E402
import folder_paths  # noqa: E402
import nodes  # noqa: E402
import comfy_extras.nodes_post_processing  # noqa: E402, F401 - must come before nodes_latent
from comfy_api.latest import InputImpl, Types  # noqa: E402
from comfy_extras import (  # noqa: E402
    nodes_advanced_samplers,
    nodes_audio,
    nodes_cosmos,
    nodes_custom_sampler,
    nodes_dataset,
    nodes_frame_interpolation,
    nodes_hunyuan,
    nodes_hunyuan3d,
    nodes_hypertile,
    nodes_images,
    nodes_kandinsky5,
    nodes_latent,
    nodes_lt,
    nodes_lumina2,
)


@pytest.mark.parametrize("op", [
    lambda a, b: nodes.LatentFlip().flip(a, "x-axis: vertically"),
    lambda a, b: nodes.LatentFlip().flip(a, "y-axis: horizontally"),
    lambda a, b: nodes.LatentRotate().rotate(a, "90 degrees"),
    lambda a, b: nodes.LatentCrop().crop(a, 64, 80, 1024, 8),
    lambda a, b: nodes.LatentComposite().composite(a, b, 32, 16),
    lambda a, b: nodes.LatentComposite().composite(a, b, 32, 16, feather=16),
    lambda a, b: nodes.LatentComposite().composite(a, b, 32, 96, feather=16),
    lambda a, b: nodes.LatentBlend().blend(a, b, 0.25),
], ids=["flip_v", "flip_h", "rotate", "crop", "composite", "feather", "feather_cut", "blend"])
def test_1_latent_transforms_treat_video_frames_like_images(op):
    a, b = torch.rand(1, 4, 3, 14, 20), torch.rand(1, 4, 3, 6, 8)
    out = op({"samples": a}, {"samples": b})[0]["samples"]
    expected = [op({"samples": a[:, :, t]}, {"samples": b[:, :, t]})[0]["samples"] for t in range(3)]
    torch.testing.assert_close(out, torch.stack(expected, dim=2))


def test_2_renorm_cfg_renormalizes_each_sample():
    patches = []
    model = SimpleNamespace(model=SimpleNamespace(diffusion_model=SimpleNamespace(in_channels=2)))
    model.clone = lambda: SimpleNamespace(set_model_sampler_cfg_function=patches.append)
    nodes_lumina2.RenormCFG.execute(model, 100, 1.0)

    def cfg(cond, uncond):
        return -patches[0]({"cond_denoised": cond, "uncond_denoised": uncond, "cond_scale": 2.0, "timestep": torch.ones(cond.shape[0]), "input": torch.zeros_like(cond)})

    cond = torch.ones(2, 2, 2, 2)
    uncond = torch.stack([torch.zeros(2, 2, 2), torch.full((2, 2, 2), 1.5)])
    # The first sample grows to 2.0 and is scaled back to the norm of cond, the second shrinks to 0.5 and is kept.
    torch.testing.assert_close(cfg(cond, uncond), torch.stack([torch.ones(2, 2, 2), torch.full((2, 2, 2), 0.5)]))


@pytest.mark.parametrize("height, width", [(8, 16), (16, 8), (8, 8)])
def test_3_hypertile_tiles_are_compact(height, width):
    patches = {}
    model = SimpleNamespace(clone=lambda: SimpleNamespace(
        set_model_attn1_patch=lambda f: patches.update(attn_in=f),
        set_model_attn1_output_patch=lambda f: patches.update(attn_out=f)))
    nodes_hypertile.HyperTile.execute(model, 32, 1, 0, False)

    tokens = torch.arange(height * width).reshape(1, -1, 1)
    q, _, _ = patches["attn_in"](tokens, tokens, tokens, {"original_shape": (1, 4, height, width)})
    assert torch.equal(q[0].reshape(4, 4), tokens.reshape(height, width)[:4, :4])
    assert torch.equal(patches["attn_out"](q, {}), tokens)


@pytest.mark.parametrize("overlap", [32, 64, 128])
def test_4_vae_encode_tiled_overlap_not_smaller_than_tile(overlap):
    def encode_tiled(pixels, tile_x, tile_y, overlap, tile_t, overlap_t):
        return comfy.utils.tiled_scale_multidim(pixels.movedim(-1, 1), lambda a: torch.nn.functional.avg_pool2d(a, 8), tile=(tile_y, tile_x), overlap=overlap, upscale_amount=1 / 8, out_channels=3)

    pixels = torch.rand(1, 128, 128, 3)
    out = nodes.VAEEncodeTiled().encode(SimpleNamespace(encode_tiled=encode_tiled), pixels, 64, overlap)[0]["samples"]
    torch.testing.assert_close(out, torch.nn.functional.avg_pool2d(pixels.movedim(-1, 1), 8))


@pytest.mark.parametrize("tile_size", [32, 64, 128])
def test_5_vae_decode_audio_tiled_overlap_not_smaller_than_tile(tile_size):
    def decode_tiled(samples, tile_x, tile_y, overlap):
        return comfy.utils.tiled_scale_multidim(samples, lambda a: a.repeat_interleave(4, -1), tile=(tile_x,), overlap=overlap, upscale_amount=4, out_channels=2).movedim(1, -1).clone()

    latent = torch.rand(1, 2, 200) * 0.1
    out = nodes_audio.VAEDecodeAudioTiled.execute(SimpleNamespace(decode_tiled=decode_tiled), {"samples": latent}, tile_size, 64).result[0]["waveform"]
    torch.testing.assert_close(out, latent.repeat_interleave(4, -1))


@pytest.mark.parametrize("max_shift", [0.5, 1.3, 2.05])
def test_6_ltxv_scheduler_single_step_starts_at_one(max_shift):
    assert nodes_lt.LTXVScheduler.execute(1, max_shift, 0.95, True, 0.1).result[0].tolist() == pytest.approx([1.0, 0.0])
    two_steps = nodes_lt.LTXVScheduler.execute(2, max_shift, 0.95, True, 0.1).result[0]
    assert two_steps.tolist() == pytest.approx([1.0, 0.1, 0.0])


def test_7_ltxv_dilated_guide_is_kept_above_full_strength():
    def guide_mask(strength):
        cond = [[torch.zeros(1, 4, 8), {}]]
        noise_mask = nodes_lt.LTXVAddGuide.attach_guide_latent(
            cond, cond, torch.zeros(1, 128, 3, 4, 4), torch.ones(1, 1, 3, 1, 1), torch.ones(1, 128, 1, 2, 2), 0, strength, (8, 32, 32), latent_downscale_factor=2)[3]
        return noise_mask[0, 0, 3]

    expected = torch.full((4, 4), -1.0)
    expected[::2, ::2] = 0.0
    assert torch.equal(guide_mask(1.5) < 0, expected < 0)
    assert torch.equal(guide_mask(1.5), guide_mask(1.0))


def _make_video(path, rotated):
    ramp = torch.linspace(0, 1, 48)[:, None] * 0.6 + torch.linspace(0, 1, 64)[None] * 0.3
    frames = ramp[None, :, :, None] * torch.linspace(0.4, 1, 6)[:, None, None, None]
    buffer = io.BytesIO()
    InputImpl.VideoFromComponents(Types.VideoComponents(images=frames.expand(-1, -1, -1, 3), frame_rate=Fraction(6))).save_to(buffer)
    data = bytearray(buffer.getvalue())
    if rotated:
        # The display matrix sits 40 bytes into the version 0 tkhd payload.
        offset = data.index(b"tkhd", data.rindex(b"moov")) + 4 + 40
        matrix = [0, 1 << 16, 0, -(1 << 16), 0, 0, 0, 0, 1 << 30]
        data[offset:offset + 36] = b"".join(v.to_bytes(4, "big", signed=True) for v in matrix)
    path.write_bytes(data)
    return InputImpl.VideoFromFile(str(path))


@pytest.mark.parametrize("rotated, crop, size", [
    (False, None, (48, 64)),
    (False, (16, 8, 32, 24), (24, 32)),
    (True, None, (64, 48)),
    (True, (16, 8, 32, 24), (24, 32)),
])
def test_8_video_frame_sampling_applies_crop_and_rotation(tmp_path, rotated, crop, size):
    video = _make_video(tmp_path / "video.mp4", rotated)
    if crop is not None:
        video = video.as_cropped(*crop)
    sampled = nodes_dataset.VideoFrameSampleNode.execute(video, 6, "uniform", 0).result[0].get_components().images
    assert sampled.shape == (6, *size, 3)
    torch.testing.assert_close(sampled, video.get_components().images.to(sampled), atol=0.03, rtol=0)


def test_9_replace_video_latent_frames_keeps_destination_mask():
    mask = torch.rand(1, 1, 5, 4, 4)
    destination = {"samples": torch.zeros(1, 4, 5, 4, 4), "noise_mask": mask}
    source = {"samples": torch.ones(1, 4, 1, 4, 4), "noise_mask": torch.zeros(1, 1, 1, 4, 4)}
    out = nodes_latent.ReplaceVideoLatentFrames.execute(destination, 2, source).result[0]
    assert out["noise_mask"] is mask
    assert out["samples"][0, 0, :, 0, 0].tolist() == [0, 0, 1, 0, 0]
    assert "noise_mask" not in nodes_latent.ReplaceVideoLatentFrames.execute({"samples": destination["samples"]}, 2, source).result[0]


class _VideoVAE:
    """Each latent frame holds the value of the first pixel frame of its group."""
    def __init__(self, temporal, spatial=8, channels=16):
        self.downscale_index_formula = (temporal, spatial, spatial)
        self.channels = channels

    def encode(self, pixels):
        temporal, spatial, _ = self.downscale_index_formula
        self.encoded = pixels
        return pixels[None, None, ::temporal, ::spatial, ::spatial, 0].repeat(1, self.channels, 1, 1, 1)


@pytest.mark.parametrize("node, temporal", [(nodes_cosmos.CosmosPredict2ImageToVideoLatent, 4), (nodes_cosmos.CosmosImageToVideoLatent, 8)])
def test_10_cosmos_holds_every_latent_frame_of_a_clip(node, temporal):
    for held in (1, 2, 3):
        clip = torch.arange(1, (held - 1) * temporal + 2)[:, None, None, None].expand(-1, 16, 16, 3) / 100
        expected = clip[::temporal, 0, 0, 0]
        start = node.execute(_VideoVAE(temporal), 16, 16, 6 * temporal + 1, 1, start_image=clip).result[0]
        assert start["noise_mask"][0, 0, :, 0, 0].tolist() == [0.0] * held + [1.0] * (7 - held)
        torch.testing.assert_close(start["samples"][0, 0, :held, 0, 0], expected)
        end = node.execute(_VideoVAE(temporal), 16, 16, 6 * temporal + 1, 1, end_image=clip).result[0]
        assert end["noise_mask"][0, 0, :, 0, 0].tolist() == [1.0] * (7 - held) + [0.0] * held
        torch.testing.assert_close(end["samples"][0, 0, -held:, 0, 0], expected)


def test_11_normalize_video_latent_start_without_reference_frames():
    samples = torch.rand(1, 4, 5, 4, 4)
    for frames in (1, 2, 4):
        out = nodes_kandinsky5.NormalizeVideoLatentStart.execute({"samples": samples[:, :, :frames]}, 4, 5).result[0]["samples"]
        assert torch.equal(out, samples[:, :, :frames])
    samples[:, :, 4] *= 3
    out = nodes_kandinsky5.NormalizeVideoLatentStart.execute({"samples": samples}, 4, 5).result[0]["samples"]
    assert out.isfinite().all() and not torch.equal(out, samples)


@pytest.mark.parametrize("gains", [{"high_gain_dB": 6.0}, {"high_gain_dB": -6.0}, {"mid_gain_dB": 6.0}])
def test_12_equalizer_skips_bands_above_nyquist(gains):
    waveform = torch.sin(torch.arange(4000) * 0.3)[None, None] * 0.5
    settings = {"low_gain_dB": 0.0, "low_freq": 100, "mid_gain_dB": 0.0, "mid_freq": 4000, "mid_q": 0.707, "high_gain_dB": 0.0, "high_freq": 5000, **gains}
    out = nodes_audio.AudioEqualizer3Band.execute({"waveform": waveform, "sample_rate": 8000}, **settings).result[0]["waveform"]
    assert torch.equal(out, waveform)
    out = nodes_audio.AudioEqualizer3Band.execute({"waveform": waveform, "sample_rate": 16000}, **settings).result[0]["waveform"]
    assert out.isfinite().all() and not torch.equal(out, waveform)


def test_13_load_vae_finds_every_listed_video_tae(tmp_path, monkeypatch):
    for name in ("vae/taehv-mine", "vae_approx/taehv", "vae_approx/taehv1_5"):
        path = tmp_path / (name + ".safetensors")
        path.parent.mkdir(exist_ok=True)
        path.touch()
    for folder in ("vae", "vae_approx"):
        monkeypatch.setitem(folder_paths.folder_names_and_paths, folder, ([str(tmp_path / folder)], {".safetensors"}))
    loaded = []
    monkeypatch.setattr(nodes.comfy.utils, "load_torch_file", lambda path, **kwargs: (loaded.append(path), ({}, None))[1])
    monkeypatch.setattr(nodes.comfy.sd, "VAE", lambda **kwargs: SimpleNamespace(throw_exception_if_invalid=lambda: None, patcher=SimpleNamespace()))

    for name in ("taehv", "taehv1_5", "taehv-mine"):
        nodes.VAELoader().load_vae(name + ".safetensors")
    assert loaded == [str(tmp_path / "vae_approx" / "taehv.safetensors"), str(tmp_path / "vae_approx" / "taehv1_5.safetensors"), str(tmp_path / "vae" / "taehv-mine.safetensors")]


def test_14_ltxv_nodes_accept_mask_from_set_latent_noise_mask():
    mask = torch.ones(1, 128, 128)
    mask[:, :, 64:] = 0.0
    latent = nodes.SetLatentNoiseMask().set_mask({"samples": torch.zeros(1, 128, 3, 4, 4)}, mask)[0]
    expected = torch.ones(1, 1, 3, 4, 4)
    expected[..., 2:] = 0.0

    vae, image = _VideoVAE(8, 32, 128), torch.rand(1, 128, 128, 3)
    cond = [[torch.zeros(1, 4, 8), {}]]
    out = nodes_lt.LTXVAddGuide.execute(cond, cond, vae, latent, image, 0, 1.0).result[2]
    torch.testing.assert_close(out["noise_mask"], torch.cat([expected, torch.zeros(1, 1, 1, 4, 4)], dim=2))

    out = nodes_lt.LTXVImgToVideoInplace.execute(vae, image, latent, 1.0).result[0]
    expected[:, :, 0] = 0.0
    torch.testing.assert_close(out["noise_mask"], expected)
    assert latent["noise_mask"].shape == (1, 1, 128, 128) and latent["noise_mask"].mean() == 0.5


def test_15_ltxv_img_to_video_cuts_long_start_clip():
    vae = _VideoVAE(8, 32, 128)
    clip = torch.arange(33)[:, None, None, None].expand(-1, 64, 64, 3) / 33
    latent = nodes_lt.LTXVImgToVideo.execute([], [], clip, vae, 64, 64, 9, 1, 1.0).result[2]
    assert vae.encoded.shape[0] == 9
    torch.testing.assert_close(latent["samples"][0, 0, :, 0, 0], torch.tensor([0.0, 8 / 33]))


def test_17_dataset_images_16bit_gray_and_exif_rotation(tmp_path):
    Image.fromarray(np.array([[0, 32768], [16384, 65535]], dtype=np.uint16)).save(tmp_path / "gray.png")
    photo = Image.new("RGB", (32, 16))
    photo.paste((255, 255, 255), (0, 0, 16, 16))
    exif = photo.getexif()
    exif[0x112] = 6  # rotate 90 degrees clockwise to display
    photo.save(tmp_path / "photo.jpg", exif=exif)

    gray, photo = nodes_dataset.load_and_process_images(["gray.png", "photo.jpg"], str(tmp_path))
    torch.testing.assert_close(gray[0, :, :, 0], torch.tensor([[0.0, 0.5], [0.25, 1.0]]), atol=0.005, rtol=0)
    assert photo.shape == (1, 32, 16, 3)
    assert photo[0, :14].min() > 0.9 and photo[0, 18:].max() < 0.1


def test_18_latent_sharpen_filters_each_video_frame():
    sharpen = nodes_latent.LatentOperationSharpen.execute(2, 1.0, 0.1).result[0]
    latent = torch.rand(2, 4, 3, 8, 10)
    expected = torch.stack([sharpen(latent=latent[:, :, t]) for t in range(3)], dim=2)
    torch.testing.assert_close(sharpen(latent=latent), expected)


def _surface_net(size, start, stop):
    voxels = torch.zeros(1, size, size, size)
    voxels[0, start:stop, start:stop, start:stop] = 1.0
    mesh = nodes_hunyuan3d.VoxelToMesh.execute(SimpleNamespace(data=voxels), "surface net", 0.6).result[0]
    faces = mesh.faces[0]
    edges = torch.cat([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]).sort(1).values
    closed = bool((torch.unique(edges, dim=0, return_counts=True)[1] == 2).all())
    return mesh.vertices[0], faces, closed


def test_19_surface_net_single_voxel():
    vertices, faces, closed = _surface_net(5, 2, 3)
    assert vertices.shape == (8, 3) and faces.shape == (12, 3) and closed


def test_20_surface_net_is_closed_at_both_grid_edges():
    near, near_faces, near_closed = _surface_net(6, 0, 3)
    far, far_faces, far_closed = _surface_net(6, 3, 6)
    assert near_closed and far_closed
    assert near.shape == far.shape and near_faces.shape == far_faces.shape
    # Three voxels further along each axis is one unit in the -1..1 output range.
    torch.testing.assert_close(far.min(0).values, near.min(0).values + 1.0)
    torch.testing.assert_close(far.max(0).values, near.max(0).values + 1.0)


@pytest.mark.parametrize("direction, height, width", [("right", 11, 15), ("down", 11, 25)])
def test_21_image_stitch_keeps_same_size_image(direction, height, width):
    image1, image2 = torch.randint(0, 256, (2, 1, height, width, 3)) / 255.0
    out = nodes_images.ImageStitch.execute(image1, direction, True, 0, "white", image2).result[0]
    torch.testing.assert_close(out, torch.cat([image1, image2], dim=2 if direction == "right" else 1), atol=1 / 255, rtol=0)


@pytest.mark.parametrize("size, target, padding", [
    ((11, 11), (15, 15), 0),  # exact fit
    ((100, 1), (50, 50), 50 * 49),  # thin, one column stays
    ((10, 20), (15, 15), 15 * 8),  # 15 x 7.5 is still cut down to 7 rows
])
def test_22_resize_and_pad_size(size, target, padding):
    out = nodes_images.ResizeAndPadImage.execute(torch.zeros(1, *size, 3), target[1], target[0], "white", "bilinear").result[0]
    assert out.shape == (1, *target, 3)
    assert (out == 1.0).all(-1).sum() == padding


@pytest.mark.parametrize("node, frames", [(nodes_cosmos.CosmosImageToVideoLatent, 2), (nodes_cosmos.CosmosPredict2ImageToVideoLatent, 3)])
def test_23_cosmos_batch_size_without_images(node, frames):
    out = node.execute(None, 16, 16, 9, 3).result[0]
    assert out["samples"].shape == (3, 16, frames, 2, 2)


def test_24_lcm_upscale_leaves_callback_denoised_clean():
    kept = []
    out = nodes_advanced_samplers.sample_lcm_upscale(
        lambda x, sigma: torch.zeros_like(x), torch.rand(1, 4, 8, 8), torch.tensor([1.0, 0.5, 0.2]),
        callback=lambda d: kept.append(d["denoised"]), disable=True, total_upscale=1.0)
    assert [d.abs().max().item() for d in kept] == [0.0, 0.0]
    assert out.std() > 0


def test_25_resolution_bucket_separates_video_lengths():
    latents = [{"samples": torch.full((1, 4, frames, 8, 8), float(i))} for i, frames in enumerate((3, 5, 3))]
    out_latents, out_conds = nodes_dataset.ResolutionBucket.execute(latents, [["a"], ["b"], ["c"]]).result
    assert [tuple(x["samples"].shape) for x in out_latents] == [(2, 4, 3, 8, 8), (1, 4, 5, 8, 8)]
    assert out_latents[0]["samples"][:, 0, 0, 0, 0].tolist() == [0.0, 2.0]
    assert out_conds == [["a", "c"], ["b"]]


class _AverageModel(torch.nn.Module):
    def memory_used_forward(self, shape, dtype):
        return 0

    def extract_features(self, x):
        return x

    def forward(self, a, b, timestep, cache):
        return (a + b) / 2


def test_26_frame_interpolate_drops_alpha(monkeypatch):
    monkeypatch.setattr(nodes_frame_interpolation.model_management, "load_models_gpu", lambda *args, **kwargs: None)
    model = SimpleNamespace(load_device=torch.device("cpu"), model_dtype=lambda: torch.float32, model=_AverageModel())
    images = torch.rand(2, 8, 8, 4)
    out = nodes_frame_interpolation.FrameInterpolate.execute(model, images, 2).result[0]
    rgb = images[..., :3]
    torch.testing.assert_close(out.float(), torch.stack([rgb[0], rgb.mean(0), rgb[1]]))


def test_27_ltxv_preprocess_drops_alpha():
    image = torch.rand(1, 32, 32, 4)
    out = nodes_lt.LTXVPreprocess.execute(image, 35).result[0]
    assert torch.equal(out, nodes_lt.LTXVPreprocess.execute(image[..., :3], 35).result[0])


def test_28_set_first_sigma():
    execute = nodes_custom_sampler.SetFirstSigma.execute
    assert execute(torch.FloatTensor([]), 5.0).result[0].tolist() == []
    assert execute(torch.tensor([3.0, 1.0, 0.0]), 5.0).result[0].tolist() == [5.0, 1.0, 0.0]


def test_29_replace_video_latent_frames_negative_index():
    destination = {"samples": torch.zeros(1, 4, 5, 4, 4)}
    source = {"samples": torch.ones(1, 4, 2, 4, 4)}
    execute = nodes_latent.ReplaceVideoLatentFrames.execute
    assert execute(destination, -20, source).result[0] is destination
    assert execute(destination, -5, source).result[0]["samples"][0, 0, :, 0, 0].tolist() == [1, 1, 0, 0, 0]


def test_32_latent_upscale_loader_names_unsupported_file(tmp_path, monkeypatch):
    comfy.utils.save_torch_file({"a": torch.zeros(1)}, str(tmp_path / "other.safetensors"))
    monkeypatch.setitem(folder_paths.folder_names_and_paths, "latent_upscale_models", ([str(tmp_path)], {".safetensors"}))
    with pytest.raises(ValueError, match="other.safetensors"):
        nodes_hunyuan.LatentUpscaleModelLoader.execute("other.safetensors")


@pytest.mark.parametrize("height, width", [(4, 4), (12, 8), (8, 40), (17, 16)])
@pytest.mark.parametrize("dtype", [np.uint8, np.uint16])
def test_33_load_small_grayscale_image(tmp_path, monkeypatch, height, width, dtype):
    pixels = (np.random.default_rng(0).random((height, width)) * np.iinfo(dtype).max).astype(dtype)
    Image.fromarray(pixels).save(tmp_path / "small.png")
    monkeypatch.setattr(folder_paths, "input_directory", str(tmp_path))
    image = nodes.LoadImage().load_image("small.png")[0]
    expected = torch.from_numpy(pixels / np.iinfo(dtype).max).float()[None, :, :, None].expand(-1, -1, -1, 3)
    torch.testing.assert_close(image.float().cpu(), expected, atol=0.01, rtol=0)
