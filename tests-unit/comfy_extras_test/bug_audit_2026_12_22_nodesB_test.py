from types import SimpleNamespace

import av
import numpy as np
from PIL import Image
import pytest
import torch

from comfy.cli_args import args as cli_args

if not torch.cuda.is_available():
    cli_args.cpu = True

import folder_paths  # noqa: E402
from comfy.ldm.sam3.tracker import pack_masks  # noqa: E402
from comfy_api.latest import Types  # noqa: E402
from comfy_extras import (  # noqa: E402
    nodes_mask,
    nodes_mesh_postprocess,
    nodes_model_advanced,
    nodes_model_patch,
    nodes_painter,
    nodes_photomaker,
    nodes_post_processing,
    nodes_rebatch,
    nodes_rtdetr,
    nodes_sag,
    nodes_sam3,
    nodes_sam3d_body,
    nodes_sdupscale,
    nodes_stable3d,
    nodes_triposplat,
    nodes_video_model,
    nodes_wan,
    nodes_wanmove,
)


class StubVAE:
    latent_channels = 16

    def spacial_compression_encode(self):
        return 8

    def encode(self, pixels):
        """Keep the mean of every 8x8 patch, so that the latent shows what was encoded."""
        assert pixels.shape[-1] == 3
        latent = torch.nn.functional.avg_pool2d(pixels[::4].movedim(-1, 1), 8).mean(1)
        return latent[None, None].repeat(1, 16, 1, 1, 1)


def cond():
    return [[torch.zeros(1, 4, 8), {}]]


def rgba(rgb):
    """rgb with an alpha channel that must not end up in the result."""
    return torch.cat((rgb, torch.full_like(rgb[..., :1], 0.123)), dim=-1)


def test_1_phantom_subject_runs_without_images():
    positive, negative_text, negative_img_text, latent = nodes_wan.WanPhantomSubjectToVideo.execute(cond(), cond(), StubVAE(), 32, 32, 5, 1).args
    assert latent["samples"].shape == (1, 16, 2, 4, 4)
    for c in (positive, negative_text, negative_img_text):
        assert "time_dim_concat" not in c[0][1]


def test_2_first_last_frame_drops_alpha():
    start, end = torch.rand(1, 32, 32, 3), torch.rand(1, 32, 32, 3)
    for name, image in (("start_image", start), ("end_image", end)):
        rgb, alpha = [nodes_wan.WanFirstLastFrameToVideo.execute(cond(), cond(), StubVAE(), 32, 32, 9, 1, **{name: i}).args[0][0][1] for i in (image, rgba(image))]
        assert torch.equal(rgb["concat_latent_image"], alpha["concat_latent_image"])
        assert torch.equal(rgb["concat_mask"], alpha["concat_mask"])


def test_3_sound_to_video_drops_ref_motion_alpha():
    motion = torch.rand(5, 32, 32, 3)
    rgb, alpha = [nodes_wan.WanSoundImageToVideo.execute(cond(), cond(), StubVAE(), 32, 32, 9, 1, ref_motion=m).args[0][0][1]["reference_motion"] for m in (motion, rgba(motion))]
    assert torch.equal(rgb, alpha)


@pytest.mark.parametrize("with_alpha", (("background_video",), ("face_video",), ("continue_motion",)))
def test_4_animate_drops_video_alpha(with_alpha):
    videos = {name: torch.rand(9, 32, 32, 3) for name in ("background_video", "face_video", "continue_motion")}
    mixed = {name: rgba(video) if name in with_alpha else video for name, video in videos.items()}
    rgb, alpha = [nodes_wan.WanAnimateToVideo.execute(cond(), cond(), StubVAE(), 32, 32, 13, 1, 5, 5, **v).args[0][0][1] for v in (videos, mixed)]
    assert alpha["face_video_pixels"].shape == (1, 3, 9, 512, 512)
    assert torch.equal(rgb["face_video_pixels"], alpha["face_video_pixels"])
    assert torch.equal(rgb["concat_latent_image"], alpha["concat_latent_image"])


def test_6_track_hidden_at_frame_0_copies_no_feature():
    feature = torch.arange(3 * 4 * 4).float().reshape(1, 1, 3, 4, 4)
    hidden = [[-1, -1], [0, 1], [0, 2]]
    visible = [[1, 1], [2, 1], [3, 1]]
    out = nodes_wanmove.replace_feature(feature.clone(), torch.tensor([[hidden, visible]]))
    expected = feature.clone()
    expected[0, 0, 1, 2, 1] = expected[0, 0, 2, 3, 1] = feature[0, 0, 0, 1, 1]
    assert torch.equal(out, expected)


@pytest.mark.parametrize("extra_frames, channels", ((3, 3), (0, 4)))
def test_7_8_visualize_tracks_with_extra_frames_or_alpha(extra_frames, channels):
    images = torch.rand(4 + extra_frames, 32, 32, 3)
    tracks = {"track_path": torch.tensor([[[4., 4.]], [[8., 8.]], [[12., 12.]], [[16., 16.]]]), "track_visibility": torch.ones(4, 1, dtype=torch.bool)}
    expected = nodes_wanmove.WanMoveVisualizeTracks.execute(images[:4], 4, 4, 0.75, 2, tracks=tracks).args[0]
    out = nodes_wanmove.WanMoveVisualizeTracks.execute(rgba(images) if channels == 4 else images, 4, 4, 0.75, 2, tracks=tracks).args[0]
    assert expected.shape == (4, 32, 32, 3)
    assert torch.equal(out, expected)


def test_9_svd_augmentation_drops_alpha():
    clip_vision = SimpleNamespace(encode_image=lambda image: SimpleNamespace(image_embeds=torch.zeros(1, 8)))
    image = torch.rand(1, 32, 32, 3)
    out = []
    for i in (image, rgba(image)):
        torch.manual_seed(0)
        positive = nodes_video_model.SVD_img2vid_Conditioning().encode(clip_vision, i, StubVAE(), 32, 32, 4, 127, 6, 0.1)[0]
        out.append(positive[0][1]["concat_latent_image"])
    assert out[0].shape == out[1].shape == (1, 16, 1, 4, 4)
    assert torch.allclose(out[0], out[1], atol=0.1)


@pytest.mark.parametrize("shape", ((2, 4, 48), (2, 4, 3, 4, 4)))
def test_10_rescale_cfg_uses_one_scale_per_batch_item(shape):
    patched = []
    model = SimpleNamespace(get_model_object=lambda name: None, clone=lambda: SimpleNamespace(set_model_sampler_cfg_function=patched.append))
    nodes_model_advanced.RescaleCFG().patch(model, 0.7)
    x, cond, uncond = torch.randn(3, *shape)

    def run(shape):
        return patched[0]({"input": x.reshape(shape), "cond": cond.reshape(shape), "uncond": uncond.reshape(shape), "cond_scale": 5.0, "sigma": torch.tensor([1.0, 2.0])})

    # the scale depends only on the values, so the 4D layout gives the same result
    assert torch.allclose(run(shape), run((2, 4, 12, -1)).reshape(shape), atol=1e-5)


def test_11_painter_drops_alpha_of_painted_image(monkeypatch, tmp_path):
    monkeypatch.setattr(folder_paths, "input_directory", str(tmp_path))
    monkeypatch.setattr(folder_paths, "temp_directory", str(tmp_path))
    Image.new("RGBA", (32, 32), (255, 0, 0, 128)).save(tmp_path / "mask.png")
    image = torch.rand(1, 32, 32, 3)
    rgb, alpha = [nodes_painter.PainterNode.execute("mask.png", 32, 32, image=i).args[0] for i in (image, rgba(image))]
    assert alpha.shape == (1, 32, 32, 3)
    assert torch.equal(rgb, alpha)
    assert nodes_painter.PainterNode.execute("", 32, 32, image=rgba(image)).args[0].shape == (1, 32, 32, 4)


@pytest.mark.parametrize("chunks", (1, 2))
def test_12_photomaker_mask_covers_long_prompts(chunks):
    seen = {}

    def photomaker(id_pixel_values, prompt_embeds, class_tokens_mask):
        seen["mask"] = class_tokens_mask
        return prompt_embeds

    photomaker.load_device = torch.device("cpu")
    clip = SimpleNamespace(
        tokenize=lambda text, return_word_ids: {"g": [[(1, 1.0, 0)] * 77] * chunks},
        encode_from_tokens=lambda tokens, return_pooled: (torch.zeros(1, 77 * len(tokens["g"]), 8), torch.zeros(1, 8)),
    )
    nodes_photomaker.PhotoMakerEncode.execute(photomaker, torch.rand(1, 32, 32, 3), clip, "a man photomaker")
    assert seen["mask"].shape == (1, 77 * chunks)
    assert seen["mask"].nonzero().tolist() == [[0, 2]]


def test_13_uso_style_embedding_follows_sampling_batch():
    style = torch.rand(1, 4, 8)
    patch = nodes_model_patch.UsoStyleProjectorPatch(SimpleNamespace(model=lambda x: style), torch.zeros(3, 1, 4, 8))
    txt = torch.rand(2, 6, 8)
    out = patch({"txt": txt, "txt_ids": torch.ones(2, 6, 3)})
    assert torch.equal(out["txt"], torch.cat((style.repeat(2, 1, 1), txt), dim=1))
    assert torch.equal(out["txt_ids"], torch.cat((torch.zeros(2, 4, 3), torch.ones(2, 6, 3)), dim=1))


def test_15_sag_blur_sigma_0_does_not_blur():
    x = torch.rand(1, 4, 16, 16)
    assert torch.equal(nodes_sag.create_blur_map(x, torch.ones(1, 16, 16), sigma=0.0), x)


def test_16_pooled_cdf_counts_past_2_24_pixels():
    # 9 black and 3 white frames of 2^21 pixels, the black bin gets more than 2^24
    frames = torch.zeros(1, 1, 1, 1).expand(9, 1024, 2048, 1), torch.ones(1, 1, 1, 1).expand(3, 1024, 2048, 1)

    class Video:
        shape = (12, 1024, 2048, 1)

        def __getitem__(self, i):
            return frames[0][i] if i < 9 else frames[1][i - 9]

    cdf = nodes_post_processing.ColorTransfer._pooled_cdf(Video(), torch.device("cpu"))
    assert cdf[0, 0].item() == 0.75
    assert cdf[0, -1].item() == 1.0


def test_17_quantize_clamps_overshoot():
    image = torch.zeros(1, 8, 8, 3)
    image[:, 4:] = 1.02
    image[:, :2] = -0.02
    out = nodes_post_processing.Quantize.execute(image, 4, "none").args[0]
    assert torch.equal(out, image.clamp(0, 1))


def test_18_draw_bboxes_clamps_overshoot():
    image = torch.full((1, 8, 8, 3), 1.02)
    image[:, :4] = -0.02
    out = nodes_rtdetr.DrawBBoxes.execute([[]], image).args[0]
    assert torch.equal(out.cpu().float(), image.clamp(0, 1))


def test_19_rtdetr_drops_alpha(monkeypatch):
    monkeypatch.setattr(nodes_rtdetr.comfy.model_management, "load_model_gpu", lambda model: None)
    seen = []

    def diffusion_model(image, size):
        seen.append(image)
        return [{"scores": torch.tensor([0.9]), "boxes": torch.tensor([[1., 2., 4., 8.]]), "labels": torch.tensor([0])}]

    model = SimpleNamespace(model=SimpleNamespace(diffusion_model=diffusion_model))
    image = torch.rand(1, 16, 16, 3)
    rgb, alpha = [nodes_rtdetr.RTDETR_detect.execute(model, i, 0.5, "all", 5).args[0] for i in (image, rgba(image))]
    assert seen[1].shape == (1, 3, 640, 640)
    assert torch.equal(seen[0], seen[1])
    assert rgb == alpha and len(alpha[0]) == 1


def test_20_rebatch_latents_joins_masks_of_different_sizes():
    first = {"samples": torch.zeros(1, 4, 8, 8), "noise_mask": torch.zeros(1, 1, 64, 64)}
    second = {"samples": torch.ones(1, 4, 8, 8), "noise_mask": torch.full((1, 1, 100, 100), 0.5)}
    out, = nodes_rebatch.LatentRebatch.execute([first, second], [2]).args[0]
    assert torch.equal(out["samples"], torch.cat((first["samples"], second["samples"])))
    assert torch.equal(out["noise_mask"], torch.cat((torch.zeros(1, 1, 64, 64), torch.full((1, 1, 64, 64), 0.5))))
    # a mask that is not joined with another one keeps its size
    out = nodes_rebatch.LatentRebatch.execute([first, second], [1]).args[0]
    assert out[0]["noise_mask"].shape == (1, 1, 64, 64)


def test_21_sam3_track_preview_drops_alpha(monkeypatch, tmp_path):
    monkeypatch.setattr(folder_paths, "temp_directory", str(tmp_path))
    masks = torch.zeros(1, 1, 32, 32, dtype=torch.bool)
    masks[..., 8:20, 8:20] = True
    image = torch.rand(1, 32, 32, 3)
    for packed in (pack_masks(masks), None):
        track_data = {"packed_masks": packed, "orig_size": (32, 32), "n_frames": 1, "scores": [0.9]}
        frames = []
        for i in (image, rgba(image)):
            nodes_sam3.SAM3_TrackPreview.execute(track_data, i)
            path, = tmp_path.glob("*.mp4")
            with av.open(str(path)) as video:
                frames.append(next(video.decode(video=0)).to_ndarray(format="rgb24"))
            path.unlink()
        assert (frames[0] == frames[1]).all()


def sam3d_person(cam_t):
    return {
        "pred_vertices": np.array([[-1, -1, 0], [1, -1, 0], [0, 1, 0]], dtype=np.float32), "pred_cam_t": np.array(cam_t, dtype=np.float32), "focal_length": np.float32(40.0),
        "pred_keypoints_3d": np.zeros((70, 3), np.float32), "pred_keypoints_2d": np.full((70, 2), 16.0, np.float32), "global_rot": np.zeros(3, np.float32),
    }


@pytest.mark.parametrize("style", ("mesh", "openpose_2d", "openpose_3d", "scail"))
def test_22_sam3d_body_render_drops_background_alpha(style):
    pose_data = {"image_size": (32, 32), "frames": [[sam3d_person((0, 0, 5))]], "faces": np.array([[0, 1, 2]], dtype=np.int64)}
    background = torch.rand(1, 32, 32, 3)
    rgb, alpha = [nodes_sam3d_body.SAM3DBody_Render.execute(pose_data, background=b, render_style={"render_style": style}).args[0] for b in (background, rgba(background))]
    assert alpha.shape == (1, 32, 32, 3)
    assert torch.equal(rgb, alpha)


def test_23_sam3d_body_smooth_keeps_late_person_in_place():
    frames = [[sam3d_person((2, 0, 5))] if i >= 6 else [] for i in range(12)]
    out = nodes_sam3d_body.SAM3DBody_Smooth.execute({"frames": frames}, 1.0, "gaussian", 7, 30.0).args[0]["frames"]
    assert out[:6] == [[]] * 6
    for frame in out[6:]:
        np.testing.assert_allclose(frame[0]["pred_cam_t"], (2, 0, 5), rtol=1e-5)


def test_24_triposplat_conditioning_drops_alpha(monkeypatch):
    monkeypatch.setattr(nodes_triposplat.comfy.model_management, "load_model_gpu", lambda model: None)
    seen = []

    def model(pixel_values):
        seen.append(pixel_values)
        return (torch.zeros(1, 5, 8),)

    clip_vision = SimpleNamespace(patcher=None, load_device=torch.device("cpu"), model=model)
    vae = SimpleNamespace(encode=lambda pixels: torch.zeros(1, 128, 2, 2))
    image = torch.rand(1, 32, 32, 3)
    for i in (image, rgba(image)):
        nodes_triposplat.TripoSplatConditioning.execute(clip_vision, vae, i)
    assert seen[1].shape == (1, 3, 32, 32)
    assert torch.equal(seen[0], seen[1])


def test_25_sd_4x_upscale_conditioning_drops_alpha():
    image = torch.rand(1, 16, 16, 3)
    rgb, alpha = [nodes_sdupscale.SD_4XUpscale_Conditioning.execute(i, cond(), cond(), 4.0, 0.0).args[:2] for i in (image, rgba(image))]
    for a, b in zip(rgb, alpha):
        assert b[0][1]["concat_image"].shape == (1, 3, 16, 16)
        assert torch.equal(a[0][1]["concat_image"], b[0][1]["concat_image"])


def test_26_zero123_batched_moves_camera_embeddings():
    # the meta device stands in for a GPU that holds the CLIP vision output
    clip_vision = SimpleNamespace(encode_image=lambda image: SimpleNamespace(image_embeds=torch.zeros(1, 768, device="meta")))
    positive = nodes_stable3d.StableZero123_Conditioning_Batched.execute(clip_vision, torch.rand(1, 32, 32, 3), StubVAE(), 32, 32, 2, 0.0, 0.0, 0.0, 0.0).args[0]
    assert positive[0][0].device.type == "meta"
    assert positive[0][0].shape == (2, 1, 772)


@pytest.mark.parametrize("operation", ("multiply", "add", "subtract", "and", "or", "xor"))
def test_27_mask_composite_source_batch_on_single_destination(operation):
    destination = torch.ones(1, 8, 8)
    destination[:, 4:] = 0.0
    source = torch.stack((torch.zeros(4, 4), torch.ones(4, 4), torch.eye(4)))
    out = nodes_mask.MaskComposite.execute(destination, source, 2, 2, operation).args[0]
    single = [nodes_mask.MaskComposite.execute(destination, s[None], 2, 2, operation).args[0] for s in source]
    assert torch.equal(out, torch.cat(single))


def test_29_bake_normal_map_uses_the_single_high_poly_normals():
    vertices = torch.tensor([[-0.4, -0.4, 0.0], [0.4, -0.4, 0.0], [0.4, 0.4, 0.0], [-0.4, 0.4, 0.0]])
    faces = torch.tensor([[0, 1, 2], [0, 2, 3]])
    uvs = torch.tensor([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
    normals = torch.nn.functional.normalize(torch.tensor([0.3, 0.0, 1.0]), dim=0).expand(1, 4, 3)
    high = Types.MESH(vertices=vertices[None], faces=faces[None], normals=normals)
    one, two = [nodes_mesh_postprocess.BakeNormalMapFromMesh.execute(Types.MESH(vertices=vertices.repeat(b, 1, 1), faces=faces.repeat(b, 1, 1), uvs=uvs.repeat(b, 1, 1)), high, 32).args[0] for b in (1, 2)]
    assert two.shape == (2, 32, 32, 3)
    assert torch.equal(two, one.repeat(2, 1, 1, 1))


def test_31_paint_mesh_uses_voxel_centers():
    coords = torch.tensor([[x, 4, 4] for x in range(8)])
    colors = (torch.arange(8) / 7)[:, None].repeat(1, 3)
    # every vertex is inside voxel x, on either side of its center
    vertices = torch.tensor([[(x + offset) / 8 - 0.5, 4.5 / 8 - 0.5, 4.5 / 8 - 0.5] for x in range(8) for offset in (0.3, 0.7)])
    mesh = Types.MESH(vertices=vertices[None], faces=torch.tensor([[[0, 1, 2]]]))
    out = nodes_mesh_postprocess.PaintMesh.execute(mesh, Types.VOXEL(coords, colors, 8)).args[0]
    assert torch.allclose(out.vertex_colors[0].cpu(), colors.repeat_interleave(2, 0) ** 2.2)
