import math
import os
from types import SimpleNamespace

import numpy as np
import kornia
import pytest
import scipy.ndimage
import torch
from PIL import Image

from comfy.cli_args import args as cli_args

if not torch.cuda.is_available():
    cli_args.cpu = True

import comfy.model_management  # noqa: E402
import comfy.sampler_helpers  # noqa: E402
import folder_paths  # noqa: E402
import nodes  # noqa: E402
from comfy_extras import compositor_blend, nodes_canny, nodes_compositing, nodes_dataset, nodes_glsl, nodes_mask, nodes_morphology, nodes_post_processing, nodes_rebatch, nodes_upscale_model  # noqa: E402
from comfy_extras import nodes_latent  # noqa: E402


@pytest.mark.parametrize("degrees,expected", [(90, (128, -128, 768, 1024)), (180, (0, 0, 1024, 768)), (270, (128, -128, 768, 1024)), (360, (0, 0, 1024, 768))])
def test_layer_rotated_by_a_right_angle_keeps_its_size(degrees, expected):
    assert compositor_blend.placed_bounds(0, 0, 1024, 768, math.radians(degrees)) == expected
    x, y, w, h = compositor_blend.placed_bounds(0, 0, 1024, 768, math.radians(degrees + 1))
    assert w > expected[2] and h > expected[3]


def test_text_nodes_output_text_and_not_a_list():
    assert nodes_dataset.TruncateTextNode.execute("Hello World", max_length=5).args[0] == "Hello"
    assert not nodes_dataset.TruncateTextNode.define_schema().outputs[0].is_output_list
    assert nodes_dataset.MergeTextListsNode.execute(["a", "b"]).args[0] == ["a", "b"]
    assert nodes_dataset.MergeTextListsNode.define_schema().outputs[0].is_output_list


def masked_latent(columns, width=16, fill=0.0):
    """A latent whose mask, in pixels, repaints the given latent columns."""
    mask = torch.zeros(1, 1, 64, width * 8)
    mask[..., columns.start * 8:columns.stop * 8] = 1.0
    return {"samples": torch.full((1, 4, 8, width), fill), "noise_mask": mask}


def repainted_columns(latent):
    """Latent columns that the sampler repaints, for each image of the batch."""
    samples = latent["samples"]
    mask = comfy.sampler_helpers.prepare_mask(latent["noise_mask"], samples.shape, "cpu")
    assert mask.shape[0] == samples.shape[0]
    return [m.amax(dim=tuple(range(m.ndim - 1))).nonzero().flatten().tolist() for m in mask]


@pytest.mark.parametrize("batch", [lambda a, b: nodes_post_processing.batch_latents([a, b]), lambda a, b: nodes_latent.LatentBatch.execute(a, b).args[0]])
def test_batch_latents_keeps_the_mask_of_every_latent(batch):
    left, right, unmasked = masked_latent(range(0, 8)), masked_latent(range(8, 16)), {"samples": torch.zeros(2, 4, 8, 16)}
    assert repainted_columns(batch(left, right)) == [[*range(8)], [*range(8, 16)]]
    assert repainted_columns(batch(left, unmasked)) == [[*range(8)], [*range(16)], [*range(16)]]
    assert repainted_columns(batch(unmasked, right)) == [[*range(16)], [*range(16)], [*range(8, 16)]]
    out = batch(unmasked, unmasked)
    assert "noise_mask" not in out and out["batch_index"] == [0, 1, 0, 1]


def test_batch_latents_joins_masks_of_video_latents():
    a = {"samples": torch.zeros(1, 4, 3, 8, 8), "noise_mask": torch.zeros(1, 1, 64, 64)}
    b = {"samples": torch.zeros(1, 4, 3, 8, 8), "noise_mask": torch.ones(1, 1, 3, 8, 8)}
    mask = nodes_post_processing.batch_latents([a, b])["noise_mask"]
    assert mask.shape == (2, 1, 3, 8, 8) and mask[0].max() == 0 and mask[1].min() == 1


def test_masks_with_all_channels_join_masks_with_one():
    # Separate AV Latent returns such a video mask when only the audio had a mask
    video = {"samples": torch.zeros(1, 4, 3, 8, 8), "noise_mask": torch.zeros(1, 4, 3, 8, 8)}
    unmasked = {"samples": torch.zeros(1, 4, 3, 8, 8)}
    for mask in (nodes_post_processing.batch_latents([video, unmasked])["noise_mask"], nodes_latent.LatentBatch.execute(video, unmasked).args[0]["noise_mask"]):
        assert mask.shape == (2, 4, 3, 8, 8) and mask[0].max() == 0 and mask[1].min() == 1
    mask = nodes_latent.LatentConcat.execute(unmasked, video, "t").args[0]["noise_mask"]
    assert mask.shape == (1, 4, 6, 8, 8) and mask[:, :, :3].min() == 1 and mask[:, :, 3:].max() == 0


def test_latent_concat_and_cut_follow_with_the_mask():
    left, right = masked_latent(range(0, 4)), masked_latent(range(12, 16))
    unmasked = {"samples": torch.zeros(1, 4, 8, 16)}
    concat = nodes_latent.LatentConcat.execute
    assert repainted_columns(concat(left, right, "x").args[0]) == [[*range(4), *range(28, 32)]]
    assert repainted_columns(concat(left, right, "-x").args[0]) == [[*range(12, 20)]]
    assert repainted_columns(concat(left, unmasked, "x").args[0]) == [[*range(4), *range(16, 32)]]
    assert concat(left, right, "t").args[0]["noise_mask"] is left["noise_mask"]  # joins channels here
    assert "noise_mask" not in concat(unmasked, unmasked, "x").args[0]
    cut = nodes_latent.LatentCut.execute
    assert repainted_columns(cut(left, "x", 2, 8).args[0]) == [[0, 1]]
    assert repainted_columns(cut(left, "x", 8, 8).args[0]) == [[]]


def test_latent_cut_to_batch_cuts_the_mask_and_drops_the_batch_index():
    latent = {**masked_latent(range(0, 4)), "batch_index": [3]}
    out = nodes_latent.LatentCutToBatch.execute(latent, "x", 8).args[0]
    assert out["samples"].shape == (2, 4, 8, 8) and "batch_index" not in out
    assert repainted_columns(out) == [[*range(4)], []]
    s = torch.rand(1, 4, 8, 16)
    out = nodes_latent.LatentCutToBatch.execute({"samples": s, "batch_index": [3]}, "x", 5).args[0]
    assert torch.equal(out["samples"], torch.cat((s[..., :5], s[..., 5:10], s[..., 10:15])))
    out = nodes_latent.LatentCutToBatch.execute({"samples": s, "batch_index": [3]}, "x", 99).args[0]
    assert torch.equal(out["samples"], s) and out["batch_index"] == [3]


def test_crop_latent_crops_the_noise_mask():
    left = masked_latent(range(0, 4))
    crop = nodes.LatentCrop().crop
    assert repainted_columns(crop(left, 64, 64, 0, 0)[0]) == [[*range(4)]]
    assert repainted_columns(crop(left, 64, 64, 16, 0)[0]) == [[0, 1]]
    assert repainted_columns(crop(left, 64, 64, 64, 0)[0]) == [[]]
    video = {"samples": torch.zeros(1, 4, 3, 8, 16), "noise_mask": left["noise_mask"]}
    assert crop(video, 64, 64, 64, 0)[0]["noise_mask"].shape == (1, 1, 3, 8, 8)


def test_rebatch_latents_keeps_the_other_keys():
    empty = {"samples": torch.zeros(3, 4, 8, 8), "downscale_ratio_spacial": 8}
    other = {"samples": torch.ones(1, 4, 8, 4), "type": "x"}
    out = nodes_rebatch.LatentRebatch.execute([empty, other], [2]).args[0]
    assert [set(o) for o in out] == [{"samples", "batch_index", "downscale_ratio_spacial"}] * 2 + [{"samples", "batch_index", "type"}]
    assert [o["batch_index"] for o in out] == [[0, 1], [2], [3]]


def test_rebatch_latents_takes_audio_and_video():
    audio = {"samples": torch.rand(3, 64, 10), "type": "audio"}
    out = nodes_rebatch.LatentRebatch.execute([audio], [2]).args[0]
    assert torch.equal(torch.cat([o["samples"] for o in out]), audio["samples"])
    assert all(o["type"] == "audio" and "noise_mask" not in o for o in out)

    mask = torch.rand(1, 1, 3, 8, 8)
    video = {"samples": torch.rand(2, 4, 3, 8, 8), "noise_mask": mask}
    longer = {"samples": torch.rand(1, 4, 5, 8, 8)}
    out = nodes_rebatch.LatentRebatch.execute([video, longer], [1]).args[0]
    assert [o["samples"].shape[2] for o in out] == [3, 3, 5]
    assert torch.equal(out[0]["noise_mask"], mask) and torch.equal(out[1]["noise_mask"], mask) and "noise_mask" not in out[2]


def test_upscale_with_model_does_not_copy_the_result(monkeypatch):
    patcher = SimpleNamespace(load_device=torch.device("cpu"))
    model = type("Model", (), {"scale": 2.0, "patcher": patcher, "__call__": lambda self, x: torch.nn.functional.interpolate(x, scale_factor=2) * 3 - 1})()
    monkeypatch.setattr(comfy.model_management, "load_models_gpu", lambda *a, **k: None)
    buffers = []
    empty = torch.empty
    monkeypatch.setattr(torch, "empty", lambda *a, **k: buffers.append(empty(*a, **k)) or buffers[-1])
    image = torch.rand(2, 16, 24, 3)
    out = nodes_upscale_model.ImageUpscaleWithModel.execute(model, image).args[0]
    assert any(b.data_ptr() == out.data_ptr() for b in buffers)
    assert torch.allclose(out, (image * 3 - 1).clamp(0, 1).repeat_interleave(2, 1).repeat_interleave(2, 2), atol=1e-5)


def test_porter_duff_uses_a_single_input_for_every_frame():
    composite = nodes_compositing.PorterDuffImageComposite.execute
    video, still = torch.rand(4, 8, 8, 3), torch.rand(1, 8, 8, 3)
    mask, masks = torch.rand(1, 8, 8), torch.rand(4, 8, 8)
    for args in ((video, mask, still, mask), (still, mask, video, masks), (still, masks, still, mask)):
        image, alpha = composite(*args, "SRC_OVER").args
        expected = composite(*(a.expand(4, *a.shape[1:]) for a in args), "SRC_OVER").args
        assert torch.equal(image, expected[0]) and torch.equal(alpha, expected[1])
    assert len(composite(video[:2], mask, video, masks, "SRC_OVER").args[0]) == 2


@pytest.fixture
def dataset(tmp_path, monkeypatch):
    """Input folder 'set' with img0.png to img3.png and a kohya folder, listed in reverse order."""
    monkeypatch.setattr(folder_paths, "get_input_directory", lambda: str(tmp_path))
    monkeypatch.setattr(folder_paths, "get_output_directory", lambda: str(tmp_path / "out"))
    folder = tmp_path / "set"
    (folder / "2_cat").mkdir(parents=True)
    for i in range(4):
        Image.new("RGB", (8, 8), (i, 0, 0)).save(folder / f"img{i}.png")
        Image.new("RGB", (8, 8), (i + 10, 0, 0)).save(folder / "2_cat" / f"{i}.png")
        (folder / f"img{i}.txt").write_text(f"caption {i}")
    listdir = os.listdir
    monkeypatch.setattr(os, "listdir", lambda path: sorted(listdir(path), reverse=True))
    return folder


def reds(images):
    return [round(image[0, 0, 0, 0].item() * 255) for image in images]


def test_folder_loaders_sort_the_files(dataset):
    assert reds(nodes_dataset.LoadImageDataSetFromFolderNode.execute("set").args[0]) == [0, 1, 2, 3]
    images, texts = nodes_dataset.LoadImageTextDataSetFromFolderNode.execute("set").args
    assert reds(images) == [10, 11, 12, 13] * 2 + [0, 1, 2, 3]
    assert texts == [""] * 8 + [f"caption {i}" for i in range(4)]


def test_repeated_images_and_texts_are_encoded_once(dataset):
    images, texts = nodes_dataset.LoadImageTextDataSetFromFolderNode.execute("set").args
    assert len({id(image) for image in images}) == 8
    pixels, prompts = [], []
    vae = SimpleNamespace(encode=lambda x: pixels.append(x) or x.movedim(-1, 1) * 2)
    clip = SimpleNamespace(tokenize=lambda text: text, encode_from_tokens_scheduled=lambda t: prompts.append(t) or [[t, {}]])
    latents, conds = nodes_dataset.MakeTrainingDataset.execute(images, [vae], [clip], texts).args
    assert len(pixels) == 8 and prompts == ["", "caption 0", "caption 1", "caption 2", "caption 3"]
    assert all(torch.equal(latent["samples"], image.movedim(-1, 1) * 2) for latent, image in zip(latents, images, strict=True))
    assert [cond[0][0] for cond in conds] == texts


@pytest.mark.parametrize("node", [nodes_dataset.LoadImageDataSetFromFolderNode, nodes_dataset.LoadImageTextDataSetFromFolderNode,
                                  nodes_dataset.LoadVideoDataSetFromFolderNode, nodes_dataset.LoadVideoTextDataSetFromFolderNode, nodes_dataset.LoadTrainingDataset])
def test_folder_loaders_notice_changed_files(dataset, node, monkeypatch):
    monkeypatch.setattr(folder_paths, "get_folder_paths", lambda name: [str(dataset.parent)])
    seen = [node.fingerprint_inputs("set")]
    assert node.fingerprint_inputs("set") == seen[0]
    (dataset / "img0.txt").write_text("a longer caption")
    seen.append(node.fingerprint_inputs("set"))
    (dataset / "2_cat" / "new.png").write_bytes(b"x")
    seen.append(node.fingerprint_inputs("set"))
    (dataset / "img1.png").unlink()
    seen.append(node.fingerprint_inputs("set"))
    assert all(a != b for a, b in zip(seen, seen[1:]))
    # saved in the metadata of every image, so it must be short and name no files
    assert all(isinstance(s, str) and len(s) == 64 for s in seen)
    # None is what the executor passes for a linked folder, an error would run the node every time
    assert node.fingerprint_inputs(None) is None


@pytest.mark.parametrize("mode", ["overwrite", "increment"])
def test_save_image_text_takes_batches_and_subfolders(tmp_path, monkeypatch, mode):
    monkeypatch.setattr(folder_paths, "get_output_directory", lambda: str(tmp_path))
    images = [torch.full((2, 8, 8, 3), 0.2), torch.full((1, 8, 8, 3), 0.8)]

    def save(name, texts):
        nodes_dataset.SaveImageTextDataSetToFolderNode.execute(images, [name], ["sub/image"], [mode], texts)
        folder = tmp_path / name / "sub"
        assert [Image.open(f).getpixel((0, 0))[0] for f in sorted(folder.glob("*.png"))] == [51, 51, 204]
        return [f.read_text() for f in sorted(folder.glob("*.txt"))]

    assert save("each", ["a", "b", "c"]) == ["a", "b", "c"]
    assert save("single", ["a"]) == ["a"] * 3
    assert save("none", None) == []
    with pytest.raises(ValueError, match="Number of texts"):
        save("mismatch", ["a", "b"])
    assert not (tmp_path / "mismatch").exists()


@pytest.mark.parametrize("tapered", [True, False])
@pytest.mark.parametrize("expand", [0, 1, 2, 3, 7, 13, 60, -1, -6, -60])
def test_grow_mask_equals_one_pixel_steps(expand, tapered):
    mask = torch.rand(2, 19, 26, generator=torch.Generator().manual_seed(0)) ** 8
    footprint = np.array([[not tapered, 1, not tapered], [1, 1, 1], [not tapered, 1, not tapered]])
    step = scipy.ndimage.grey_erosion if expand < 0 else scipy.ndimage.grey_dilation
    expected = [m.numpy() for m in mask]
    for _ in range(abs(expand)):
        expected = [step(m, footprint=footprint) for m in expected]
    out = nodes_mask.GrowMask.execute(mask, expand, tapered).args[0]
    assert torch.equal(out, torch.from_numpy(np.stack(expected)))


def test_grow_mask_takes_half_precision():
    mask = torch.eye(9).half()
    out = nodes_mask.GrowMask.execute(mask, 2, True).args[0]
    assert out.dtype == torch.float16
    assert torch.equal(out.float(), nodes_mask.GrowMask.execute(mask.float(), 2, True).args[0])


def test_canny_filters_one_frame_at_a_time(monkeypatch):
    video = torch.nn.functional.interpolate(torch.rand(3, 3, 6, 8, generator=torch.Generator().manual_seed(0)), size=(48, 64), mode="bilinear").movedim(1, -1)
    # one frame at a time here too: some CPUs round a batch differently, which can flip an edge pixel
    edges = torch.cat([kornia.filters.canny(frame, 0.1, 0.3)[1] for frame in video.movedim(-1, 1).split(1)])
    batches = []
    canny = nodes_canny.canny
    monkeypatch.setattr(nodes_canny, "canny", lambda x, *args: batches.append(len(x)) or canny(x, *args))
    out = nodes_canny.Canny.execute(video, 0.1, 0.3).args[0]
    assert batches == [1, 1, 1] and edges.any()
    assert torch.equal(out, edges.repeat(1, 3, 1, 1).movedim(1, -1))


@pytest.mark.parametrize("size", [3, 4, 5, 8, 13, 50])
def test_morphology_equals_kornia(size):
    image = torch.rand(2, 21, 26, 3, generator=torch.Generator().manual_seed(0))
    reference = {"erode": "erosion", "dilate": "dilation", "open": "opening", "close": "closing", "gradient": "gradient", "top_hat": "top_hat", "bottom_hat": "bottom_hat"}
    for operation, name in reference.items():
        expected = getattr(kornia.morphology, name)(image.movedim(-1, 1), torch.ones(size, size)).movedim(1, -1)
        assert torch.equal(nodes_morphology.Morphology.execute(image, operation, size).args[0], expected), operation
        assert torch.equal(nodes_morphology.Morphology.execute(image[..., 0], operation, size).args[0], expected[..., 0]), operation


@pytest.mark.parametrize("radius,sigma", [(1, 1.0), (4, 0.3), (12, 10.0)])
def test_blur_and_sharpen_equal_the_full_kernel(radius, sigma):
    image = torch.rand(2, 25, 30, 3, generator=torch.Generator().manual_seed(0)) * 0.1 + 0.4
    kernel = nodes_post_processing.gaussian_kernel(2 * radius + 1, sigma).repeat(3, 1, 1, 1)
    padded = torch.nn.functional.pad(image.movedim(-1, 1), (radius,) * 4, "reflect")
    expected = torch.nn.functional.conv2d(padded, kernel, groups=3).movedim(1, -1)
    blurred = nodes_post_processing.Blur.execute(image, radius, sigma).args[0]
    assert torch.allclose(blurred, expected, rtol=0, atol=2e-6)
    sharpened = nodes_post_processing.Sharpen.execute(image, radius, sigma, 0.5).args[0]
    assert torch.allclose(sharpened, (image + (image - expected) * 5).clamp(0, 1), rtol=0, atol=1e-5)


def test_blur_and_sharpen_filter_rows_and_columns(monkeypatch):
    kernels = []
    conv2d = torch.nn.functional.conv2d
    monkeypatch.setattr(torch.nn.functional, "conv2d", lambda x, kernel, *a, **k: kernels.append(tuple(kernel.shape)) or conv2d(x, kernel, *a, **k))
    nodes_post_processing.Blur.execute(torch.rand(1, 40, 40, 3), 15, 5.0)
    nodes_post_processing.Sharpen.execute(torch.rand(1, 40, 40), 15, 5.0, 1.0)
    assert kernels == [(3, 1, 1, 31), (3, 1, 31, 1), (1, 1, 1, 31), (1, 1, 31, 1)]


class FakeGL:
    """Draws a flat 0.5 without an OpenGL driver."""

    def __getattr__(self, name):
        if name == "glReadPixels":
            return lambda *args: args[-1].fill(0.5)
        if name.startswith("glGen"):
            return lambda count: 1 if count == 1 else [1] * count
        if name == "glGetUniformLocation":
            return lambda *args: -1
        return 0 if name.startswith("GL_") else lambda *args: 0


def test_glsl_shader_stores_unused_outputs_as_one_frame(monkeypatch):
    monkeypatch.setattr(nodes_glsl, "gl", FakeGL())
    monkeypatch.setattr(nodes_glsl, "GLContext", lambda: SimpleNamespace(make_current=lambda: None))
    monkeypatch.setattr(nodes_glsl, "_create_program", lambda *args: 1)
    monkeypatch.setattr(nodes_glsl.GLSLShader, "_build_ui_output", classmethod(lambda cls, images, out: {}))
    images = {"image0": torch.rand(3, 8, 10, 3)}
    shader = "layout(location = 0) out vec4 fragColor0; layout(location = 1) out vec4 fragColor1;"
    outputs = nodes_glsl.GLSLShader.execute(shader, {"size_mode": "from_input"}, images).args
    assert [out.shape for out in outputs] == [(3, 8, 10, 4)] * 4
    assert [out.unique().tolist() for out in outputs] == [[0.5], [0.5], [0.0], [0.0]]
    frame = 8 * 10 * 4 * 4
    assert [out.untyped_storage().nbytes() for out in outputs] == [3 * frame, 3 * frame, frame, frame]
