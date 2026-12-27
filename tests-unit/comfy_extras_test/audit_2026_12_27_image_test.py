import types

import av
import numpy as np
import pytest
import torch
from PIL import Image

from comfy.cli_args import args as cli_args

if not torch.cuda.is_available():
    cli_args.cpu = True

import folder_paths  # noqa: E402
import nodes  # noqa: E402
from comfy_extras import nodes_images  # noqa: E402

@pytest.fixture
def load(tmp_path, monkeypatch):
    monkeypatch.setattr(folder_paths, "get_annotated_filepath", lambda name, *args: str(tmp_path / name))
    return lambda name: nodes.LoadImage().load_image(name)


def test_frames_without_timestamps_load(load, tmp_path):
    with av.open(str(tmp_path / "raw.h264"), "w", format="h264") as container:
        stream = container.add_stream("libx264", rate=5)
        stream.width, stream.height, stream.pix_fmt = 64, 48, "yuv420p"
        for _ in range(3):
            container.mux(stream.encode(av.VideoFrame.from_ndarray(np.full((48, 64, 3), 128, np.uint8), format="rgb24")))
        container.mux(stream.encode(None))
    assert load("raw.h264")[0].shape == (3, 48, 64, 3)


@pytest.mark.parametrize("width", (64, 45))
@pytest.mark.parametrize("mode,name,options", (
    ("L", "x.png", {}), ("LA", "x.png", {}), ("1", "x.png", {}), ("RGB", "x.bmp", {}), ("RGBA", "x.tga", {}),
    ("L", "x.gif", {}), ("RGB", "x.sgi", {}), ("RGB", "x.webp", {"lossless": True}),
))
def test_8_bit_images_load_exactly(load, tmp_path, mode, name, options, width):
    gray = Image.fromarray((np.arange(33 * width) % 256).reshape(33, width).astype(np.uint8))
    alpha = gray.transpose(Image.Transpose.ROTATE_180)
    if mode == "LA":
        image = Image.merge("LA", (gray, alpha))
    elif mode.startswith("RGB"):
        image = Image.merge(mode, (gray, alpha, gray, alpha)[:len(mode)])
    else:
        image = gray.convert(mode)
    image.save(tmp_path / name, **options)
    with Image.open(tmp_path / name) as saved:
        expected = torch.from_numpy(np.asarray(saved.convert("RGB")).astype(np.float32) / 255)[None]

    loaded, mask = load(name)
    assert torch.equal(loaded, expected)
    assert loaded.max() == 1.0
    if mode in ("LA", "RGBA"):
        assert torch.equal(mask, 1 - torch.from_numpy(np.asarray(alpha).astype(np.float32) / 255)[None])


def test_16_bit_gray_keeps_its_precision(load, tmp_path):
    values = np.linspace(0, 65535, 33 * 64).reshape(33, 64).astype(np.uint16)
    Image.fromarray(values).save(tmp_path / "x.png")
    np.testing.assert_allclose(load("x.png")[0][0, ..., 0].numpy(), values / 65535, atol=1e-6)


@pytest.mark.parametrize("extension", ("webp", "avif"))
def test_odd_width_keeps_its_last_column(load, tmp_path, extension):
    pytest.importorskip("PIL._avif" if extension == "avif" else "PIL._webp")
    Image.new("RGB", (301, 101), (200, 150, 100)).save(tmp_path / f"x.{extension}", quality=95)
    image = load(f"x.{extension}")[0]
    assert (image - torch.tensor([200, 150, 100]) / 255).abs().max() < 0.02


def test_animated_avif_loads_all_frames(load, tmp_path):
    frames = torch.linspace(0, 1, 4)[:, None, None, None].expand(-1, 48, 64, 3)
    nodes_images._save_avif(frames, str(tmp_path / "x.avif"), "auto", "sRGB", 18, fps=6.0)
    np.testing.assert_allclose(load("x.avif")[0].mean((1, 2, 3)).numpy(), [0, 1 / 3, 2 / 3, 1], atol=0.02)


def test_ico_loads_its_largest_size(load, tmp_path):
    Image.new("RGB", (64, 64), (255, 0, 0)).save(tmp_path / "x.ico", sizes=[(16, 16), (64, 64)])
    image = load("x.ico")[0]
    assert image.shape == (1, 64, 64, 3) and image[0, 0, 0].tolist() == [1, 0, 0]


def test_avif_transparency_becomes_the_mask(load, tmp_path):
    pytest.importorskip("PIL._avif")
    image = Image.new("RGBA", (64, 48), (200, 200, 200, 255))
    image.paste((200, 200, 200, 0), (0, 0, 32, 48))
    image.save(tmp_path / "x.avif", quality=100)
    mask = load("x.avif")[1]
    assert mask.shape == (1, 48, 64) and mask[..., :32].min() == 1 and mask[..., 32:].max() == 0


def test_tiff_with_jpeg_compression_is_not_black(load, tmp_path):
    Image.new("RGB", (64, 48), (200, 200, 200)).save(tmp_path / "x.tiff", compression="jpeg")
    assert load("x.tiff")[0].min() > 0.75


def test_heic_photo_made_of_tiles_is_refused(load, tmp_path, monkeypatch):
    (tmp_path / "IMG_0001.heic").write_bytes(b"no Pillow format")
    tile = types.SimpleNamespace(disposition=av.stream.Disposition.dependent)

    class Container:
        streams = types.SimpleNamespace(video=[tile, tile])

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

    monkeypatch.setattr(av, "open", lambda *args, **kwargs: Container())
    with pytest.raises(ValueError, match="grid of tiles"):
        load("IMG_0001.heic")


def test_tiny_avif_is_refused_before_the_encoder_runs(tmp_path):
    path = tmp_path / "x.avif"
    with pytest.raises(ValueError, match="8x8"):
        nodes_images._save_avif(torch.zeros(1, 8, 8, 3), str(path), "auto", "sRGB", 18)
    assert not path.exists()


def test_merged_fp16_tiles_keep_the_corners():
    image = torch.full((1, 256, 320, 3), 0.8, dtype=torch.float16)
    tiles = nodes_images.SplitImageToTileList.execute(image, 128, 128, 32).result[0]
    merged = nodes_images.ImageMergeTileList.execute(tiles, [320], [256], [32]).result[0]
    assert merged.dtype == torch.float16
    assert (merged - image).abs().max() < 1e-3


def test_crop_image_previews_only_the_first_frame(monkeypatch):
    previewed = []
    monkeypatch.setattr(nodes_images.UI, "PreviewImage", previewed.append)
    images = torch.rand(5, 32, 32, 3)
    result = nodes_images.ImageCropV2.execute(images, {"x": 4, "y": 8, "width": 16, "height": 12}).result[0]
    assert torch.equal(result, images[:, 8:20, 4:20])
    assert torch.equal(previewed[0], result[:1])


@pytest.mark.parametrize("radius", (1, 5, 40))
def test_grow_mask_matches_a_square_window(radius):
    mask = torch.rand(1, 1, 37, 50)
    expected = torch.nn.functional.max_pool2d(mask, kernel_size=2 * radius + 1, stride=1, padding=radius)
    assert torch.equal(nodes_images._max_pool(mask, radius), expected)
