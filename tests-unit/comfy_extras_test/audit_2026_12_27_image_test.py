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
