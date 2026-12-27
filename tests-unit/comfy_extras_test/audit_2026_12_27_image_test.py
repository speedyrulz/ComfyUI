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
