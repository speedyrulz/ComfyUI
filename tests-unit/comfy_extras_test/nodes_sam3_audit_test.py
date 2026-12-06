import os

import av
import pytest
import torch

from comfy.cli_args import args as cli_args

if not torch.cuda.is_available():
    cli_args.cpu = True

import folder_paths  # noqa: E402
from comfy_extras.nodes_sam3 import SAM3_TrackPreview  # noqa: E402


def _decode(path):
    with av.open(path) as container:
        return [frame.to_ndarray(format="rgb24") for frame in container.decode(video=0)]


def _preview(tmp_path, monkeypatch, height, width, images=None):
    monkeypatch.setattr(folder_paths, "get_temp_directory", lambda: str(tmp_path))
    track_data = {"packed_masks": None, "orig_size": (height, width), "n_frames": 2}
    out = SAM3_TrackPreview.execute(track_data, images, 0.5, 24.0)
    filename = out.ui.as_dict()["images"][0]["filename"]
    return _decode(os.path.join(str(tmp_path), filename))


def test_y3_sam3_track_preview_odd_size(tmp_path, monkeypatch):
    frames = _preview(tmp_path, monkeypatch, 33, 47)
    assert len(frames) == 2
    assert frames[0].shape == (32, 46, 3)


@pytest.mark.parametrize("height,width", [(32, 48), (48, 32)])
def test_y3_sam3_track_preview_even_size_unchanged(tmp_path, monkeypatch, height, width):
    images = torch.full((2, height, width, 3), 0.5)
    frames = _preview(tmp_path, monkeypatch, height, width, images)
    assert frames[0].shape == (height, width, 3)
    assert abs(int(frames[0].mean()) - 127) <= 2
