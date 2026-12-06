from fractions import Fraction

import av
import pytest
import torch

from comfy_api.latest._input_impl.video_types import VideoFromComponents, VideoFromFile
from comfy_api.latest._util import VideoCodec, VideoComponents, VideoContainer


def _save(tmp_path, images, name="out.mp4", codec=VideoCodec.H264, **kwargs):
    path = str(tmp_path / name)
    VideoFromComponents(VideoComponents(images=images, frame_rate=Fraction(24))).save_to(path, format=VideoContainer.MP4, codec=codec, **kwargs)
    return path


def _decode(path):
    with av.open(path) as container:
        return [frame.to_ndarray(format="rgb24") for frame in container.decode(video=0)]


@pytest.mark.parametrize("height,width", [(33, 33), (32, 33), (33, 32)])
def test_e3_save_to_odd_size_crops_to_chroma_alignment(tmp_path, height, width):
    images = torch.rand(4, height, width, 3)
    path = _save(tmp_path, images)
    assert VideoFromFile(path).get_dimensions() == (32, 32)
    assert len(_decode(path)) == 4


def test_e3_save_to_odd_size_keeps_444(tmp_path):
    path = _save(tmp_path, torch.rand(3, 33, 35, 3), chroma_subsampling="444")
    assert VideoFromFile(path).get_dimensions() == (35, 33)


def test_e3_save_to_odd_size_keeps_av1(tmp_path):
    path = _save(tmp_path, torch.rand(3, 33, 35, 3), codec=VideoCodec.AV1)
    assert VideoFromFile(path).get_dimensions() == (35, 33)


def test_e3_save_to_odd_size_422_crops_width_only(tmp_path):
    path = _save(tmp_path, torch.rand(3, 33, 35, 3), chroma_subsampling="422")
    assert VideoFromFile(path).get_dimensions() == (34, 33)


def test_e3_save_to_odd_size_matches_even_crop(tmp_path):
    images = torch.rand(4, 33, 33, 3)
    odd = _decode(_save(tmp_path, images, "odd.mp4"))
    even = _decode(_save(tmp_path, images[:, :32, :32].contiguous(), "even.mp4"))
    assert all((a == b).all() for a, b in zip(odd, even))


def test_e3_save_to_even_size_unchanged(tmp_path):
    images = torch.rand(4, 32, 48, 3)
    path = _save(tmp_path, images)
    assert VideoFromFile(path).get_dimensions() == (48, 32)
