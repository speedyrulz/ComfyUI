from fractions import Fraction

import pytest
import torch

from comfy_api.latest._input_impl.video_types import VideoFromComponents
from comfy_api.latest._util import VideoComponents

FRAME_RATE = 10


@pytest.fixture
def video():
    images = torch.rand(30, 8, 8, 3)
    return VideoFromComponents(VideoComponents(images=images, frame_rate=Fraction(FRAME_RATE)))


def test_duration_alone_trims_from_the_start(video):
    trimmed = video.as_trimmed(duration=1)

    assert trimmed.get_duration() == pytest.approx(1, abs=0.15)
    assert trimmed.get_frame_count() == pytest.approx(FRAME_RATE, abs=1)


def test_start_time_alone_trims_to_the_end(video):
    trimmed = video.as_trimmed(start_time=2)

    assert trimmed.get_duration() == pytest.approx(1, abs=0.15)


def test_start_time_and_duration(video):
    trimmed = video.as_trimmed(start_time=1, duration=1)

    assert trimmed.get_duration() == pytest.approx(1, abs=0.15)


def test_no_arguments_keeps_the_whole_video(video):
    assert video.as_trimmed().get_duration() == pytest.approx(3, abs=0.15)


def test_too_long_trim_is_clamped_when_not_strict(video):
    trimmed = video.as_trimmed(start_time=2, duration=5, strict_duration=False)

    assert trimmed is not None
    assert trimmed.get_duration() == pytest.approx(1, abs=0.15)


def test_too_long_trim_is_refused_when_strict(video):
    assert video.as_trimmed(start_time=2, duration=5) is None
    assert video.as_trimmed(duration=5) is None
