import io
from fractions import Fraction

import av
import numpy as np
import pytest

from comfy_api.latest._input_impl.video_types import VideoFromFile
from comfy_api.latest._util import VideoContainer

FPS = 25
CUE = 2.0  # seconds: the picture turns white and the tone starts


def make_clip(path, video_start=0.0, audio_start=0.0, seconds=3.0, format=None, video_codec="libx264", audio_codec="aac", sample_rate=48000):
    with av.open(path, "w", format=format) as container:
        video = container.add_stream(video_codec, rate=FPS)
        video.width = video.height = 64
        video.pix_fmt = "yuv420p"
        audio = container.add_stream(audio_codec, rate=sample_rate, layout="mono")
        for i in range(round(video_start * FPS), round(seconds * FPS)):
            image = np.full((64, 64, 3), 255 if i / FPS >= CUE else 0, np.uint8)
            frame = av.VideoFrame.from_ndarray(image, format="rgb24")
            frame.pts = i
            frame.time_base = Fraction(1, FPS)
            container.mux(video.encode(frame))
        container.mux(video.encode(None))
        for start in range(round(audio_start * sample_rate), round(seconds * sample_rate), 1024):
            t = np.arange(start, start + 1024) / sample_rate
            tone = np.where(t >= CUE, 0.5 * np.sin(2 * np.pi * 440 * t), 0).astype(np.float32)
            frame = av.AudioFrame.from_ndarray(tone[None], format="fltp", layout="mono")
            frame.sample_rate = sample_rate
            frame.pts = start
            frame.time_base = Fraction(1, sample_rate)
            container.mux(audio.encode(frame))
        container.mux(audio.encode(None))
    return path


def cues(components):
    picture = int((components.images[:, 32, 32, 0] > 0.5).nonzero()[0, 0]) / float(components.frame_rate)
    sound = int((components.audio["waveform"][0, 0].abs() > 0.05).nonzero()[0, 0]) / components.audio["sample_rate"]
    return picture, sound


def reencode(video, **kwargs):
    buffer = io.BytesIO()
    video.save_to(buffer, format=VideoContainer.MP4, crf=30, **kwargs)
    return VideoFromFile(buffer)


@pytest.mark.parametrize("format,video_codec,audio_codec", [
    ("matroska", "libx264", "flac"),
    ("matroska", "libx264", "pcm_s16le"),
    ("mpegts", "libx264", "mp2"),
    ("mpeg", "mpeg2video", "mp2"),
])
def test_trimmed_audio_uses_the_time_base_of_its_frames(tmp_path, format, video_codec, audio_codec):
    path = make_clip(str(tmp_path / "clip"), format=format, video_codec=video_codec, audio_codec=audio_codec)
    picture, sound = cues(VideoFromFile(path, start_time=1.0).get_components())
    assert picture == pytest.approx(1.0, abs=0.05)
    assert sound == pytest.approx(picture, abs=0.05)
