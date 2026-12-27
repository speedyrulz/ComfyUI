import io
from fractions import Fraction

import av
import numpy as np
import pytest
import torch

import comfy.utils
import folder_paths
from comfy_api.latest._input_impl.video_types import VideoFromComponents, VideoFromFile, VideoFromList
from comfy_api.latest._io import FolderType
from comfy_api.latest._ui import AudioSaveHelper
from comfy_api.latest._util import VideoComponents, VideoContainer
from comfy_extras.nodes_audio import load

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


def test_saving_a_video_from_memory_does_not_move_its_read_position():
    noise = np.random.default_rng(0).integers(0, 60, (240, 320, 3), dtype=np.uint8)
    source = io.BytesIO()
    with av.open(source, "w", format="matroska") as container:
        stream = container.add_stream("mpeg4", rate=FPS)
        stream.width, stream.height, stream.pix_fmt = 320, 240, "yuv420p"
        stream.bit_rate = 4_000_000
        for i in range(60):
            image = np.roll(noise, i * 7, axis=1)
            image[:60] = i * 4
            container.mux(stream.encode(av.VideoFrame.from_ndarray(image, format="rgb24")))
        container.mux(stream.encode(None))

    images = reencode(VideoFromFile(source, start_time=0.8)).get_components().images
    shown = (images[:, 30, 160, 0] * 255 / 4).round().int().tolist()
    assert len(shown) == 40
    assert all(abs(number - expected) <= 1 for number, expected in zip(shown, range(20, 60)))


@pytest.mark.parametrize("format,video_codec", [("avi", "libx264"), ("mpeg", "mpeg2video")])
def test_reencoding_keeps_the_last_frames_of_avi_and_mpg(tmp_path, format, video_codec):
    path = str(tmp_path / "clip")
    with av.open(path, "w", format=format) as container:
        stream = container.add_stream(video_codec, rate=FPS)
        stream.width, stream.height, stream.pix_fmt = 64, 64, "yuv420p"
        stream.codec_context.max_b_frames = 2
        for i in range(30):
            container.mux(stream.encode(av.VideoFrame.from_ndarray(np.full((64, 64, 3), i * 8, np.uint8), format="rgb24")))
        container.mux(stream.encode(None))

    images = reencode(VideoFromFile(path)).get_components().images
    assert images.shape[0] == VideoFromFile(path).get_components().images.shape[0] == 30
    assert images[-1].mean() * 255 == pytest.approx(29 * 8, abs=4)


STARTS = [(0.0, 1.0), (1.0, 0.0), (0.0, 0.0)]


@pytest.mark.parametrize("video_start,audio_start", STARTS)
@pytest.mark.parametrize("format,video_codec,audio_codec", [
    ("mp4", "libx264", "aac"),
    ("matroska", "libx264", "aac"),
    ("webm", "libvpx-vp9", "libopus"),
    ("mpegts", "libx264", "aac"),
])
def test_sound_and_picture_that_start_apart_stay_in_sync(tmp_path, format, video_codec, audio_codec, video_start, audio_start):
    path = make_clip(str(tmp_path / "clip"), video_start, audio_start, format=format, video_codec=video_codec, audio_codec=audio_codec)
    for video in (VideoFromFile(path), VideoFromFile(path, start_time=0.52), VideoFromFile(path, start_time=0.52, duration=2.0)):
        picture, sound = cues(video.get_components())
        assert sound == pytest.approx(picture, abs=0.06)
        saved = reencode(video)
        picture, sound = cues(saved.get_components())
        assert sound == pytest.approx(picture, abs=0.06)
        assert saved.get_duration() <= video.get_duration() + 0.1


@pytest.mark.parametrize("crf", [None, 30])
@pytest.mark.parametrize("video_start,audio_start", STARTS)
def test_concatenated_clips_that_start_apart_stay_in_sync(tmp_path, video_start, audio_start, crf):
    path = make_clip(str(tmp_path / "clip.mp4"), video_start, audio_start)
    joined = VideoFromList([VideoFromFile(path), VideoFromFile(path)])
    buffer = io.BytesIO()
    joined.save_to(buffer, format=VideoContainer.MP4, crf=crf)
    clip_frames = round((3.0 - video_start) * FPS)
    for components in (joined.get_components(), VideoFromFile(buffer).get_components()):
        assert components.images.shape[0] == 2 * clip_frames
        for clip in range(2):
            rate = components.audio["sample_rate"]
            waveform = components.audio["waveform"][..., round(clip * clip_frames / FPS * rate):].clone()
            waveform[..., :rate // 100] = 0  # AAC smears the end of the first clip over the cut
            picture, sound = cues(VideoComponents(
                images=components.images[clip * clip_frames:],
                audio={"waveform": waveform, "sample_rate": rate},
                frame_rate=components.frame_rate,
            ))
            assert sound == pytest.approx(picture, abs=0.06)


def test_flv_clips_are_concatenated_with_their_sound(tmp_path):
    path = make_clip(str(tmp_path / "clip.flv"))
    buffer = io.BytesIO()
    VideoFromList([VideoFromFile(path), VideoFromFile(path)]).save_to(buffer, format=VideoContainer.MP4)
    components = VideoFromFile(buffer).get_components()
    picture, sound = cues(components)
    assert components.images.shape[0] == 6 * FPS
    assert sound == pytest.approx(picture, abs=0.06)


def test_sound_after_the_last_picture_is_not_moved_into_the_video(tmp_path):
    path = make_clip(str(tmp_path / "clip.mkv"), audio_start=2.0)
    assert reencode(VideoFromFile(path, duration=1.0)).get_components().audio is None


def test_a_damaged_audio_packet_is_skipped(tmp_path):
    path = make_clip(str(tmp_path / "clip.mp4"))
    with av.open(path) as container:
        packets = [(packet.pos, packet.size) for packet in container.demux(audio=0) if packet.size]
    position, size = packets[len(packets) // 2]
    with open(path, "r+b") as file:
        file.seek(position)
        file.write(np.random.default_rng(1).bytes(size))
    with av.open(path) as container, pytest.raises(av.error.InvalidDataError):
        list(container.decode(audio=0))

    frames = round(3.0 * FPS)
    buffer = io.BytesIO()
    VideoFromList([VideoFromFile(path)]).save_to(buffer, format=VideoContainer.MP4)
    for video in (VideoFromFile(path), reencode(VideoFromFile(path)), VideoFromFile(buffer)):
        components = video.get_components()
        assert components.images.shape[0] == frames
        assert components.audio["waveform"].shape[-1] / 48000 == pytest.approx(3.0, abs=0.1)
    assert load(path)[0].shape[-1] / 48000 == pytest.approx(3.0, abs=0.1)


@pytest.mark.parametrize("rotations", [(90, 270), (90, 0), (0, 180)])
def test_concatenated_clips_keep_their_own_rotation(tmp_path, rotations):
    clips = []
    for rotation in rotations:
        path = str(tmp_path / f"{rotation}.mp4")
        with av.open(path, "w") as container:
            stream = container.add_stream("libx264", rate=FPS)
            stream.width, stream.height, stream.pix_fmt = 64, 64, "yuv420p"
            stream.set_display_rotation(rotation)
            image = np.zeros((64, 64, 3), np.uint8)
            image[:, :16] = 255
            for _ in range(5):
                container.mux(stream.encode(av.VideoFrame.from_ndarray(image, format="rgb24")))
            container.mux(stream.encode(None))
        clips.append(VideoFromFile(path))

    joined = VideoFromList(clips)
    buffer = io.BytesIO()
    joined.save_to(buffer, format=VideoContainer.MP4)
    expected = joined.get_components().images
    assert (expected[0] - expected[-1]).abs().mean() > 0.2
    assert (VideoFromFile(buffer).get_components().images - expected).abs().mean() < 0.05


def tone(sample_rate):
    t = torch.arange(sample_rate) / sample_rate
    return {"waveform": (0.5 * torch.sin(2 * torch.pi * 440 * t))[None, None], "sample_rate": sample_rate}


def assert_tone(path, sample_rate):
    waveform, rate = load(path)
    assert rate == sample_rate
    middle = waveform[0, rate // 4:rate // 4 + rate // 2]
    assert middle.abs().max() == pytest.approx(0.5, abs=0.05)
    assert int(torch.fft.rfft(middle).abs().argmax()) == pytest.approx(220, abs=2)  # 440 Hz over half a second


@pytest.mark.parametrize("sample_rate,saved_rate", [(192000, 96000), (50000, 64000), (44100, 44100)])
def test_video_audio_is_resampled_to_a_rate_aac_supports(tmp_path, sample_rate, saved_rate):
    images = torch.zeros(FPS, 64, 64, 3)
    created = VideoFromComponents(VideoComponents(images=images, audio=tone(sample_rate), frame_rate=Fraction(FPS)))
    source = make_clip(str(tmp_path / "source.mkv"), seconds=0.2, audio_codec="flac", sample_rate=sample_rate)
    path = str(tmp_path / "saved.mp4")
    created.save_to(path, format=VideoContainer.MP4)
    assert_tone(path, saved_rate)
    VideoFromList([created], complete_audio=tone(sample_rate)).save_to(path, format=VideoContainer.MP4)
    assert_tone(path, saved_rate)
    for video in (VideoFromFile(source), VideoFromList([VideoFromFile(source)])):
        assert reencode(video).get_components().audio["sample_rate"] == saved_rate


@pytest.mark.parametrize("sample_rate,saved_rate", [(96000, 48000), (37800, 44100), (44100, 44100)])
def test_mp3_audio_is_resampled_to_a_rate_mp3_supports(tmp_path, monkeypatch, sample_rate, saved_rate):
    monkeypatch.setattr(folder_paths, "get_output_directory", lambda: str(tmp_path))
    result, = AudioSaveHelper.save_audio(tone(sample_rate), "tone", FolderType.output, None, format="mp3")
    assert_tone(str(tmp_path / result.filename), saved_rate)


def test_trim_that_starts_after_the_end_is_refused(tmp_path):
    video = VideoFromFile(make_clip(str(tmp_path / "clip.mp4"), seconds=1.0))
    assert video.as_trimmed(10.0, 0, strict_duration=False) is None
    assert video.as_trimmed(0.5, 0, strict_duration=False).get_frame_count() == pytest.approx(FPS / 2, abs=1)
    assert video.as_trimmed(-10.0, 0, strict_duration=False).get_frame_count() == FPS


def test_recording_without_a_duration_is_trimmed_past_the_guessed_end(tmp_path):
    path = str(tmp_path / "recording.webm")
    with av.open(path, "w", format="webm", options={"live": "1"}) as container:
        stream = container.add_stream("libvpx", rate=30)
        stream.width, stream.height, stream.pix_fmt = 64, 64, "yuv420p"
        # a browser recording that slows down from 30 to 5 frames per second
        for pts in [*range(0, 1000, 33), *range(1000, 9000, 200)]:
            frame = av.VideoFrame.from_ndarray(np.zeros((64, 64, 3), np.uint8), format="rgb24")
            frame.pts = pts
            frame.time_base = Fraction(1, 1000)
            container.mux(stream.encode(frame))
        container.mux(stream.encode(None))

    video = VideoFromFile(path)
    assert video.get_duration() < 5
    assert video.as_trimmed(7.0, 0, strict_duration=False).get_components().images.shape[0] == 10


@pytest.mark.parametrize("start_time,duration,first,last", [(0.4, 0.2, 10, 15), (0.4, 0, 10, 30), (-0.4, 0, 20, 30), (0, 0.4, 0, 10), (0.4, 9.0, 10, 30)])
def test_trimming_a_created_video_cuts_its_tensors(start_time, duration, first, last):
    images = torch.rand(30, 8, 8, 3)
    alpha = torch.rand(30, 8, 8, 1)
    waveform = torch.rand(1, 2, 5000 * 30 // FPS)
    video = VideoFromComponents(
        VideoComponents(images=images, alpha=alpha, audio={"waveform": waveform, "sample_rate": 5000}, frame_rate=Fraction(FPS), metadata={"a": 1}),
        bit_depth=10, color_space="HDR", chroma_subsampling="444",
    )
    trimmed = video.as_trimmed(start_time, duration, strict_duration=False)
    components = trimmed.get_components()
    assert torch.equal(components.images, images[first:last])
    assert torch.equal(components.alpha, alpha[first:last])
    assert torch.equal(components.audio["waveform"], waveform[..., first * 200:last * 200])
    assert (components.frame_rate, components.metadata) == (FPS, {"a": 1})
    assert (trimmed.get_bit_depth(), trimmed.get_color_space(), trimmed.get_chroma_subsampling()) == (10, "HDR", "444")
    assert video.get_components().images.shape[0] == 30
    assert video.as_trimmed(1.2, 0, strict_duration=False) is None


class Cancelled(BaseException):
    pass


def test_saving_and_decoding_a_video_can_be_cancelled(tmp_path, monkeypatch):
    path = str(tmp_path / "video.mp4")
    video = VideoFromComponents(VideoComponents(images=torch.zeros(30, 64, 64, 3), frame_rate=Fraction(FPS)))
    steps = []
    monkeypatch.setattr(comfy.utils, "PROGRESS_BAR_HOOK", lambda value, total, preview, node_id=None: steps.append((value, total)))
    video.save_to(path)
    assert steps[-1] == (30, 30)
    steps.clear()
    assert VideoFromFile(path).get_components().images.shape[0] == 30
    assert steps[-1] == (30, 30)
    steps.clear()
    assert VideoFromFile(path, start_time=0.4).get_components().images.shape[0] == 20
    assert steps[-1] == (20, 20)

    def cancel(*args, **kwargs):
        raise Cancelled

    monkeypatch.setattr(comfy.utils, "PROGRESS_BAR_HOOK", cancel)
    with pytest.raises(Cancelled):
        VideoFromFile(path).get_components()
    with pytest.raises(Cancelled):
        video.save_to(str(tmp_path / "cancelled.mp4"))
    assert not (tmp_path / "cancelled.mp4").exists()


@pytest.mark.parametrize("with_sound", [False, True])
def test_mkv_with_b_frames_is_saved_with_its_first_frames(tmp_path, with_sound):
    path = str(tmp_path / "b_frames.mkv")
    with av.open(path, "w") as container:
        video = container.add_stream("libx264", rate=25)
        video.width = video.height = 64
        video.pix_fmt = "yuv420p"
        video.codec_context.gop_size = 25
        audio = container.add_stream("aac", rate=48000, layout="mono") if with_sound else None
        for i in range(75):
            container.mux(video.encode(av.VideoFrame.from_ndarray(np.full((64, 64, 3), i * 3, np.uint8), format="rgb24")))
            if audio:
                frame = av.AudioFrame.from_ndarray(np.zeros((1, 1920), np.float32), format="fltp", layout="mono")
                frame.sample_rate, frame.pts = 48000, i * 1920
                container.mux(audio.encode(frame))
        for stream in container.streams:
            container.mux(stream.encode(None))
    source = VideoFromFile(path).get_components()
    for name in ("saved.mkv", "saved.mp4"):
        saved = str(tmp_path / name)
        VideoFromFile(path).save_to(saved)
        images = VideoFromFile(saved).get_components().images
        assert torch.equal(images, source.images) and len(images) == 75
