import asyncio
import base64
import io
import json
import os
import shutil
import struct
import sys
from fractions import Fraction
from types import SimpleNamespace

import av
import numpy as np
import pytest
import torch
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer
from PIL import Image

from comfy.cli_args import args

if not torch.cuda.is_available():
    args.cpu = True

import folder_paths
import nodes
from app import subgraph_manager
from app.assets.scanner import build_asset_specs
from app.assets.services.image_dimensions import extract_image_dimensions
from app.custom_node_manager import CustomNodeManager
from app.model_manager import ModelFileManager
from app.node_replace_manager import NodeReplaceManager
from app.subgraph_manager import SubgraphManager
from comfy_api import latest
from comfy_api.latest import IO, UI
from comfy_api.latest._input_impl.video_types import VideoFromComponents, VideoFromFile, VideoFromList
from comfy_api.latest._util import VideoComponents, VideoContainer


def test_replacing_two_linked_nodes_remaps_the_link(monkeypatch):
    monkeypatch.setitem(nodes.NODE_CLASS_MAPPINGS, "AuditNewSource", object)
    monkeypatch.setitem(nodes.NODE_CLASS_MAPPINGS, "AuditNewTarget", object)
    manager = NodeReplaceManager()
    manager.register(IO.NodeReplace("AuditNewSource", "AuditOldSource", input_mapping=[], output_mapping=[
        {"new_idx": 1, "old_idx": 0}, {"new_idx": 2, "old_idx": 1},
    ]))
    manager.register(IO.NodeReplace("AuditNewTarget", "AuditOldTarget", input_mapping=[
        {"new_id": "new_in", "old_id": "old_in"},
    ], output_mapping=[]))

    # the processing order comes from a set, so one pair of ids can pass by luck
    prompt = {}
    for i in range(30):
        prompt[f"source{i}"] = {"class_type": "AuditOldSource", "inputs": {}}
        prompt[f"target{i}"] = {"class_type": "AuditOldTarget", "inputs": {"old_in": [f"source{i}", 0]}}
    manager.apply_replacements(prompt)

    for i in range(30):
        assert prompt[f"target{i}"] == {"class_type": "AuditNewTarget", "inputs": {"new_in": [f"source{i}", 1]}, "_meta": {}}


def use_custom_nodes_folder(monkeypatch, folder):
    monkeypatch.setitem(folder_paths.folder_names_and_paths, "custom_nodes", ([str(folder)], set()))


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")


def test_badly_encoded_locale_file_only_skips_itself(tmp_path, monkeypatch):
    use_custom_nodes_folder(monkeypatch, tmp_path)
    write_json(tmp_path / "good_pack" / "locales" / "en" / "main.json", {"good": 1})
    write_json(tmp_path / "bad_pack" / "locales" / "en" / "settings.json", {"kept": 2})
    (tmp_path / "bad_pack" / "locales" / "en" / "main.json").write_bytes('{"bad": "é"}'.encode("cp1252"))

    assert CustomNodeManager().build_translations() == {"en": {"good": 1, "settings": {"kept": 2}}}


async def get_workflow_templates(loaded_modules):
    app = web.Application()
    routes = web.RouteTableDef()
    CustomNodeManager().add_routes(routes, app, loaded_modules)
    app.add_routes(routes)
    async with TestClient(TestServer(app)) as client:
        return await (await client.get("/workflow_templates")).json()


def test_custom_node_files_are_found_below_a_folder_with_brackets(tmp_path, monkeypatch):
    root = tmp_path / "ComfyUI [test]"
    use_custom_nodes_folder(monkeypatch, root / "custom_nodes")
    monkeypatch.setattr(subgraph_manager, "__file__", str(root / "app" / "subgraph_manager.py"))
    pack = root / "custom_nodes" / "pack"
    write_json(pack / "locales" / "en" / "main.json", {"key": 1})
    write_json(pack / "example_workflows" / "flow.json", {})
    write_json(pack / "subgraphs" / "graph.json", {})
    write_json(root / "blueprints" / "blueprint.json", {})

    assert CustomNodeManager().build_translations() == {"en": {"key": 1}}
    assert asyncio.run(get_workflow_templates([("pack", str(pack))])) == {"pack": ["flow"]}
    assert [entry["name"] for entry in asyncio.run(SubgraphManager().get_custom_node_subgraphs([])).values()] == ["graph"]
    assert [entry["name"] for entry in asyncio.run(SubgraphManager().get_blueprint_subgraphs()).values()] == ["blueprint"]


def test_model_folder_shared_by_two_types_keeps_each_path_index(tmp_path, monkeypatch):
    own, shared = tmp_path / "own", tmp_path / "shared"
    own.mkdir()
    shared.mkdir()
    (shared / "model.safetensors").write_bytes(b"x")
    monkeypatch.setitem(folder_paths.folder_names_and_paths, "audit_first", ([str(shared)], set()))
    monkeypatch.setitem(folder_paths.folder_names_and_paths, "audit_second", ([str(own), str(shared)], set()))
    manager = ModelFileManager()

    indices = [
        [(model["name"], model["pathIndex"]) for model in manager.get_model_file_list(folder_name)]
        for folder_name in ("audit_first", "audit_second", "audit_first")
    ]

    assert indices == [[("model.safetensors", 0)], [("model.safetensors", 1)], [("model.safetensors", 0)]]


def write_safetensors_with_cover(path, cover):
    header = json.dumps({"__metadata__": {"ssmd_cover_images": json.dumps([base64.b64encode(cover).decode()])}}).encode()
    path.write_bytes(struct.pack("<Q", len(header)) + header)


def test_embedded_preview_comes_from_the_model_itself(tmp_path):
    write_safetensors_with_cover(tmp_path / "lora.v2.safetensors", b"v2 cover")
    (tmp_path / "lora.ckpt").write_bytes(b"x")
    manager = ModelFileManager()

    assert manager.get_model_previews(str(tmp_path / "lora.ckpt")) == []

    write_safetensors_with_cover(tmp_path / "lora.safetensors", b"own cover")
    assert [preview.read() for preview in manager.get_model_previews(str(tmp_path / "lora.safetensors"))] == [b"own cover"]


@pytest.mark.filterwarnings("ignore::PIL.Image.DecompressionBombWarning")
def test_image_above_the_pillow_size_limit_has_no_dimensions(tmp_path, monkeypatch):
    path = str(tmp_path / "large.png")
    Image.new("RGB", (32, 16)).save(path)
    assert extract_image_dimensions(path, "image/png") == {"kind": "image", "width": 32, "height": 16}

    monkeypatch.setattr(Image, "MAX_IMAGE_PIXELS", 100)
    assert extract_image_dimensions(path, "image/png") is None


@pytest.mark.skipif(sys.platform == "darwin", reason="macOS refuses names that are not valid UTF-8")
def test_asset_scan_skips_a_name_that_is_not_utf8(tmp_path, monkeypatch):
    monkeypatch.setattr(folder_paths, "input_directory", str(tmp_path))
    good, bad = str(tmp_path / "good.txt"), str(tmp_path / "caf\udce9.txt")
    for path in (good, bad):
        with open(path, "w") as f:
            f.write("x")
        os.utime(path, (1_000_000_000, 1_000_000_000))

    specs, _, skipped = build_asset_specs([bad, good], set(), enable_metadata_extraction=False)

    assert [spec["abs_path"] for spec in specs] == [good]
    assert skipped == 1


def test_model_list_survives_a_folder_that_disappears(tmp_path, monkeypatch):
    kept, external = tmp_path / "kept", tmp_path / "external"
    for folder, name in ((kept, "a.safetensors"), (external, "b.safetensors")):
        folder.mkdir()
        (folder / name).write_bytes(b"x")
    monkeypatch.setitem(folder_paths.folder_names_and_paths, "audit_models", ([str(kept), str(external)], {".safetensors"}))
    monkeypatch.setattr(folder_paths, "filename_list_cache", {})
    assert folder_paths.get_filename_list("audit_models") == ["a.safetensors", "b.safetensors"]

    shutil.rmtree(external)
    assert folder_paths.get_filename_list("audit_models") == ["a.safetensors"]


def test_preview_images_clip_values_outside_the_range(tmp_path, monkeypatch):
    image = torch.tensor([1.02, -0.02, 0.5]).expand(1, 8, 8, 3)
    monkeypatch.setattr(folder_paths, "temp_directory", str(tmp_path))
    UI.PreviewUI3D("model.glb", None, bg_image=image)
    with Image.open(next(tmp_path.glob("bg_*.png"))) as background:
        assert background.getpixel((0, 0)) == (255, 0, 127)

    updates = []
    monkeypatch.setattr(latest, "get_progress_state", lambda: SimpleNamespace(update_progress=lambda **kwargs: updates.append(kwargs)))
    asyncio.run(latest.ComfyAPI_latest().execution.set_progress(1, 2, node_id="1", preview_image=image))
    assert updates[0]["image"][1].getpixel((0, 0)) == (255, 0, 127)


def test_node_subclass_does_not_inherit_the_schema_of_its_parent():
    class Parent(IO.ComfyNode):
        @classmethod
        def define_schema(cls):
            return IO.Schema(node_id="AuditParent", category="parent", inputs=[], outputs=[IO.Image.Output()])

        @classmethod
        def execute(cls):
            return IO.NodeOutput()

    class Child(Parent):
        @classmethod
        def define_schema(cls):
            return IO.Schema(
                node_id="AuditChild", category="child", inputs=[], is_input_list=True, is_output_node=True,
                outputs=[IO.Int.Output(), IO.Mask.Output(display_name="masks", is_output_list=True)],
            )

    Parent.GET_SCHEMA()
    Child.GET_SCHEMA()

    assert (Child.RETURN_TYPES, Child.RETURN_NAMES, Child.OUTPUT_IS_LIST) == (["INT", "MASK"], ["INT", "masks"], [False, True])
    assert (Child.CATEGORY, Child.INPUT_IS_LIST, Child.OUTPUT_NODE) == ("child", True, True)
    assert (Parent.RETURN_TYPES, Parent.CATEGORY, Parent.INPUT_IS_LIST, Parent.OUTPUT_NODE) == (["IMAGE"], "parent", False, False)


def test_cropping_a_component_video_keeps_its_color_space():
    components = VideoComponents(images=torch.zeros(2, 32, 32, 3), frame_rate=Fraction(10))
    cropped = VideoFromComponents(components, bit_depth=10, color_space="HDR").as_cropped(0, 0, 16, 16)

    assert cropped.get_dimensions() == (16, 16)
    assert (cropped.get_color_space(), cropped.get_bit_depth()) == ("HDR", 10)


@pytest.mark.parametrize("format", ["flac", "opus", "mp3"])
@pytest.mark.parametrize("channels", [1, 2, 3, 4, 5, 6, 7, 8])
def test_saved_audio_keeps_its_length_and_channels(tmp_path, monkeypatch, channels, format):
    monkeypatch.setattr(folder_paths, "output_directory", str(tmp_path))
    levels = (torch.arange(channels) + 1) / 16
    waveform = levels.reshape(1, channels, 1).repeat(1, 1, 24000)
    saved = UI.AudioSaveHelper.save_audio({"waveform": waveform, "sample_rate": 48000}, "audio", IO.FolderType.output, None, format)

    with av.open(str(tmp_path / saved[0].filename)) as container:
        frames = list(container.decode(audio=0))
    assert len(frames[0].layout.channels) == (min(channels, 2) if format == "mp3" else channels)
    assert sum(frame.samples for frame in frames) == pytest.approx(24000, abs=2400)
    if format == "flac":
        first_sample = frames[0].to_ndarray().reshape(-1)[:channels] / 32768
        assert first_sample.tolist() == pytest.approx(levels.tolist(), abs=1e-3)


@pytest.mark.parametrize("container", [VideoContainer.MP4, VideoContainer.WEBM])
@pytest.mark.parametrize("channels", [3, 4, 5, 7, 8])
def test_video_with_surround_audio_can_be_saved(channels, container):
    audio = {"waveform": torch.full((1, channels, 24000), 0.1), "sample_rate": 48000}
    images = torch.zeros(5, 32, 32, 3)
    videos = [
        VideoFromComponents(VideoComponents(images=images, audio=audio, frame_rate=Fraction(10))),
        VideoFromList([VideoFromComponents(VideoComponents(images=images, frame_rate=Fraction(10)))], audio),
    ]
    for video in videos:
        buffer = io.BytesIO()
        video.save_to(buffer, format=container)
        buffer.seek(0)
        with av.open(buffer) as saved:
            frames = list(saved.decode(audio=0))
        assert len(frames[0].layout.channels) == channels
        assert sum(frame.samples for frame in frames) == pytest.approx(24000, abs=2400)


def write_clip(path, frame_count, first_pts=0, format=None, b_frames=0):
    """Write a 10 fps clip whose frame i has the grey level 4 * i."""
    with av.open(str(path), "w", format=format) as container:
        stream = container.add_stream("libx264", rate=10, options={"g": "10", "bf": str(b_frames), "sc_threshold": "0"})
        stream.width = stream.height = 32
        stream.pix_fmt = "yuv420p"
        for i in range(frame_count):
            frame = av.VideoFrame.from_ndarray(np.full((32, 32, 3), i * 4, np.uint8), format="rgb24")
            frame.pts = first_pts + i
            frame.time_base = Fraction(1, 10)
            container.mux(stream.encode(frame))
        container.mux(stream.encode(None))
    return VideoFromFile(str(path))


def frame_numbers(video):
    return [round(float(image.mean()) * 255 / 4) for image in video.get_components().images]


@pytest.mark.parametrize("outer, inner, expected", [
    ((2, 3), (1, 0), range(30, 50)),
    ((2, 3), (1, 1), range(30, 40)),
    ((2, 3), (1, 9), range(30, 50)),
    ((2, 3), (-1, 0), range(40, 50)),
    ((2, 0), (1, 0), range(30, 60)),
    ((-5, 2), (-1, 0), range(20, 30)),
    ((-5, 2), (1, 0), range(20, 30)),
])
def test_trimming_a_trimmed_file_stays_inside_the_first_trim(tmp_path, outer, inner, expected):
    trimmed = write_clip(tmp_path / "clip.mp4", 60).as_trimmed(*outer).as_trimmed(*inner, strict_duration=False)

    assert frame_numbers(trimmed) == list(expected)
    assert trimmed.get_duration() == pytest.approx(len(expected) / 10)


def test_strict_trim_of_a_trimmed_file_checks_the_remaining_length(tmp_path):
    video = write_clip(tmp_path / "clip.mp4", 60)

    assert video.as_trimmed(2, 3).as_trimmed(1, 3) is None
    assert video.as_trimmed(2, 3).as_trimmed(3, 0) is None
    assert video.as_trimmed(0, 0.3).as_trimmed(0.1, 0.2).get_duration() == 0.2


@pytest.mark.parametrize("b_frames", [0, 2])
def test_frame_count_of_mkv_files(tmp_path, b_frames):
    video = write_clip(tmp_path / "clip.mkv", 20, b_frames=b_frames)

    assert video.get_frame_count() == 20
    for trim in ((0, 0.5), (0.5, 0.7), (1, 5)):
        trimmed = video.as_trimmed(*trim, strict_duration=False)
        assert trimmed.get_frame_count() == len(frame_numbers(trimmed)) == min(round(trim[1] * 10), 10)


@pytest.mark.parametrize("name, format, trim, expected", [
    ("clip.mpg", "mpegts", (0, 1), range(0, 10)),
    ("clip.mpg", "mpegts", (1.5, 1), range(15, 25)),
    ("clip.mpg", "mpegts", (-0.5, 0), range(55, 60)),
    ("clip.mkv", None, (0, 1), range(0, 10)),
    ("clip.mkv", None, (1.5, 1), range(15, 25)),
    ("clip.mkv", None, (-0.5, 0), range(55, 60)),
])
def test_trim_counts_from_the_first_timestamp_of_the_file(tmp_path, name, format, trim, expected):
    video = write_clip(tmp_path / name, 60, first_pts=14, format=format).as_trimmed(*trim)

    assert frame_numbers(video) == list(expected)
    assert video.get_frame_count() == len(expected)
    video.save_to(str(tmp_path / "saved.mp4"), format=VideoContainer.MP4)
    assert frame_numbers(VideoFromFile(str(tmp_path / "saved.mp4"))) == list(expected)


def test_trim_of_an_mpeg_program_stream_keeps_every_frame(tmp_path):
    path = str(tmp_path / "clip.mpg")
    with av.open(path, "w", format="vob") as container:
        stream = container.add_stream("mpeg2video", rate=25, options={"g": "12", "bf": "2"})
        stream.width = stream.height = 32
        stream.pix_fmt = "yuv420p"
        for i in range(200):
            container.mux(stream.encode(av.VideoFrame.from_ndarray(np.full((32, 32, 3), i, np.uint8), format="rgb24")))
        container.mux(stream.encode(None))
    video = VideoFromFile(path)

    assert len(video.as_trimmed(0, 1).get_components().images) == 25
    images = video.as_trimmed(6.2, 1, strict_duration=False).get_components().images
    assert [round(float(image.mean()) * 255) for image in images] == pytest.approx(list(range(155, 180)), abs=2)


def test_trim_of_an_mpeg_file_with_late_audio_keeps_every_frame(tmp_path):
    path = str(tmp_path / "clip.ts")
    noise = np.random.default_rng(0).integers(0, 255, (128, 256, 3))
    with av.open(path, "w", format="mpegts") as container:
        video_stream = container.add_stream("libx264", rate=10, options={"g": "10", "bf": "0", "sc_threshold": "0"})
        video_stream.width = video_stream.height = 256
        video_stream.pix_fmt = "yuv420p"
        video_stream.bit_rate = 20_000_000
        audio_stream = container.add_stream("aac", rate=48000, layout="mono")
        for i in range(140):
            image = np.full((256, 256, 3), i, np.uint8)
            image[:128] = np.roll(noise, i, axis=0)
            frame = av.VideoFrame.from_ndarray(image, format="rgb24")
            frame.pts = 14 + i
            frame.time_base = Fraction(1, 10)
            container.mux(video_stream.encode(frame))
            if i >= 120:
                frame = av.AudioFrame.from_ndarray(np.zeros((1, 4800), np.float32), format="fltp", layout="mono")
                frame.sample_rate = 48000
                frame.pts = (14 + i) * 4800
                container.mux(audio_stream.encode(frame))
        container.mux(video_stream.encode(None))
        container.mux(audio_stream.encode(None))
    with av.open(path) as container:
        assert not container.streams.audio[0].codec_context.sample_rate  # not known without decoding ahead

    saved = io.BytesIO()
    VideoFromFile(path).as_trimmed(1.5, 1).save_to(saved, format=VideoContainer.MP4)
    images = VideoFromFile(saved).get_components().images
    assert [round(float(image[200:].mean()) * 255) for image in images] == pytest.approx(list(range(15, 25)), abs=1)


def tone_level(audio, second):
    start = int(second * audio["sample_rate"])
    return float(audio["waveform"][0, 0, start:start + 2000].abs().mean())


@pytest.mark.parametrize("container", [VideoContainer.MP4, VideoContainer.WEBM])
def test_joined_clips_keep_audio_in_sync_after_a_clip_with_short_audio(container):
    images = torch.zeros(10, 32, 32, 3)
    clips = []
    for seconds in (0.3, 1.0):
        waveform = torch.sin(torch.arange(int(seconds * 48000)) * 0.05).mul(0.5).reshape(1, 1, -1)
        audio = {"waveform": waveform, "sample_rate": 48000}
        clip = io.BytesIO()
        VideoFromComponents(VideoComponents(images=images, audio=audio, frame_rate=Fraction(10))).save_to(clip, format=VideoContainer.MP4)
        clips.append(VideoFromFile(clip))
    joined = VideoFromList([clips[0], clips[1], clips[0]])
    buffer = io.BytesIO()
    joined.save_to(buffer, format=container)
    saved = VideoFromFile(buffer)

    assert saved.get_duration() == pytest.approx(3, abs=0.1)
    for video in (joined, saved):
        components = video.get_components()
        assert len(components.images) == 30
        for second, audible in ((0.1, True), (0.6, False), (0.9, False), (1.1, True), (1.8, True), (2.1, True)):
            assert (tone_level(components.audio, second) > 0.1) == audible, second


@pytest.mark.parametrize("container", [VideoContainer.MP4, VideoContainer.WEBM])
def test_joined_single_frame_trims_last_one_frame_each(tmp_path, container):
    clip = write_clip(tmp_path / "clip.mp4", 30)
    buffer = io.BytesIO()
    VideoFromList([clip.as_trimmed(start, 0.1) for start in (0, 1, 2)]).save_to(buffer, format=container)
    saved = VideoFromFile(buffer)

    assert saved.get_duration() == pytest.approx(0.3, abs=0.01)
    assert frame_numbers(saved) == [0, 10, 20]
