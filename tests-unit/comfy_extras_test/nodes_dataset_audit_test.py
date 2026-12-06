import io
import os

import av
import numpy as np
import pytest
import torch
from PIL import Image

from comfy.cli_args import args as cli_args

if not torch.cuda.is_available():
    cli_args.cpu = True

import folder_paths  # noqa: E402
from comfy_api.latest import InputImpl  # noqa: E402
from comfy_extras import nodes_dataset as nd  # noqa: E402


@pytest.fixture
def output_dir(tmp_path, monkeypatch):
    out = tmp_path / "output"
    out.mkdir()
    monkeypatch.setattr(folder_paths, "output_directory", str(out))
    return out


@pytest.mark.parametrize("node", [nd.SaveImageDataSetToFolderNode, nd.SaveImageTextDataSetToFolderNode])
def test_x1_save_prefix_cannot_escape_output_folder(node, output_dir):
    kwargs = {"texts": ["caption"]} if node is nd.SaveImageTextDataSetToFolderNode else {}
    with pytest.raises(ValueError):
        node.execute([torch.rand(1, 8, 8, 3)], ["dataset"], ["../../escaped"], ["overwrite"], **kwargs)
    assert not [p for p in output_dir.parent.rglob("*") if p.name.startswith("escaped")]


def test_x1_save_normal_prefix_keeps_file_names(output_dir):
    nd.SaveImageTextDataSetToFolderNode.execute(
        [torch.rand(1, 8, 8, 3), torch.rand(1, 8, 8, 3)], ["dataset"], ["img"], ["overwrite"], texts=["a", "b"]
    )
    assert sorted(os.listdir(output_dir / "dataset")) == [
        "img_00000.png", "img_00000.txt", "img_00001.png", "img_00001.txt",
    ]


def test_save_caption_name_for_prefix_containing_png(output_dir):
    nd.SaveImageTextDataSetToFolderNode.execute(
        [torch.rand(1, 8, 8, 3)], ["dataset"], ["a.png_b"], ["overwrite"], texts=["a"]
    )
    assert sorted(os.listdir(output_dir / "dataset")) == ["a.png_b_00000.png", "a.png_b_00000.txt"]


def test_x1_save_prefix_subfolder_inside_dataset_still_works(output_dir):
    (output_dir / "dataset" / "sub").mkdir(parents=True)
    nd.SaveImageDataSetToFolderNode.execute([torch.rand(1, 8, 8, 3)], ["dataset"], ["sub/img"], ["overwrite"])
    assert os.listdir(output_dir / "dataset" / "sub") == ["img_00000.png"]


def _save_training(datasets_dir, count, offset):
    latents = [{"samples": torch.full((1, 4, 2, 2), float(offset + i))} for i in range(count)]
    cond = [[[torch.zeros(1, 3, 4), {"pooled_output": torch.zeros(1, 4)}]] for _ in range(count)]
    nd.SaveTrainingDataset.execute(latents, cond, ["run"], [1])


@pytest.fixture
def datasets_dir(tmp_path, monkeypatch):
    root = tmp_path / "datasets"
    root.mkdir()
    monkeypatch.setitem(folder_paths.folder_names_and_paths, "datasets", ([str(root)], set()))
    return root


def test_x2_load_training_dataset_ignores_stale_shards(datasets_dir):
    _save_training(datasets_dir, 5, 100)
    _save_training(datasets_dir, 2, 0)
    latents, _ = nd.LoadTrainingDataset.execute("run").args
    assert [l["samples"].flatten()[0].item() for l in latents] == [0.0, 1.0]


def test_x2_load_training_dataset_without_metadata_loads_all_shards(datasets_dir):
    _save_training(datasets_dir, 3, 0)
    os.remove(datasets_dir / "run" / "metadata.json")
    latents, _ = nd.LoadTrainingDataset.execute("run").args
    assert len(latents) == 3


def test_y6_caption_path_for_extension_text_in_folder_name(tmp_path, monkeypatch):
    monkeypatch.setattr(folder_paths, "input_directory", str(tmp_path))
    folder = tmp_path / "set"
    folder.mkdir()
    sub = folder / "x.png_set"
    sub.mkdir()
    Image.new("RGB", (8, 8)).save(sub / "a.png")
    (sub / "a.txt").write_text("caption one")
    Image.new("RGB", (8, 8)).save(folder / "b.png.png")
    (folder / "b.png.txt").write_text("caption two")

    _, captions = nd.LoadImageTextDataSetFromFolderNode.execute("set").args
    assert sorted(captions) == ["caption one", "caption two"]


@pytest.fixture
def video_path(tmp_path):
    path = str(tmp_path / "synthetic.mp4")
    with av.open(path, "w") as out:
        st = out.add_stream("libx264", rate=10)
        st.width, st.height, st.pix_fmt = 32, 32, "yuv420p"
        st.options = {"crf": "0", "preset": "ultrafast"}
        for i in range(40):
            arr = np.full((32, 32, 3), i * 6, dtype=np.uint8)
            out.mux(st.encode(av.VideoFrame.from_ndarray(arr, format="rgb24")))
        out.mux(st.encode(None))
    return path


def _frame_numbers(video):
    return [round(float(f.mean()) * 255 / 6) for f in video.get_components().images]


def test_y1_uniform_sample_of_trimmed_video_comes_from_trimmed_clip(video_path):
    cropped = nd.VideoTemporalCropNode.execute(InputImpl.VideoFromFile(video_path), 20, 10).result[0]
    sampled = nd.VideoFrameSampleNode.execute(cropped, 5, "uniform", 0).result[0]
    assert all(20 <= n <= 29 for n in _frame_numbers(sampled))
    assert len(_frame_numbers(sampled)) == 5


def test_y1_random_sample_of_trimmed_video_comes_from_trimmed_clip(video_path):
    cropped = nd.VideoTemporalCropNode.execute(InputImpl.VideoFromFile(video_path), 20, 10).result[0]
    sampled = nd.VideoFrameSampleNode.execute(cropped, 5, "random", 3).result[0]
    assert all(20 <= n <= 29 for n in _frame_numbers(sampled))


def test_y1_uniform_sample_of_in_memory_video_trimmed_from_the_end(video_path):
    with open(video_path, "rb") as f:
        video = InputImpl.VideoFromFile(io.BytesIO(f.read()), start_time=-1.0)
    sampled = nd.VideoFrameSampleNode.execute(video, 5, "uniform", 0).result[0]
    assert len(_frame_numbers(sampled)) == 5
    assert all(30 <= n <= 39 for n in _frame_numbers(sampled))


def test_y1_uniform_sample_of_untrimmed_video_unchanged(video_path):
    sampled = nd.VideoFrameSampleNode.execute(InputImpl.VideoFromFile(video_path), 5, "uniform", 0).result[0]
    assert _frame_numbers(sampled) == [0, 10, 20, 29, 39]
