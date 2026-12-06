import safetensors.torch
import torch

from comfy.cli_args import args as cli_args

if not torch.cuda.is_available():
    cli_args.cpu = True

import folder_paths  # noqa: E402
from comfy_extras import nodes_train  # noqa: E402


def test_t6_draw_loss_graph_with_equal_values():
    nodes_train.draw_loss_graph({0: 0.5, 1: 0.5, 2: 0.5}, 3)


def test_t6_loss_graph_node_with_single_and_equal_values():
    nodes_train.LossGraphNode.execute({"loss": [0.5]}, "loss")
    nodes_train.LossGraphNode.execute({"loss": [0.3, 0.3]}, "loss")


def _lora_dir(tmp_path, monkeypatch, name):
    safetensors.torch.save_file({"a": torch.zeros(1)}, str(tmp_path / name))
    monkeypatch.setitem(folder_paths.folder_names_and_paths, "loras", ([str(tmp_path)], {".safetensors"}))


def test_t7_existing_lora_without_step_count_starts_at_zero(tmp_path, monkeypatch):
    _lora_dir(tmp_path, monkeypatch, "my_style_lora.safetensors")
    weights, steps = nodes_train._load_existing_lora("my_style_lora.safetensors")
    assert steps == 0 and "a" in weights


def test_t7_existing_lora_named_by_save_node_keeps_step_count(tmp_path, monkeypatch):
    name = "loras/trained_lora_10_steps_00001_.safetensors".split("/")[-1]
    _lora_dir(tmp_path, monkeypatch, name)
    assert nodes_train._load_existing_lora(name)[1] == 10
