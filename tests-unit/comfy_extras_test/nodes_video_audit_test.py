import os
import types

import torch

from comfy.cli_args import args as cli_args

if not torch.cuda.is_available():
    cli_args.cpu = True

import folder_paths  # noqa: E402
from comfy_extras import nodes_video  # noqa: E402


def _save_webm(tmp_path, monkeypatch, disable_metadata):
    monkeypatch.setattr(folder_paths, "get_output_directory", lambda: str(tmp_path))
    monkeypatch.setattr(cli_args, "disable_metadata", disable_metadata)
    monkeypatch.setattr(nodes_video.SaveWEBM, "hidden", types.SimpleNamespace(prompt={"1": {"class_type": "SECRET_PROMPT"}}, extra_pnginfo={"workflow": {"secret": "WORKFLOW"}}), raising=False)
    nodes_video.SaveWEBM.execute(torch.rand(2, 16, 16, 3), "vp9", 5.0, "webmtest/y", 40.0)
    with open(os.path.join(str(tmp_path), "webmtest", "y_00001_.webm"), "rb") as f:
        return f.read()


def test_x4_save_webm_disable_metadata_omits_prompt_and_workflow(tmp_path, monkeypatch):
    data = _save_webm(tmp_path, monkeypatch, True)
    assert b"SECRET_PROMPT" not in data
    assert b"WORKFLOW" not in data


def test_x4_save_webm_metadata_kept_without_flag(tmp_path, monkeypatch):
    data = _save_webm(tmp_path, monkeypatch, False)
    assert b"SECRET_PROMPT" in data
    assert b"WORKFLOW" in data
