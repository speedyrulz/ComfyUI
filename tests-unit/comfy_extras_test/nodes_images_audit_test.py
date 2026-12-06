import io
import os
import types

import torch

from comfy.cli_args import args as cli_args

if not torch.cuda.is_available():
    cli_args.cpu = True

import folder_paths  # noqa: E402
from comfy_extras import nodes_images  # noqa: E402

SVG = b'<svg xmlns="http://www.w3.org/2000/svg" width="4" height="4"></svg>'


def _save_svg(tmp_path, monkeypatch, disable_metadata):
    monkeypatch.setattr(folder_paths, "get_output_directory", lambda: str(tmp_path))
    monkeypatch.setattr(cli_args, "disable_metadata", disable_metadata)
    monkeypatch.setattr(nodes_images.SaveSVGNode, "hidden", types.SimpleNamespace(prompt={"1": {"class_type": "SECRET_PROMPT"}}, extra_pnginfo={"workflow": {"secret": "WORKFLOW"}}), raising=False)
    svg = types.SimpleNamespace(data=[io.BytesIO(SVG)])
    nodes_images.SaveSVGNode.execute(svg, "svgtest/x")
    with open(os.path.join(str(tmp_path), "svgtest", "x_00001_.svg"), "rb") as f:
        return f.read()


def test_x4_save_svg_disable_metadata_omits_prompt_and_workflow(tmp_path, monkeypatch):
    data = _save_svg(tmp_path, monkeypatch, True)
    assert data == SVG


def test_x4_save_svg_metadata_kept_without_flag(tmp_path, monkeypatch):
    data = _save_svg(tmp_path, monkeypatch, False)
    assert b"SECRET_PROMPT" in data and b"WORKFLOW" in data
