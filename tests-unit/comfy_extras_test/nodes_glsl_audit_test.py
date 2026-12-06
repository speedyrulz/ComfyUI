import numpy as np
import torch

from comfy.cli_args import args as cli_args

if not torch.cuda.is_available():
    cli_args.cpu = True

from comfy_extras import nodes_glsl  # noqa: E402


def test_y2_glsl_shader_repeats_last_image_of_shorter_batch(monkeypatch):
    captured = {}

    def fake_render(shader, width, height, image_batches, *args):
        captured["batches"] = image_batches
        return [[np.zeros((height, width, 4), np.float32)] * nodes_glsl.MAX_OUTPUTS for _ in image_batches]

    monkeypatch.setattr(nodes_glsl, "_render_shader_batch", fake_render)
    monkeypatch.setattr(nodes_glsl.GLSLShader, "_build_ui_output", classmethod(lambda cls, images, out: {}))
    images = {"image0": torch.rand(3, 8, 8, 3), "image1": torch.rand(1, 8, 8, 3)}
    nodes_glsl.GLSLShader.execute(nodes_glsl.DEFAULT_FRAGMENT_SHADER, {"size_mode": "from_input"}, images)
    assert len(captured["batches"]) == 3
    for batch in captured["batches"]:
        assert np.array_equal(batch[1], images["image1"][0].numpy())
