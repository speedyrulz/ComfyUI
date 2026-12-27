import math

import pytest
import torch

from comfy.cli_args import args as cli_args

if not torch.cuda.is_available():
    cli_args.cpu = True

from comfy_extras import compositor_blend, nodes_dataset  # noqa: E402


@pytest.mark.parametrize("degrees,expected", [(90, (128, -128, 768, 1024)), (180, (0, 0, 1024, 768)), (270, (128, -128, 768, 1024)), (360, (0, 0, 1024, 768))])
def test_layer_rotated_by_a_right_angle_keeps_its_size(degrees, expected):
    assert compositor_blend.placed_bounds(0, 0, 1024, 768, math.radians(degrees)) == expected
    x, y, w, h = compositor_blend.placed_bounds(0, 0, 1024, 768, math.radians(degrees + 1))
    assert w > expected[2] and h > expected[3]


def test_text_nodes_output_text_and_not_a_list():
    assert nodes_dataset.TruncateTextNode.execute("Hello World", max_length=5).args[0] == "Hello"
    assert not nodes_dataset.TruncateTextNode.define_schema().outputs[0].is_output_list
    assert nodes_dataset.MergeTextListsNode.execute(["a", "b"]).args[0] == ["a", "b"]
    assert nodes_dataset.MergeTextListsNode.define_schema().outputs[0].is_output_list
