import math

import pytest
import torch

from comfy.cli_args import args as cli_args

if not torch.cuda.is_available():
    cli_args.cpu = True

from comfy_extras import compositor_blend  # noqa: E402


@pytest.mark.parametrize("degrees,expected", [(90, (128, -128, 768, 1024)), (180, (0, 0, 1024, 768)), (270, (128, -128, 768, 1024)), (360, (0, 0, 1024, 768))])
def test_layer_rotated_by_a_right_angle_keeps_its_size(degrees, expected):
    assert compositor_blend.placed_bounds(0, 0, 1024, 768, math.radians(degrees)) == expected
    x, y, w, h = compositor_blend.placed_bounds(0, 0, 1024, 768, math.radians(degrees + 1))
    assert w > expected[2] and h > expected[3]
