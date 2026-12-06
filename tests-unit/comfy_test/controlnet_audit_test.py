import torch

from comfy.cli_args import args as cli_args

if not torch.cuda.is_available():
    cli_args.cpu = True

import comfy.controlnet  # noqa: E402


def test_s5_control_lora_cleanup_before_pre_run():
    control = comfy.controlnet.ControlLora({})
    control.cleanup()
    assert control.control_model is None
