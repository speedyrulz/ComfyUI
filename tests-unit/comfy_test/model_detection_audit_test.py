import torch

from comfy.cli_args import args as cli_args

if not torch.cuda.is_available():
    cli_args.cpu = True

from comfy.model_detection import model_config_from_unet  # noqa: E402


def test_f5_quantized_unknown_model_returns_none():
    sd = {
        "input_blocks.0.0.weight": torch.zeros(17, 4, 3, 3),
        "input_blocks.0.0.comfy_quant": torch.zeros(1),
    }
    assert model_config_from_unet(sd, "") is None
