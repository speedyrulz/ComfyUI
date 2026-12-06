import pytest
import torch

from comfy.cli_args import args as cli_args

if not torch.cuda.is_available():
    cli_args.cpu = True

import comfy.memory_management  # noqa: E402
import comfy.utils  # noqa: E402


@pytest.mark.parametrize("aimdo", [False, True])
def test_a3_2_missing_safetensors_raises_original_error(aimdo, tmp_path, monkeypatch):
    monkeypatch.setattr(comfy.memory_management, "aimdo_enabled", aimdo)
    with pytest.raises(FileNotFoundError):
        comfy.utils.load_torch_file(str(tmp_path / "missing.safetensors"))
