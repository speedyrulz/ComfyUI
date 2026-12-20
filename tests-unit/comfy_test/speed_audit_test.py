import logging

import torch

from comfy.cli_args import args

if not torch.cuda.is_available():
    args.cpu = True

import comfy.hooks  # noqa: E402
import comfy.model_patcher  # noqa: E402


def test_cached_hook_weights_patch_known_keys_and_skip_unknown(caplog):
    model = torch.nn.Linear(2, 2)
    original = model.weight.detach().clone()
    patcher = comfy.model_patcher.ModelPatcher(model, torch.device("cpu"), torch.device("cpu"))
    group = comfy.hooks.HookGroup()
    patched = torch.full((2, 2), 7.0)
    patcher.cached_hook_patches[group] = {"weight": (patched, torch.device("cpu")), "missing.weight": (patched, torch.device("cpu"))}

    with caplog.at_level(logging.WARNING):
        patcher.patch_hooks(group)
    assert torch.equal(model.weight, patched)
    assert "Key does not exist in model: missing.weight" in caplog.text

    patcher.patch_hooks(None)
    assert torch.equal(model.weight, original)
