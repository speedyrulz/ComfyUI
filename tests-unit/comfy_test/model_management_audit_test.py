import pytest
import torch

from comfy.cli_args import args as cli_args

if not torch.cuda.is_available():
    cli_args.cpu = True

import comfy.model_management as model_management  # noqa: E402
import comfy.model_patcher as model_patcher  # noqa: E402


def _patcher():
    cpu = torch.device("cpu")
    return model_patcher.ModelPatcher(torch.nn.Sequential(torch.nn.Linear(4, 4)), cpu, cpu)


def test_m1_free_memory_failed_unload_leaves_no_dead_entries(monkeypatch):
    monkeypatch.setattr(model_management, "current_loaded_models", [])
    a, b = _patcher(), _patcher()
    with torch.inference_mode():
        model_management.load_models_gpu([a])
        model_management.load_models_gpu([b])
    assert len(model_management.current_loaded_models) == 2

    # free_memory unloads index 0 first, then index 1
    first = model_management.current_loaded_models[0]
    second = model_management.current_loaded_models[1]

    def fail_detach(*args, **kwargs):
        raise RuntimeError("unload failed")

    second.model.detach = fail_detach
    with pytest.raises(RuntimeError, match="unload failed"):
        model_management.free_memory(1e30, torch.device("cpu"))

    # the entry that did unload is gone, the one that failed is still listed and usable
    assert first not in model_management.current_loaded_models
    assert model_management.current_loaded_models == [second]
    assert second.real_model is not None and second.real_model() is not None

    model_management.cleanup_models_gc()
    model_management.cleanup_models()
    del second.model.detach
    model_management.free_memory(1e30, torch.device("cpu"))
    assert model_management.current_loaded_models == []
