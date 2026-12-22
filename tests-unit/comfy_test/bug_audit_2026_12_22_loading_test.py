from types import SimpleNamespace

import pytest
import torch

from comfy.cli_args import args as cli_args

if not torch.cuda.is_available():
    cli_args.cpu = True

import comfy.model_patcher  # noqa: E402
import comfy.sd  # noqa: E402
import comfy.supported_models  # noqa: E402
import comfy.text_encoders.ace15  # noqa: E402
from comfy.weight_adapter import LoKrAdapter  # noqa: E402

CPU = torch.device("cpu")


def _bypass_model():
    model = torch.nn.Module()
    model.diffusion_model = torch.nn.Sequential(torch.nn.Linear(4, 4, bias=False), torch.nn.Linear(4, 4, bias=False))
    model.model_config = SimpleNamespace(unet_config={})
    model.device = CPU
    return comfy.model_patcher.ModelPatcher(model, CPU, CPU)


def _lora(layers):
    lora = {}
    for layer in layers:
        lora["diffusion_model.{}.lora_up.weight".format(layer)] = torch.randn(4, 2)
        lora["diffusion_model.{}.lora_down.weight".format(layer)] = torch.randn(2, 4)
    return lora


def _run_loras(patcher, load, loras, x):
    for lora in loras:
        patcher = load(patcher, None, lora, 1.0, 0.0)[0]
    patcher.patch_model()
    out = patcher.model.diffusion_model(x).detach()
    patcher.unpatch_model(CPU)
    return out


def test_stacked_bypass_loras_all_apply():
    torch.manual_seed(0)
    patcher = _bypass_model()
    layers = patcher.model.diffusion_model
    a, b = _lora([0, 1]), _lora([0])
    x = torch.randn(3, 4)
    base = layers(x).detach()

    expected = _run_loras(patcher, comfy.sd.load_lora_for_models, [a, b], x)
    out = _run_loras(patcher, comfy.sd.load_bypass_lora_for_models, [a, b], x)
    torch.testing.assert_close(out, expected, atol=1e-4, rtol=1e-4)

    # Both LoRAs wrap layer 0, ejecting must bring back its own forward.
    assert layers[0].forward.__func__ is torch.nn.Linear.forward
    assert torch.equal(layers(x), base)


class _Clip:
    def __init__(self, patcher):
        self.patcher = patcher
        self.cond_stage_model = patcher.model

    def clone(self):
        return _Clip(self.patcher.clone())


def test_stacked_bypass_loras_keep_clip_injections():
    model = torch.nn.Module()
    model.layer = torch.nn.Linear(4, 4)
    clip = _Clip(comfy.model_patcher.ModelPatcher(model, CPU, CPU))
    lora = {"text_encoders.layer.lora_up.weight": torch.ones(4, 1), "text_encoders.layer.lora_down.weight": torch.ones(1, 4)}

    first = comfy.sd.load_bypass_lora_for_models(None, clip, lora, 0.0, 1.0)[1]
    second = comfy.sd.load_bypass_lora_for_models(None, first, lora, 0.0, 1.0)[1]
    assert len(first.patcher.get_injections("bypass_lora")) == 1
    assert len(second.patcher.get_injections("bypass_lora")) == 2


@pytest.mark.parametrize("shape", [(8, 4), (8, 4, 3), (8, 4, 3, 3), (8, 4, 1, 2, 2)])
def test_lokr_merge_matches_trained_weight(shape):
    torch.manual_seed(0)
    weight = torch.randn(shape)
    train = LoKrAdapter.create_train(weight, rank=2)
    train.lokr_w1.data.normal_()
    sd = {"m.{}".format(k): v.detach() for k, v in train.named_parameters()}
    adapter = LoKrAdapter.load("m", sd, 1.0, None, set())
    merged = adapter.calculate_weight(weight.clone(), "m.weight", 1.0, 1.0, None, lambda a: a)
    torch.testing.assert_close(merged, train(weight).detach())


def test_ace15_clip_target_without_text_encoder():
    target = comfy.supported_models.ACEStep15({}).clip_target({"model.diffusion_model.x.weight": torch.zeros(1)})
    assert target.tokenizer is comfy.text_encoders.ace15.ACE15Tokenizer
    assert issubclass(target.clip, torch.nn.Module)
