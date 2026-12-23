import copy
import json
from types import SimpleNamespace

import pytest
import torch

from comfy.cli_args import args as cli_args

if not torch.cuda.is_available():
    cli_args.cpu = True

import comfy.model_management  # noqa: E402
import comfy.model_patcher  # noqa: E402
import comfy.sd  # noqa: E402
import comfy.sd1_clip  # noqa: E402
import comfy.supported_models  # noqa: E402
import comfy.text_encoders.ace15  # noqa: E402
import nodes  # noqa: E402
from comfy.ldm.models.autoencoder import AutoencoderKL  # noqa: E402
from comfy.text_encoders.ace_text_cleaners import multilingual_cleaners  # noqa: E402
from comfy.text_encoders.longcat_image import split_quotation  # noqa: E402
from comfy.weight_adapter import GLoRAAdapter, LoHaAdapter, LoKrAdapter, LoRAAdapter  # noqa: E402
from comfy.weight_adapter.bypass import BypassInjectionManager  # noqa: E402

CPU = torch.device("cpu")


@pytest.fixture(autouse=True)
def _cpu_only(monkeypatch):
    monkeypatch.setattr(comfy.model_management, "get_torch_device", lambda: CPU)
    monkeypatch.setattr(comfy.model_management, "lora_compute_dtype", lambda device: torch.float32)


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


def test_cogvideox_checkpoint_text_encoder_loads(monkeypatch):
    init = comfy.sd1_clip.SDClipModel.__init__

    def tiny_init(self, *args, **kwargs):
        with open(kwargs["textmodel_json_config"], encoding="utf-8") as f:
            config = json.load(f)
        config.update(num_layers=1, d_model=16, d_kv=8, num_heads=2, d_ff=8)
        kwargs["textmodel_json_config"] = config
        init(self, *args, **kwargs)

    monkeypatch.setattr(comfy.sd1_clip.SDClipModel, "__init__", tiny_init)
    config = comfy.supported_models.CogVideoX_T2V({"num_attention_heads": 30})
    key = "t5xxl.transformer.encoder.final_layer_norm.weight"
    sd = {"text_encoders." + key: torch.full((16,), 3.0, dtype=torch.float16)}

    target = config.clip_target(sd)
    clip = comfy.sd.CLIP(target, state_dict=config.process_clip_state_dict(sd))
    assert torch.equal(clip.cond_stage_model.state_dict()[key], torch.full((16,), 3.0, dtype=torch.float16))
    assert len(clip.tokenize("a cat")["t5xxl"][0]) == 226


@pytest.mark.parametrize("prompt", ["a man who isn't tall and doesn't smile", "he isn't, can't and won't, i'm sure"])
def test_longcat_prompt_keeps_every_apostrophe_word(prompt):
    assert split_quotation(prompt) == [(prompt, False)]


def test_longcat_quoted_text_next_to_apostrophe_words():
    assert split_quotation("it isn't a sign that doesn't say 'hello'") == [("it isn't a sign that doesn't say ", False), ("'hello'", True)]


def test_vae_decode_tiled_single_frame_5d_latent_with_image_vae():
    torch.manual_seed(0)
    ddconfig = {"double_z": True, "z_channels": 4, "resolution": 32, "in_channels": 3, "out_ch": 3, "ch": 128, "ch_mult": [1, 2, 4, 4], "num_res_blocks": 2, "attn_resolutions": [], "dropout": 0.0}
    sd = {k: torch.randn_like(v) * 0.02 for k, v in AutoencoderKL(ddconfig=ddconfig, embed_dim=4).state_dict().items()}
    vae = comfy.sd.VAE(sd=sd)
    latent = torch.randn(1, 4, 1, 4, 4)
    out = nodes.VAEDecodeTiled().decode(vae, {"samples": latent}, 64)[0]
    assert out.shape == (1, 32, 32, 3)
    assert torch.equal(out, nodes.VAEDecodeTiled().decode(vae, {"samples": latent[:, :, 0]}, 64)[0])


def _run_bypass(module, adapter, x, strength=1.0):
    manager = BypassInjectionManager()
    manager.add_adapter("0.weight", adapter, strength=strength)
    injection = manager.create_injections(torch.nn.Sequential(module))[0]
    injection.inject(None)
    try:
        return module(x)
    finally:
        injection.eject(None)


@pytest.mark.parametrize("shapes", [
    {"a1": (6, 2), "a2": (2, 6), "b1": (8, 2), "b2": (2, 6)},
    {"a1": (2, 6), "a2": (6, 2), "b1": (2, 6), "b2": (8, 2)},
], ids=["new", "old"])
def test_glora_linear_bypass_matches_merge(shapes):
    torch.manual_seed(0)
    layer = torch.nn.Linear(6, 8)
    x = torch.randn(3, 6)
    adapter = GLoRAAdapter.load("m", {"m.{}.weight".format(k): torch.randn(s) for k, s in shapes.items()}, 1.0, None, set())
    merged = adapter.calculate_weight(layer.weight.detach().clone(), "m.weight", 0.5, 1.0, None, lambda a: a)
    out = _run_bypass(layer, adapter, x, strength=0.5)
    torch.testing.assert_close(out, torch.nn.functional.linear(x, merged, layer.bias), atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("layer,x_shape", [
    (torch.nn.Linear(6, 8), (3, 6)),
    (torch.nn.Conv1d(4, 8, 3, padding=1), (2, 4, 5)),
    (torch.nn.Conv2d(4, 8, 3, stride=2, groups=2), (2, 4, 7, 7)),
    (torch.nn.Conv3d(4, 8, (1, 2, 2)), (2, 4, 2, 4, 4)),
], ids=["linear", "conv1d", "grouped_conv2d", "conv3d"])
def test_loha_bypass_training_matches_weight_training(layer, x_shape):
    torch.manual_seed(0)
    x = torch.randn(x_shape)
    adapter = LoHaAdapter.create_train(layer.weight, rank=2, alpha=1.0)
    adapter.hada_w1_b.data.normal_()
    out = _run_bypass(layer, adapter, x)

    merged = copy.deepcopy(layer)
    merged.weight.data = adapter(layer.weight).detach()
    torch.testing.assert_close(out, merged(x), atol=1e-4, rtol=1e-4)

    out.square().mean().backward()
    for name in ("hada_w1_a", "hada_w1_b", "hada_w2_a", "hada_w2_b"):
        assert getattr(adapter, name).grad.abs().sum() > 0


def test_continue_training_conv_lora_matches_merge():
    torch.manual_seed(0)
    layer = torch.nn.Conv2d(4, 8, 3)
    adapter = LoRAAdapter.load("m", {"m.lora_up.weight": torch.randn(8, 2, 1, 1), "m.lora_down.weight": torch.randn(2, 4, 3, 3)}, 1.0, None)
    merged = adapter.calculate_weight(layer.weight.detach().clone(), "m.weight", 1.0, 1.0, None, lambda a: a)
    train = adapter.to_train()
    torch.testing.assert_close(train(layer.weight).detach(), merged)

    x = torch.randn(1, 4, 5, 5)
    torch.testing.assert_close(_run_bypass(layer, train, x), torch.nn.functional.conv2d(x, merged, layer.bias), atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("prompt,same_as", [("a cat, embedding:", "a cat, "), ("photo of embedding:(cat:1.2)", "photo of (cat:1.2)"), ("embedding: ", "")])
def test_empty_embedding_name_is_ignored(tmp_path, prompt, same_as):
    tokenizer = comfy.sd1_clip.SD1Tokenizer(embedding_directory=str(tmp_path))
    tokens = [t[:2] for t in tokenizer.tokenize_with_weights(prompt)["l"][0]]
    assert tokens == [t[:2] for t in tokenizer.tokenize_with_weights(same_as)["l"][0]]


def test_list_embedding_of_another_width_is_skipped(tmp_path):
    torch.save([{"a": torch.ones(2, 768)}], tmp_path / "lst.pt")
    assert torch.equal(comfy.sd1_clip.load_embed("lst", str(tmp_path), 768), torch.ones(2, 768))
    assert comfy.sd1_clip.load_embed("lst", str(tmp_path), 1024) is None


@pytest.mark.parametrize("text,expected", [
    ("I got $20 now", "i got twenty now"),
    ("pay £5,000", "pay five thousand"),
    ("only 3€", "only three"),
    ("just $20.50", "just twenty point five"),
])
def test_ace_lyrics_whole_currency_amounts(text, expected):
    assert multilingual_cleaners(text, "en") == expected
