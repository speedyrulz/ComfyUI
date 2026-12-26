import json
import math
from types import SimpleNamespace

import pytest
import safetensors
import torch

from comfy.cli_args import args as cli_args

if not torch.cuda.is_available():
    cli_args.cpu = True

import comfy.cldm.cldm  # noqa: E402
import comfy.controlnet  # noqa: E402
import comfy.ldm.lightricks.model  # noqa: E402
import comfy.ldm.lightricks.vae.causal_video_autoencoder  # noqa: E402
import comfy.lora  # noqa: E402
import comfy.memory_management  # noqa: E402
import comfy.model_base  # noqa: E402
import comfy.model_management  # noqa: E402
import comfy.model_patcher  # noqa: E402
import comfy.ops  # noqa: E402
import comfy.sampler_helpers  # noqa: E402
import comfy.samplers  # noqa: E402
import comfy.sd  # noqa: E402
import comfy.supported_models  # noqa: E402
import comfy.utils  # noqa: E402
from comfy.quant_ops import QUANT_ALGOS, QuantizedTensor  # noqa: E402
from comfy_extras import nodes_lora_extract, nodes_model_merging  # noqa: E402

CPU = torch.device("cpu")


class CountingModel(torch.nn.Module):
    def __init__(self, seed=0):
        super().__init__()
        self.diffusion_model = torch.nn.Module()
        self.diffusion_model.blocks = torch.nn.ModuleList([torch.nn.Linear(4, 4) for _ in range(12)])
        self.diffusion_model.head = torch.nn.Linear(4, 4)
        self.diffusion_model.register_buffer("position_ids", torch.arange(4))
        self.diffusion_model.logit_scale = torch.nn.Parameter(torch.ones(()))
        self.state_dict_calls = 0

    def state_dict(self, *args, **kwargs):
        self.state_dict_calls += 1
        return super().state_dict(*args, **kwargs)


def make_patcher():
    return comfy.model_patcher.ModelPatcher(CountingModel(), CPU, CPU)


def make_clip(patcher):
    clip = comfy.sd.CLIP(no_init=True)
    clip.patcher = patcher
    clip.cond_stage_model = patcher.model
    clip.tokenizer = None
    clip.tokenizer_metadata = {}
    clip.layer_idx = None
    clip.tokenizer_options = {}
    clip.use_clip_schedule = False
    clip.apply_hooks_to_conds = None
    return clip


def merge_inputs():
    m1, m2 = make_patcher(), make_patcher()
    key = "diffusion_model.blocks.1.weight"
    m1.add_patches({(key, (0, 0, 2)): ("diff", (torch.ones(2, 4),))}, 0.4)
    m2.add_patches({(key, (0, 0, 2), lambda a: a * 2): ("diff", (torch.ones(2, 4),)), "diffusion_model.head.bias": ("diff", (torch.ones(4),))}, 0.7)
    m1.model_size()  # the first clone measures the model
    return m1, m2


def merged_weights(patcher):
    return {k: comfy.lora.calculate_weight(patcher.patches[k], comfy.utils.get_attr(patcher.model, k).detach().to(torch.float32, copy=True), k) for k in patcher.patches}


def check_merge(merged, m1, m2, strengths, max_state_dicts):
    calls = m1.model.state_dict_calls
    expected = m1.clone()
    kp = m2.get_key_patches()
    for k, (strength_patch, strength_model) in strengths.items():
        expected.add_patches({k: kp[k]}, strength_patch, strength_model)

    assert merged.patches.keys() == expected.patches.keys()
    for k in expected.patches:
        assert [(p[0], p[2], p[3], p[4]) for p in merged.patches[k]] == [(p[0], p[2], p[3], p[4]) for p in expected.patches[k]]
    want = merged_weights(expected)
    for k, weight in merged_weights(merged).items():
        assert torch.equal(weight, want[k])
    assert calls <= max_state_dicts


def test_model_merge_nodes_patch_all_weights_in_one_call():
    m1, m2 = merge_inputs()
    keys = list(m2.get_key_patches("diffusion_model."))
    for node, kwargs, strengths in (
        (nodes_model_merging.ModelMergeSimple, {"ratio": 0.3}, (0.7, 0.3)),
        (nodes_model_merging.ModelSubtract, {"multiplier": 1.5}, (-1.5, 1.5)),
        (nodes_model_merging.ModelAdd, {}, (1.0, 1.0)),
    ):
        m1.model.state_dict_calls = 0
        merged, = node().merge(m1, m2, **kwargs)
        check_merge(merged, m1, m2, {k: strengths for k in keys}, 1)


def test_clip_merge_nodes_patch_all_weights_in_one_call():
    m1, m2 = merge_inputs()
    keys = [k for k in m2.get_key_patches() if k not in ("diffusion_model.position_ids", "diffusion_model.logit_scale")]
    for node, kwargs, strengths in (
        (nodes_model_merging.CLIPMergeSimple, {"ratio": 0.3}, (0.7, 0.3)),
        (nodes_model_merging.CLIPSubtract, {"multiplier": 1.5}, (-1.5, 1.5)),
        (nodes_model_merging.CLIPAdd, {}, (1.0, 1.0)),
    ):
        m1.model.state_dict_calls = 0
        merged, = node().merge(make_clip(m1), make_clip(m2), **kwargs)
        check_merge(merged.patcher, m1, m2, {k: strengths for k in keys}, 1)


def test_model_merge_blocks_uses_longest_prefix_and_groups_ratios():
    m1, m2 = merge_inputs()
    ratios = {"blocks.0.": 0.5, "blocks.1": 0.2, "blocks.1.": 0.9, "blocks.11.": 0.5}
    strengths = {}
    for k in m2.get_key_patches("diffusion_model."):
        ratio = 0.5
        if k.startswith("diffusion_model.blocks.1."):
            ratio = 0.9
        elif k.startswith("diffusion_model.blocks.10."):
            ratio = 0.2
        strengths[k] = (1.0 - ratio, ratio)
    m1.model.state_dict_calls = 0
    merged, = nodes_model_merging.ModelMergeBlocks().merge(m1, m2, **ratios)
    check_merge(merged, m1, m2, strengths, 3)


def quantize_sd(weights, fmt):
    sd = {}
    for name, weight in weights.items():
        kwargs = {"scale": "recalculate"} if fmt.startswith("float8") else {}
        sd.update(QuantizedTensor.from_float(weight, QUANT_ALGOS[fmt]["comfy_tensor_layout"], **kwargs).state_dict(f"{name}.weight"))
        sd[f"{name}.comfy_quant"] = torch.tensor(list(json.dumps({"format": fmt}).encode()), dtype=torch.uint8)
    return sd


def quantized_linear_patcher(weight, fmt):
    model = torch.nn.Module()
    model.diffusion_model = torch.nn.Module()
    model.diffusion_model.fc = comfy.ops.mixed_precision_ops({}, torch.float32).Linear(weight.shape[1], weight.shape[0], bias=False)
    model.load_state_dict(quantize_sd({"diffusion_model.fc": weight}, fmt))
    return comfy.model_patcher.ModelPatcher(model, CPU, CPU)


@pytest.mark.parametrize("fmt", ["float8_e4m3fn", "int8_tensorwise"])
@pytest.mark.parametrize("full_load", [True, False])
@pytest.mark.parametrize("lora_type", list(nodes_lora_extract.LORAType))
def test_extract_lora_from_quantized_models_uses_real_weights(monkeypatch, fmt, full_load, lora_type):
    g = torch.Generator().manual_seed(0)
    w1, w2 = torch.randn(16, 16, generator=g) * 0.1, torch.randn(16, 16, generator=g) * 0.1
    diff, = nodes_model_merging.ModelSubtract().merge(quantized_linear_patcher(w1, fmt), quantized_linear_patcher(w2, fmt), 1.0)
    monkeypatch.setattr(comfy.model_management, "load_models_gpu", lambda models: [m.load(CPU, full_load=full_load) for m in models])

    sd = nodes_lora_extract.calc_lora_model(diff, 16, "diffusion_model.", "diffusion_model.", {}, lora_type)
    if lora_type == nodes_lora_extract.LORAType.FULL_DIFF:
        out = sd["diffusion_model.fc.diff"]
    else:
        out = sd["diffusion_model.fc.lora_up.weight"].float() @ sd["diffusion_model.fc.lora_down.weight"].float()
    assert not isinstance(out, QuantizedTensor)
    assert (out - (w1 - w2)).abs().max() < 0.5 * (w1 - w2).abs().max()


@pytest.mark.parametrize("kernel", [(1, 2, 2), (3,), (3, 3), (1, 1), (1, 1, 1)])
def test_extract_lora_handles_conv_layers_of_any_rank(monkeypatch, kernel):
    g = torch.Generator().manual_seed(0)
    weight = (torch.randn(12, 2, generator=g) @ torch.randn(2, 3 * math.prod(kernel), generator=g)).reshape(12, 3, *kernel) * 0.01
    model = torch.nn.Module()
    model.diffusion_model = torch.nn.Module()
    model.diffusion_model.conv = getattr(comfy.ops.disable_weight_init, f"Conv{len(kernel)}d")(3, 12, kernel, bias=False)
    model.diffusion_model.conv.weight = torch.nn.Parameter(weight, requires_grad=False)
    monkeypatch.setattr(comfy.model_management, "load_models_gpu", lambda models: None)
    monkeypatch.setattr(nodes_lora_extract, "CLAMP_QUANTILE", 1.0)

    sd = nodes_lora_extract.calc_lora_model(comfy.model_patcher.ModelPatcher(model, CPU, CPU), 2, "diffusion_model.", "diffusion_model.", {}, nodes_lora_extract.LORAType.STANDARD)
    assert sd["diffusion_model.conv.lora_up.weight"].shape == (12, 2) + (1,) * len(kernel)
    assert sd["diffusion_model.conv.lora_down.weight"].shape == (2, 3) + kernel
    patches = comfy.lora.load_lora(sd, {"diffusion_model.conv": "diffusion_model.conv.weight"})
    out = comfy.lora.calculate_weight([(1.0, patches["diffusion_model.conv.weight"], 1.0, None, None)], torch.zeros_like(weight), "conv")
    assert (out - weight).abs().max() < 0.2 * weight.abs().max()


SDXL_CONFIG = {
    "use_checkpoint": False, "image_size": 32, "out_channels": 4, "use_spatial_transformer": True, "legacy": False,
    "num_classes": "sequential", "adm_in_channels": 32, "in_channels": 4, "model_channels": 32, "num_res_blocks": [1, 1],
    "transformer_depth": [0, 1], "channel_mult": [1, 2], "transformer_depth_middle": 1, "use_linear_in_transformer": True,
    "context_dim": 32, "num_head_channels": 32, "transformer_depth_output": [0, 0, 1, 1], "use_temporal_attention": False,
    "use_temporal_resblock": False,
}


def random_state_dict(module, seed):
    g = torch.Generator().manual_seed(seed)
    return {k: torch.randn(v.shape, generator=g) * 0.05 for k, v in module.state_dict().items()}


def sdxl_model(fmt=None):
    sd = random_state_dict(comfy.model_base.SDXL(comfy.supported_models.SDXL(dict(SDXL_CONFIG)), device="cpu").diffusion_model, 1)
    model_config = comfy.supported_models.SDXL(dict(SDXL_CONFIG))
    if fmt is not None:
        layers = [k[:-len(".weight")] for k in sd if ".attn1." in k and k.endswith(".weight")]
        sd.update(quantize_sd({k: sd.pop(k + ".weight") for k in layers}, fmt))
        model_config.quant_config = {"mixed_ops": True}
        model_config.set_inference_dtype(torch.float32, torch.float32)
    model = comfy.model_base.SDXL(model_config, device="cpu")
    missing, unexpected = model.diffusion_model.load_state_dict(sd, strict=False)
    assert not missing and not unexpected
    return model


def control_lora():
    control_config = {k: v for k, v in SDXL_CONFIG.items() if k != "out_channels"}
    control_model = comfy.cldm.cldm.ControlNet(**control_config, hint_channels=3, operations=comfy.ops.disable_weight_init, dtype=torch.float32)
    weights = {k: v for k, v in random_state_dict(control_model, 2).items() if k.startswith(("input_hint_block", "zero_convs", "middle_block_out"))}
    g = torch.Generator().manual_seed(3)
    k = "middle_block.1.transformer_blocks.0.attn1.to_q"
    weights[k + ".up"], weights[k + ".down"] = torch.randn(64, 2, generator=g) * 0.05, torch.randn(2, 64, generator=g) * 0.05
    return comfy.controlnet.ControlLora(weights).set_cond_hint(torch.rand(1, 3, 64, 64, generator=g))


@pytest.mark.parametrize("fmt", ["float8_e4m3fn", "int8_tensorwise"])
def test_control_lora_uses_real_weights_of_quantized_model(fmt):
    g = torch.Generator().manual_seed(4)
    x = torch.randn(1, 4, 8, 8, generator=g)
    cond = {"c_crossattn": torch.randn(1, 4, 32, generator=g), "y": torch.randn(1, 32, generator=g)}
    out = []
    for model in (sdxl_model(), sdxl_model(fmt)):
        control = control_lora()
        control.pre_run(model, lambda percent: 999999999.9 if percent == 0.0 else 0.0)
        out.append(control.get_control(x, torch.tensor([5.0]), cond, 1, {})["middle"][0])
        control.cleanup()
    assert (out[1] - out[0]).norm() < 0.05 * out[0].norm()


def test_control_lora_follows_each_model_of_a_multigpu_setup(monkeypatch):
    monkeypatch.setattr(comfy.model_management, "get_torch_device", lambda: torch.device("meta"))  # none of the models is on the default device
    devices = [CPU, torch.device("cpu:0")]  # different keys, both run on the CPU
    patcher, extra = (comfy.model_patcher.ModelPatcher(sdxl_model(), device, CPU) for device in devices)
    patcher.set_additional_models("multigpu", [extra])
    patcher.pre_run()

    control = control_lora().set_previous_controlnet(control_lora())
    conds = {"positive": [{"control": control}]}
    comfy.sampler_helpers.preprocess_multigpu_conds(conds, patcher, {})
    comfy.samplers.pre_run_control(patcher.model, conds["positive"])

    g = torch.Generator().manual_seed(4)
    x = torch.randn(1, 4, 8, 8, generator=g)
    cond = {"c_crossattn": torch.randn(1, 4, 32, generator=g), "y": torch.randn(1, 32, generator=g)}
    out = []
    for p, device in zip((patcher, extra), devices):
        c = control.get_instance_for_device(device)
        for used in (c, c.previous_controlnet):
            assert used.control_model.input_blocks[0][0].weight.data_ptr() == p.model.diffusion_model.input_blocks[0][0].weight.data_ptr()
        out.append(c.get_control(x, torch.tensor([5.0]), cond, 1, {})["middle"][0])
    assert torch.equal(out[0], out[1])


LTXV_CONFIG = json.dumps({"transformer": {"causal_temporal_positioning": True}})


@pytest.fixture
def ltxv_file(tmp_path):
    def write(metadata):
        model = comfy.ldm.lightricks.model.LTXVModel(
            in_channels=128, cross_attention_dim=128, attention_head_dim=4, num_attention_heads=32, caption_channels=4096, num_layers=1,
            operations=comfy.ops.disable_weight_init, dtype=torch.float32)
        path = str(tmp_path / "ltxv.safetensors")
        comfy.utils.save_torch_file(random_state_dict(model, 1), path, metadata=metadata)
        return path
    return write


def test_save_checkpoint_keeps_the_metadata_the_model_was_detected_with(monkeypatch, tmp_path, ltxv_file):
    monkeypatch.setattr(comfy.model_management, "load_models_gpu", lambda *args, **kwargs: None)
    saved = str(tmp_path / "saved.safetensors")

    def save(file_metadata, metadata):
        comfy.sd.save_checkpoint(saved, comfy.sd.load_diffusion_model(ltxv_file(file_metadata)), metadata=metadata)
        return comfy.utils.load_torch_file(saved, return_metadata=True)[1], comfy.sd.load_diffusion_model(saved).model.diffusion_model

    metadata, model = save({"config": LTXV_CONFIG, "is_512": "1", "prompt": "old"}, {"prompt": "new"})
    assert metadata == {"config": LTXV_CONFIG, "is_512": "1", "prompt": "new"}
    assert model.causal_temporal_positioning

    metadata, model = save({"config": LTXV_CONFIG}, {"config": "{}"})
    assert metadata == {"config": "{}"}
    assert not model.causal_temporal_positioning

    # The saved file may hold another VAE than the one the config describes.
    metadata, model = save({"config": json.dumps({"transformer": {"causal_temporal_positioning": True}, "vae": {"version": 2}})}, None)
    assert metadata == {"config": LTXV_CONFIG}

    metadata, model = save(None, {"prompt": "new"})
    assert metadata == {"prompt": "new"}
    assert not model.causal_temporal_positioning


def test_save_checkpoint_keeps_the_metadata_of_the_vae(monkeypatch, tmp_path, ltxv_file):
    monkeypatch.setattr(comfy.model_management, "load_models_gpu", lambda *args, **kwargs: None)
    vae_config = {"dims": 3, "latent_channels": 128, "blocks": [["res_x", 1], ["compress_all", 1], ["res_x", 1]], "norm_layer": "pixel_norm", "patch_size": 4,
                  "latent_log_var": "uniform", "encoder_base_channels": 8, "decoder_base_channels": 8, "decode_timestep": 0.123}
    model = comfy.sd.load_diffusion_model(ltxv_file({"config": LTXV_CONFIG}))
    vae_sd = random_state_dict(comfy.ldm.lightricks.vae.causal_video_autoencoder.VideoVAE(config=vae_config), 1)
    vae = comfy.sd.VAE(sd=vae_sd, metadata={"config": json.dumps({"transformer": {"num_layers": 48}, "vae": vae_config})})
    saved = str(tmp_path / "saved.safetensors")

    comfy.sd.save_checkpoint(saved, model, vae=vae)
    metadata = comfy.utils.load_torch_file(saved, return_metadata=True)[1]
    assert json.loads(metadata["config"]) == {**json.loads(LTXV_CONFIG), "vae": vae_config}
    assert comfy.sd.load_checkpoint_guess_config(saved, output_clip=False)[2].first_stage_model.decode_timestep == 0.123

    vae.detection_metadata = {"config": "model: v1"}
    comfy.sd.save_checkpoint(saved, model, vae=vae)
    assert comfy.utils.load_torch_file(saved, return_metadata=True)[1] == {"config": LTXV_CONFIG}


def test_detection_accepts_a_config_that_is_not_json():
    sd = random_state_dict(sdxl_model().diffusion_model, 1)
    config = comfy.model_detection.model_config_from_unet(sd, "", use_base_if_no_match=True, metadata={"config": "model: v1"})
    assert config.detection_metadata == {}


def test_save_checkpoint_accepts_a_model_config_that_is_not_derived_from_base(monkeypatch, tmp_path):
    monkeypatch.setattr(comfy.model_management, "load_models_gpu", lambda *args, **kwargs: None)
    patcher = make_patcher()
    patcher.model.model_config = SimpleNamespace(unet_config={})  # custom node packs bring their own
    patcher.model.state_dict_for_saving = lambda unet_state_dict, **kwargs: unet_state_dict
    path = str(tmp_path / "saved.safetensors")
    comfy.sd.save_checkpoint(path, patcher, metadata={"prompt": "new"})
    assert comfy.utils.load_torch_file(path, return_metadata=True)[1] == {"prompt": "new"}


def test_checkpoint_loader_uses_metadata_of_diffusion_model_only_files(ltxv_file):
    path = ltxv_file({"config": LTXV_CONFIG})
    model, *_ = comfy.sd.load_checkpoint_guess_config(path)
    assert model.model.diffusion_model.causal_temporal_positioning
    assert model.model.model_config.unet_config == comfy.sd.load_diffusion_model(path).model.model_config.unet_config


@pytest.mark.parametrize("inplace_update", [False, True])
@pytest.mark.parametrize("fmt", ["float8_e4m3fn", "int8_tensorwise", None])
def test_patches_apply_to_quantized_embedding(fmt, inplace_update):
    g = torch.Generator().manual_seed(0)
    weight, other = torch.randn(32, 16, generator=g) * 0.1, torch.randn(32, 16, generator=g) * 0.1
    model = torch.nn.Module()
    model.emb = comfy.ops.mixed_precision_ops({}, torch.float32).Embedding(32, 16)
    model.load_state_dict({"emb.weight": weight} if fmt is None else quantize_sd({"emb": weight}, fmt))
    patcher = comfy.model_patcher.ModelPatcher(model, CPU, CPU, weight_inplace_update=inplace_update)
    before = patcher.model.emb(torch.arange(32)).detach().clone()

    merged = patcher.clone()
    merged.add_patches({"emb.weight": (other,)}, 0.5, 0.5)
    saved = merged.patch_weight_to_device("emb.weight", return_weight=True)
    assert isinstance(saved, QuantizedTensor) == (fmt is not None)
    assert (saved - (weight + other) / 2).abs().max() < 0.03

    merged.patch_model(CPU)
    assert isinstance(model.emb.weight, QuantizedTensor) == (fmt is not None)
    assert (model.emb(torch.arange(32)) - (weight + other) / 2).abs().max() < 0.03
    merged.unpatch_model(CPU)
    assert torch.equal(model.emb(torch.arange(32)), before)


@pytest.mark.parametrize("fmt", ["float8_e4m3fn", "float8_e5m2", "nvfp4"])
@pytest.mark.parametrize("seed", [0, 5])
def test_requantizing_an_all_zero_weight_gives_zeros(fmt, seed):
    weight = QuantizedTensor.from_float(torch.ones(16, 16), QUANT_ALGOS[fmt]["comfy_tensor_layout"], scale="recalculate")
    out = weight.requantize_from_float(torch.zeros(16, 16), scale="recalculate", stochastic_rounding=seed, inplace_ops=True)
    assert torch.equal(out.dequantize(), torch.zeros(16, 16))


def load_error(path):
    with pytest.raises(ValueError) as error:
        comfy.utils.load_torch_file(str(path))
    assert str(path) in str(error.value)
    return str(error.value)


def test_bad_safetensors_files_give_a_helpful_error(monkeypatch, tmp_path):
    monkeypatch.setattr(comfy.memory_management, "aimdo_enabled", False)
    path = tmp_path / "model.safetensors"
    comfy.utils.save_torch_file({"a": torch.zeros(64, 64)}, str(path))
    data = path.read_bytes()

    for content in (data[:1000], data[:20], b""):
        path.write_bytes(content)
        assert "corrupt/incomplete" in load_error(path)
    path.write_bytes(b"<!DOCTYPE html>" + b" " * 1000)
    assert "corrupt or invalid" in load_error(path)


@pytest.mark.parametrize("wording, hint", [
    ("MetadataIncompleteBuffer", "corrupt/incomplete"), ("incomplete metadata, file not fully covered", "corrupt/incomplete"),
    ("InvalidHeaderLength", "corrupt/incomplete"), ("HeaderTooLarge", "corrupt or invalid"), ("header too large", "corrupt or invalid"),
])
def test_safetensors_errors_of_old_and_new_versions_are_explained(monkeypatch, wording, hint):
    def safe_open(*args, **kwargs):
        raise safetensors.SafetensorError("Error while deserializing header: " + wording)

    monkeypatch.setattr(comfy.memory_management, "aimdo_enabled", False)
    monkeypatch.setattr(safetensors, "safe_open", safe_open)
    assert hint in load_error("model.safetensors")
