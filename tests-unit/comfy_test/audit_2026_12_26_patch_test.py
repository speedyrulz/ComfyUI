import copy
import json
import logging
from types import SimpleNamespace
from unittest import mock

import pytest
import torch

from comfy.cli_args import args as cli_args

if not torch.cuda.is_available():
    cli_args.cpu = True

import comfy.hooks  # noqa: E402
import comfy.model_management  # noqa: E402
import comfy.model_patcher  # noqa: E402
import comfy.ops  # noqa: E402
import comfy.quant_ops  # noqa: E402
import comfy.sd  # noqa: E402
from comfy.ldm.flux.model import Flux  # noqa: E402
from comfy.quant_ops import QuantizedTensor  # noqa: E402
from comfy.weight_adapter import LoKrAdapter, LoRAAdapter, OFTAdapter  # noqa: E402
from comfy.weight_adapter.bypass import BypassInjectionManager  # noqa: E402
from comfy_extras.nodes_hooks import SetClipHooks  # noqa: E402

CPU = torch.device("cpu")


@pytest.fixture(autouse=True)
def _cpu_only(monkeypatch):
    monkeypatch.setattr(comfy.model_management, "get_torch_device", lambda: CPU)
    monkeypatch.setattr(comfy.model_management, "lora_compute_dtype", lambda device: torch.float32)


def _adapter(cls, seed=0, alpha=1.5, **shapes):
    g = torch.Generator().manual_seed(seed)
    return cls.load("m", {"m.{}".format(k): 0.5 * torch.randn(s, generator=g) for k, s in shapes.items()}, alpha, None, set())


def _merge(adapter, weight, strength=1.0):
    return adapter.calculate_weight(weight.detach().clone(), "m.weight", strength, 1.0, None, lambda a: a)


TUCKER = {"lokr_w1": (2, 2), "lokr_w2_a": (3, 4), "lokr_w2_b": (3, 3), "lokr_t2": (3, 3, 3, 3)}


def test_tucker_lokr_is_merged(caplog):
    adapter = _adapter(LoKrAdapter, **TUCKER)
    w1, _, alpha, _, _, w2_a, w2_b, t2, _ = adapter.weights
    weight = torch.randn(8, 6, 3, 3, generator=torch.Generator().manual_seed(1))

    w2 = torch.einsum("ijkl,ip,jr->prkl", t2, w2_a, w2_b).flatten(1)
    diff = alpha / 3 * torch.einsum("ab,pq->apbq", w1, w2).reshape(weight.shape)
    torch.testing.assert_close(_merge(adapter, weight), weight + diff)
    torch.testing.assert_close(adapter.to_train()(weight).detach(), weight + diff)
    assert not caplog.records


def _run_bypass(layer, adapter, x, strength):
    manager = BypassInjectionManager()
    manager.add_adapter("0.weight", adapter, strength=strength)
    injection = manager.create_injections(torch.nn.Sequential(layer))[0]
    injection.inject(None)
    try:
        return layer(x)
    finally:
        injection.eject(None)


@pytest.mark.parametrize("cls,shapes,layer,x_shape", [
    (OFTAdapter, {"oft_blocks": (2, 4, 4)}, torch.nn.Linear(6, 8, bias=False), (3, 6)),
    (OFTAdapter, {"oft_blocks": (2, 4, 4), "rescale": (8, 1, 1, 1)}, torch.nn.Conv2d(6, 8, 3, bias=False), (2, 6, 5, 5)),
    (LoKrAdapter, {"lokr_w1": (2, 2), "lokr_w2_a": (4, 3), "lokr_w2_b": (3, 9)}, torch.nn.Conv1d(6, 8, 3), (2, 6, 5)),
    (LoKrAdapter, {"lokr_w1": (2, 2), "lokr_w2_a": (4, 3), "lokr_w2_b": (3, 27)}, torch.nn.Conv2d(6, 8, 3, stride=2, padding=1), (2, 6, 7, 7)),
    (LoKrAdapter, {"lokr_w1": (2, 2), "lokr_w2_a": (4, 3), "lokr_w2_b": (3, 3)}, torch.nn.Conv2d(6, 8, 1), (2, 6, 5, 5)),
    (LoKrAdapter, TUCKER, torch.nn.Conv2d(6, 8, 3, stride=2, padding=1), (2, 6, 7, 7)),
], ids=["oft_linear", "oft_conv", "lokr_conv1d", "lokr_conv2d", "lokr_conv1x1", "lokr_tucker"])
def test_oft_and_split_lokr_bypass_match_merge(cls, shapes, layer, x_shape):
    adapter = _adapter(cls, **shapes)
    x = torch.randn(x_shape, generator=torch.Generator().manual_seed(2))
    merged = copy.deepcopy(layer)
    merged.weight.data = _merge(adapter, layer.weight, 0.5)
    expected = merged(x)
    assert (expected - layer(x)).abs().max() > 1e-2

    torch.testing.assert_close(_run_bypass(layer, adapter, x, 0.5), expected, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(_run_bypass(layer, adapter.to_train(), x, 0.5), expected, atol=1e-4, rtol=1e-4)


def _random_sd(model, seed=0, scale=0.05):
    g = torch.Generator().manual_seed(seed)
    return {k: scale * torch.randn(v.shape, generator=g) for k, v in model.state_dict().items()}


@pytest.fixture(scope="module")
def flux():
    model = Flux(image_model="flux", in_channels=16, out_channels=16, patch_size=2, vec_in_dim=768, context_in_dim=4096, hidden_size=128, txt_ids_dims=[],
                 mlp_ratio=4.0, num_heads=1, depth=1, depth_single_blocks=1, axes_dim=[16, 56, 56], theta=10000, qkv_bias=True, guidance_embed=False,
                 operations=comfy.ops.disable_weight_init, dtype=torch.float32)
    patcher = comfy.sd.load_diffusion_model_state_dict(_random_sd(model), model_options={"dtype": torch.float32})
    patcher.load_device = CPU  # this fixture is set up before _cpu_only, so with a GPU it would be the GPU
    return patcher


def _run_flux(patcher, channels=16):
    g = torch.Generator().manual_seed(1)
    x, context, y = torch.randn(1, channels, 8, 8, generator=g), torch.randn(1, 3, 4096, generator=g), torch.randn(1, 768, generator=g)
    patcher.patch_model(CPU)
    try:
        return patcher.model.diffusion_model(x, torch.tensor([0.5]), context, y).detach()
    finally:
        patcher.unpatch_model(CPU)


def _lora_pair(name, out_dim, in_dim, seed):
    g = torch.Generator().manual_seed(seed)
    return {name + ".lora_A.weight": 0.1 * torch.randn(4, in_dim, generator=g), name + ".lora_B.weight": 0.1 * torch.randn(out_dim, 4, generator=g)}


def _compare_with_bypass(patcher, lora, caplog, channels=16):
    normal = _run_flux(comfy.sd.load_lora_for_models(patcher, None, lora, 0.8, 0.0)[0], channels)
    caplog.clear()
    bypass = _run_flux(comfy.sd.load_bypass_lora_for_models(patcher, None, lora, 0.8, 0.0)[0], channels)
    torch.testing.assert_close(bypass, normal, atol=1e-4, rtol=1e-4)
    assert not [r for r in caplog.records if r.levelno >= logging.WARNING]
    return normal


def test_bypass_lora_applies_slices_of_fused_weights(flux, caplog):
    lora = {}
    for i, name in enumerate(("attn.to_q", "attn.to_k", "attn.to_v", "attn.to_out.0")):
        lora.update(_lora_pair("transformer.transformer_blocks.0." + name, 128, 128, i))
    assert (_compare_with_bypass(flux, lora, caplog) - _run_flux(flux)).abs().max() > 1e-2


def test_bypass_lora_applies_control_lora(flux, caplog):
    lora = _lora_pair("diffusion_model.img_in", 128, 128, 0)
    lora["diffusion_model.img_in.reshape_weight"] = torch.tensor([128, 128])
    _compare_with_bypass(flux, lora, caplog, channels=32)


def test_bypass_lora_applies_dora_magnitude(flux, caplog):
    name = "diffusion_model.double_blocks.0.img_mlp.0"
    lora = _lora_pair(name, 512, 128, 0)
    plain = _run_flux(comfy.sd.load_lora_for_models(flux, None, lora, 0.8, 0.0)[0])
    lora[name + ".dora_scale"] = torch.linspace(1.0, 4.0, 512)[:, None]
    assert (_compare_with_bypass(flux, lora, caplog) - plain).abs().max() > 1e-2


def _wan_like_patcher():
    layer = torch.nn.Module()
    layer.cross_attn = torch.nn.Module()
    layer.cross_attn.k = torch.nn.Linear(6, 8, bias=False)
    model = torch.nn.Module()
    model.diffusion_model = torch.nn.Module()
    model.diffusion_model.blocks = torch.nn.ModuleList([layer])
    model.model_config = SimpleNamespace(unet_config={})
    return comfy.model_patcher.ModelPatcher(model, CPU, CPU), layer.cross_attn.k


def test_hook_lora_converts_the_format_like_load_lora():
    patcher, layer = _wan_like_patcher()
    before = layer.weight.detach().clone()
    up, down = torch.ones(8, 1), torch.full((1, 6), 0.5)
    lora = {"lora_unet__blocks_0_cross_attn_k.lora_up.weight": up, "lora_unet__blocks_0_cross_attn_k.lora_down.weight": down}  # Wan Fun

    group = comfy.hooks.create_hook_lora(lora, 1.0, 0.0)
    patcher.register_all_hook_patches(group, comfy.hooks.create_target_dict(comfy.hooks.EnumWeightTarget.Model))
    patcher.patch_hooks(group)
    torch.testing.assert_close(layer.weight.detach(), before + up @ down)
    patcher.patch_hooks(None)
    assert torch.equal(layer.weight, before)

    hooked, _, group = comfy.hooks.load_hook_lora_for_models(patcher, None, lora, 1.0, 0.0)
    assert list(hooked.get_combined_hook_patches(group)) == ["diffusion_model.blocks.0.cross_attn.k.weight"]


@pytest.mark.parametrize("quant_format", ["float8_e4m3fn", "int8_tensorwise", "nvfp4"])
def test_hook_lora_on_quantized_weight(quant_format):
    g = torch.Generator().manual_seed(0)
    layer = comfy.ops.mixed_precision_ops({}, torch.float32).Linear(32, 32, bias=False)
    weight = QuantizedTensor.from_float(0.05 * torch.randn(32, 32, generator=g), comfy.quant_ops.QUANT_ALGOS[quant_format]["comfy_tensor_layout"], scale="recalculate")
    sd = weight.state_dict("weight")
    sd["comfy_quant"] = torch.tensor(list(json.dumps({"format": quant_format}).encode()), dtype=torch.uint8)
    layer.load_state_dict(sd)
    before = {k: v.clone() for k, v in layer.state_dict().items()}

    model = torch.nn.Module()
    model.layer = layer
    patch = {"layer.weight": ("diff", (torch.randn(32, 32, generator=g),))}
    patcher = comfy.model_patcher.ModelPatcher(model, CPU, CPU)
    merged = patcher.clone()
    merged.add_patches(patch)
    expected = merged.patch_weight_to_device("layer.weight", return_weight=True).dequantize()

    group = comfy.hooks.create_hook_lora({}, 1.0, 0.0)
    patcher.add_hook_patches(group.hooks[0], patch)
    for _ in range(2):  # the second round takes the weight from the hook cache
        patcher.patch_hooks(group)
        assert torch.equal(layer.weight.dequantize(), expected)
        patcher.patch_hooks(None)
        assert all(torch.equal(v, before[k]) for k, v in layer.state_dict().items())
    assert patcher.cached_hook_patches


class _RawParamModel(torch.nn.Module):
    """Like a DiT: raw parameters next to layers (scale_shift_table, modulation), a leaf module without cast weights and a buffer."""
    def __init__(self):
        super().__init__()
        g = torch.Generator().manual_seed(0)
        self.table = torch.nn.Parameter(torch.randn(2, 8, generator=g), requires_grad=False)
        self.register_buffer("pos", torch.arange(8))
        self.head = torch.nn.Module()
        self.head.modulation = torch.nn.Parameter(torch.randn(1, 8, generator=g), requires_grad=False)
        self.head.proj = comfy.ops.disable_weight_init.Linear(8, 8, bias=False)
        self.head.proj.weight = torch.nn.Parameter(torch.randn(8, 8, generator=g), requires_grad=False)
        self.gamma = torch.nn.Module()
        self.gamma.weight = torch.nn.Parameter(torch.randn(8, generator=g), requires_grad=False)

    def forward(self, x):
        return self.head.proj(x + self.table.sum(0) + self.head.modulation) * self.gamma.weight


RAW_KEYS = ("table", "head.modulation", "head.proj.weight", "gamma.weight")


def _raw_param_patcher():
    model = _RawParamModel()
    original = {k: v.clone() for k, v in model.state_dict().items()}
    other = {k: v + 1 for k, v in original.items()}
    return comfy.model_patcher.ModelPatcher(model, CPU, CPU), original, other


def _merge_ratio(patcher, other, ratio):
    merged = patcher.clone()
    merged.add_patches({k: (v,) for k, v in other.items()}, 1.0 - ratio, ratio)
    return merged


def _expected(original, other, ratio, x):
    w = {k: ratio * original[k] + (1.0 - ratio) * other[k] for k in RAW_KEYS}
    return w, ((x + w["table"].sum(0) + w["head.modulation"]) @ w["head.proj.weight"].T) * w["gamma.weight"]


def _assert_merged(patcher, original, other, ratio):
    x = torch.randn(3, 8, generator=torch.Generator().manual_seed(1))
    weights, out = _expected(original, other, ratio, x)
    torch.testing.assert_close(patcher.model(x), out)
    for k in ("table", "head.modulation", "gamma.weight"):
        torch.testing.assert_close(patcher.model.state_dict()[k], weights[k])
    assert "pos" in dict(patcher.model.named_buffers()) and torch.equal(patcher.model.pos, original["pos"])


def test_raw_parameters_are_patched_on_full_load():
    patcher, original, other = _raw_param_patcher()
    merged = _merge_ratio(patcher, other, 0.25)
    merged.partially_load(CPU, extra_memory=1e30)
    _assert_merged(merged, original, other, 0.25)
    assert merged.loaded_size() == merged.model_size()

    # a clone with other patches restores and patches again, the unpatched model goes back to its weights
    second = _merge_ratio(patcher, other, 0.5)
    second.partially_load(CPU, extra_memory=1e30)
    _assert_merged(second, original, other, 0.5)
    second.partially_load(CPU, extra_memory=1e30)
    _assert_merged(second, original, other, 0.5)
    patcher.partially_load(CPU, extra_memory=1e30)
    assert all(torch.equal(v, original[k]) for k, v in patcher.model.state_dict().items())
    patcher.detach()


def test_raw_parameters_are_patched_once_on_partial_load():
    patcher, original, other = _raw_param_patcher()
    merged = _merge_ratio(patcher, other, 0.25)
    merged.partially_load(CPU, extra_memory=1)  # nothing fits
    assert merged.model.model_lowvram and merged.loaded_size() == 0
    _assert_merged(merged, original, other, 0.25)
    merged.load(CPU, lowvram_model_memory=900)  # gamma fits now, proj doesn't
    assert merged.loaded_size() == original["gamma.weight"].nbytes
    _assert_merged(merged, original, other, 0.25)
    merged.partially_load(CPU, extra_memory=1e30)
    _assert_merged(merged, original, other, 0.25)
    merged.partially_load(CPU, extra_memory=-1)  # partially_unload
    assert hasattr(merged.model.head.proj, "prev_comfy_cast_weights")
    _assert_merged(merged, original, other, 0.25)
    merged.detach()
    assert not merged.backup and merged.loaded_size() == 0
    assert all(torch.equal(v, original[k]) for k, v in merged.model.state_dict().items())


def test_resized_weight_is_patched_once_when_more_memory_is_free():
    patcher, original, _ = _raw_param_patcher()
    patched = patcher.clone()
    diff = torch.ones(8, 10)
    patched.add_patches({"head.proj.weight": ("diff", (diff, {"pad_weight": True}))})
    expected = torch.nn.functional.pad(original["head.proj.weight"], (0, 2)) + diff
    for extra_memory in (1, 1e30):
        patched.partially_load(CPU, extra_memory=extra_memory)
        torch.testing.assert_close(patched.model.head.proj.weight.detach(), expected)
    patched.detach()
    assert torch.equal(patched.model.head.proj.weight, original["head.proj.weight"])


def test_hook_on_top_of_a_patched_raw_parameter():
    patcher, original, other = _raw_param_patcher()
    merged = _merge_ratio(patcher, other, 0.25)
    group = comfy.hooks.create_hook_lora({}, 1.0, 0.0)
    merged.add_hook_patches(group.hooks[0], {"head.modulation": (torch.ones(1, 8),)})
    merged.partially_load(CPU, extra_memory=1e30)
    base = merged.model.head.modulation.detach().clone()
    for _ in range(2):
        merged.patch_hooks(group)
        torch.testing.assert_close(merged.model.head.modulation.detach(), base + 1)
        merged.patch_hooks(None)
        _assert_merged(merged, original, other, 0.25)
    merged.detach()
    assert all(torch.equal(v, original[k]) for k, v in merged.model.state_dict().items())


@pytest.fixture
def dynamic_patcher(monkeypatch):
    monkeypatch.setattr(comfy.model_patcher.comfy_aimdo.host_buffer, "HostBuffer", mock.MagicMock())

    def create(model, load_model):
        # CPU construction reroutes to ModelPatcher, so build the dynamic patcher directly.
        patcher = object.__new__(comfy.model_patcher.ModelPatcherDynamic)
        patcher.__init__(model, CPU, CPU)
        patcher.cached_patcher_init = (lambda disable_dynamic=False: comfy.model_patcher.ModelPatcher(load_model(), CPU, CPU), ())
        return patcher
    return create


def test_clip_hooks_patch_the_model_that_encodes(dynamic_patcher):
    def text_encoder():
        model = torch.nn.Module()
        model.layer = torch.nn.Linear(4, 4, bias=False)
        torch.nn.init.ones_(model.layer.weight)
        return model

    clip = comfy.sd.CLIP(no_init=True)
    clip.cond_stage_model = text_encoder()
    clip.patcher = dynamic_patcher(clip.cond_stage_model, text_encoder)
    clip.patcher.is_clip = True
    clip.tokenizer = clip.layer_idx = clip.apply_hooks_to_conds = None
    clip.tokenizer_metadata, clip.tokenizer_options, clip.use_clip_schedule = {}, {}, False
    assert clip.clone().cond_stage_model is clip.cond_stage_model

    lora = {"text_encoders.layer.diff": torch.full((4, 4), 2.0)}
    hooked, = SetClipHooks().apply_hooks(clip, False, True, comfy.hooks.create_hook_lora(lora, 0.0, 1.0))
    assert not hooked.patcher.is_dynamic()
    hooked.patcher.partially_load(CPU, extra_memory=1e30)
    assert torch.equal(hooked.cond_stage_model.layer.weight, torch.full((4, 4), 3.0))
    assert torch.equal(clip.cond_stage_model.layer.weight, torch.ones(4, 4))


@pytest.mark.parametrize("kind", ["disable_dynamic", "multigpu"])
def test_bypass_lora_follows_a_clone_with_its_own_model(kind, dynamic_patcher, monkeypatch):
    model = torch.nn.Sequential(torch.nn.Linear(6, 4))
    if kind == "multigpu":
        patcher = comfy.model_patcher.ModelPatcher(model, CPU, CPU)
        patcher.cached_patcher_init = (lambda: comfy.model_patcher.ModelPatcher(copy.deepcopy(model), CPU, CPU), ())
    else:  # torch.compile and weight hooks
        patcher = dynamic_patcher(model, lambda: copy.deepcopy(model))

    x = torch.randn(3, 6, generator=torch.Generator().manual_seed(1))
    base = model(x).detach()
    up, down = torch.ones(4, 1), torch.full((1, 6), 0.5)
    manager = BypassInjectionManager()
    manager.add_adapter("0.weight", LoRAAdapter(set(), (up, down, 1.0, None, None, None)), strength=1.0)
    patcher.set_injections("bypass_lora", manager.create_injections(model))

    clone = patcher.clone(disable_dynamic=True) if kind == "disable_dynamic" else patcher.deepclone_multigpu(new_load_device=CPU)
    assert clone.model is not model
    # the adapter belongs on the device of the patcher, which can differ from the main one
    monkeypatch.setattr(comfy.model_management, "get_torch_device", lambda: torch.device("meta"))
    for p in (clone, patcher, clone):
        p.inject_model()
        torch.testing.assert_close(p.model(x).detach(), base + x @ (up @ down).T)
        p.eject_model()
        assert torch.equal(p.model(x), base)
    assert manager.get_hook_count() == 1


def test_bypass_injections_can_be_created_for_a_part_of_the_model():
    model = torch.nn.ModuleDict({"diffusion_model": torch.nn.Sequential(torch.nn.Linear(6, 4))})
    patcher = comfy.model_patcher.ModelPatcher(model, CPU, CPU)
    x = torch.randn(3, 6, generator=torch.Generator().manual_seed(1))
    base = model["diffusion_model"](x).detach()
    manager = BypassInjectionManager()
    manager.add_adapter("0.weight", LoRAAdapter(set(), (torch.ones(4, 1), torch.ones(1, 6), 1.0, None, None, None)), strength=1.0)
    patcher.set_injections("bypass_lora", manager.create_injections(model["diffusion_model"]))
    patcher.inject_model()
    torch.testing.assert_close(model["diffusion_model"](x).detach(), base + x.sum(1, keepdim=True))
    patcher.eject_model()
    assert torch.equal(model["diffusion_model"](x), base)


@pytest.mark.parametrize("load_modules", [None, "head"])
def test_raw_parameters_are_patched_with_dynamic_vram(dynamic_patcher, load_modules, monkeypatch):
    # clones stay dynamic on the CPU as well
    monkeypatch.setattr(comfy.model_patcher.ModelPatcherDynamic, "__new__", staticmethod(lambda cls, *args, **kwargs: object.__new__(cls)))
    static, original, other = _raw_param_patcher()
    model = static.model
    if load_modules is not None:
        model.get_dynamic_vram__modules = lambda: [model.head]
    patcher = dynamic_patcher(model, None)
    merged = _merge_ratio(patcher, other, 0.25)
    assert merged.is_dynamic()
    for _ in range(2):  # patches start from the original weights on every load
        merged.partially_load(CPU)
        if load_modules is None:
            _assert_merged(merged, original, other, 0.25)
        else:
            torch.testing.assert_close(model.head.modulation.detach(), 0.25 * original["head.modulation"] + 0.75 * other["head.modulation"])
            assert torch.equal(model.table, original["table"])
    assert merged.loaded_size() == sum(v.nbytes for k, v in original.items() if load_modules is None or k.startswith("head"))

    second = _merge_ratio(patcher, other, 0.5)
    second.partially_load(CPU)
    torch.testing.assert_close(model.head.modulation.detach(), 0.5 * original["head.modulation"] + 0.5 * other["head.modulation"])
    patcher.partially_load(CPU)
    assert all(torch.equal(v, original[k]) for k, v in model.state_dict().items())
    merged.partially_load(CPU)
    merged.restore_loaded_backups()
    assert merged.loaded_size() == 0
    assert all(torch.equal(v, original[k]) for k, v in model.state_dict().items())
