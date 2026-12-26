import logging
from types import SimpleNamespace

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from comfy.cli_args import args as cli_args

if not torch.cuda.is_available():
    cli_args.cpu = True

import comfy.ldm.trellis2.vae  # noqa: E402
import comfy.model_patcher  # noqa: E402
import comfy.model_prefetch  # noqa: E402
import comfy.nested_tensor  # noqa: E402
import comfy.sample  # noqa: E402
import comfy.supported_models  # noqa: E402
from comfy.ldm.wan.model_animate2 import PoseBranchCache  # noqa: E402
from comfy_extras import nodes_easycache as ne  # noqa: E402
from comfy_extras import nodes_trellis2  # noqa: E402
from comfy_extras.nodes_context_windows import ContextWindowsManualNode, WanContextWindowsManualNode  # noqa: E402
from comfy_extras.nodes_model_advanced import ModelSamplingSD3  # noqa: E402
from comfy_extras.nodes_slg import SkipLayerGuidanceDiT  # noqa: E402
from nodes import ConditioningCombine, ConditioningSetArea, ConditioningSetTimestepRange  # noqa: E402

CPU = torch.device("cpu")
WAN = dict(image_model="wan2.1", model_type="t2v", dim=48, ffn_dim=96, num_heads=2, num_layers=2, patch_size=(1, 2, 2), freq_dim=32,
           window_size=(-1, -1), qk_norm=True, cross_attn_norm=True, eps=1e-6, text_dim=32, in_dim=16, out_dim=16)
TRIPOSPLAT = dict(image_model="triposplat", q_token_length=64, model_channels=128, cond_channels=32, num_blocks=1, num_refiner_blocks=1)


def build(config, unet_config, scale):
    config = config(dict(unet_config))
    config.set_inference_dtype(torch.float32, None)
    model = config.get_model({}, "", device=CPU)
    gen = torch.Generator().manual_seed(0)
    for name, p in model.diffusion_model.named_parameters():
        p.data = torch.ones_like(p) if p.ndim < 2 and "norm" in name else torch.randn(p.shape, generator=gen) * scale
    return comfy.model_patcher.ModelPatcher(model, load_device=CPU, offload_device=CPU)


@pytest.fixture
def wan():
    return build(comfy.supported_models.WAN21_T2V, WAN, 0.08)


def cond(seed):
    return [[torch.randn(1, 5, 32, generator=torch.Generator().manual_seed(seed)), {}]]


def latent(frames=2, size=8):
    return torch.zeros(1, 16, frames, size, size)


def sample(patcher, samples, positive=None, negative=None, steps=12, sampler="euler"):
    noise = comfy.sample.prepare_noise(samples, 1)
    return comfy.sample.sample(patcher, noise, steps, 3.0, sampler, "simple", positive or cond(1), negative or cond(2), samples,
                               disable_pbar=True, seed=1)


def easy(patcher, threshold=0.3):
    return ne.EasyCacheNode.execute(patcher, threshold, 0.1, 0.95, False).result[0]


def lazy(patcher, threshold=0.3):
    return ne.LazyCacheNode.execute(patcher, threshold, 0.1, 0.95, False).result[0]


def forecast(patcher, threshold=0.3):
    return ne.ForecastCacheNode.execute(patcher, threshold, 0.1, 0.9, 2).result[0]


def windows(patcher, **kwargs):
    # 4 windows over 12 frames
    return ContextWindowsManualNode.execute(patcher, 5, 2, "standard_static", 1, False, "pyramid", 2, False, **kwargs).result[0]


def count_model_runs(patcher, fn):
    runs = []
    handle = patcher.model.diffusion_model.patch_embedding.register_forward_pre_hook(lambda *_: runs.append(1))
    try:
        return fn(), len(runs)
    finally:
        handle.remove()


def relative_error(a, b):
    return ((a - b).abs().mean() / b.abs().mean()).item()


@pytest.mark.parametrize("node", [easy, lazy])
def test_first_run_uses_the_patched_model_sampling(wan, node):
    # the shift patch is only applied to the model when the first run loads it
    patcher = node(ModelSamplingSD3().patch(wan, 1.0)[0])
    assert torch.equal(sample(patcher, latent()), sample(patcher, latent()))


@pytest.mark.parametrize("causal_window_fix", [True, False])
def test_easycache_skips_with_context_windows(wan, causal_window_fix):
    patcher = windows(wan, causal_window_fix=causal_window_fix)
    ref, runs = count_model_runs(wan, lambda: sample(patcher, latent(12)))
    out, cached_runs = count_model_runs(wan, lambda: sample(easy(patcher), latent(12)))
    assert runs == 4 * 12
    assert cached_runs % 4 == 0 and cached_runs <= runs * 3 // 4  # all windows of a step are skipped together
    assert relative_error(out, ref) < 0.1


def test_easycache_with_wan_context_window_defaults_keeps_few_diffs(wan, monkeypatch):
    held = []
    update_cache_diff = ne.EasyCacheHolder.update_cache_diff

    def spy(self, *args, **kwargs):
        update_cache_diff(self, *args, **kwargs)
        held.append(len(self.uuid_cache_diffs))

    monkeypatch.setattr(ne.EasyCacheHolder, "update_cache_diff", spy)
    # the uniform schedule moves its windows every step
    patcher = WanContextWindowsManualNode.execute(wan, 17, 4, "standard_uniform", 1, False, "pyramid", True).result[0]
    _, runs = count_model_runs(wan, lambda: sample(easy(patcher), latent(12)))
    windows_per_step = -(-runs // 12)
    assert max(held) <= 2 * 2 * (windows_per_step + 1)  # cond and uncond, two evaluations


@pytest.mark.parametrize("node", [easy, lazy])
def test_cache_restarts_with_every_sequential_window(wan, node):
    patcher = windows(wan, causal_window_fix=False, sequential_steps=3)
    ref = sample(patcher, latent(12))
    assert relative_error(sample(node(patcher), latent(12)), ref) < 0.3


def test_easycache_skips_with_area_conds(wan):
    area = ConditioningCombine().combine(cond(1), ConditioningSetArea().append(cond(3), 64, 64, 32, 32, 1.0)[0])[0]
    ref, runs = count_model_runs(wan, lambda: sample(wan, latent(1, 16), area))
    out, cached_runs = count_model_runs(wan, lambda: sample(easy(wan), latent(1, 16), area))
    assert cached_runs <= runs * 3 // 4
    assert relative_error(out, ref) < 0.1


def test_easycache_keeps_guidance_passes_apart(wan):
    patcher = SkipLayerGuidanceDiT.execute(wan, 3.0, 0.0, 1.0, double_layers="1", single_layers="").result[0]
    ref, runs = count_model_runs(wan, lambda: sample(patcher, latent(), steps=16))
    out, cached_runs = count_model_runs(wan, lambda: sample(easy(patcher), latent(), steps=16))
    assert cached_runs % 2 == 0 and cached_runs <= runs * 3 // 4  # the skip layer pass is skipped with the positive
    assert relative_error(out, ref) < 0.1


def run_holder(holder, xs):
    holder.start_t = 1e9
    computed = []
    for step, x in enumerate(xs):
        def model(x, *args):
            computed.append(step)
            return x * 0.5
        sigma = torch.tensor([1.0 - step / 20])
        if isinstance(holder, ne.LazyCacheHolder):
            ne.lazycache_predict_noise_wrapper(model, x, sigma, {"transformer_options": {"easycache": holder}})
        else:
            holder.begin_step()
            ne.easycache_forward_wrapper(model, x, sigma, None, None, {"easycache": holder, "sigmas": sigma, "uuids": ["cond"]})
    return computed


@pytest.mark.parametrize("holder", [ne.EasyCacheHolder, ne.LazyCacheHolder])
def test_latent_size_may_change_on_consecutive_steps(holder):
    xs = [torch.full((1, 4, 16, width), 1.0 - step / 50) for step, width in enumerate([16, 16, 24, 32, 32, 32, 32, 32])]
    assert run_holder(holder(0.5, 0.0, 1.0, 8, False, output_channels=4), xs) == [0, 1, 2, 3, 4]


def test_easycache_allocates_what_it_keeps_outside_the_memory_compiler_scope(monkeypatch):
    # the compiler needs an NVIDIA card, here everything not under pause_malloc_graph counts as allocated in its scope
    paused, scope, keep_alive = [], set(), []

    class Pause:
        def __enter__(self):
            paused.append(1)

        def __exit__(self, *args):
            paused.pop()

    class Allocations(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            out = func(*args, **(kwargs or {}))
            if isinstance(out, torch.Tensor) and storage(out) not in [storage(a) for a in args if isinstance(a, torch.Tensor)]:
                keep_alive.append(out)
                if not paused:
                    scope.add(storage(out))
            return out

    def storage(tensor):
        return tensor.untyped_storage().data_ptr()

    def model(x, *args):
        with comfy.model_prefetch.pause_malloc_graph():
            return [x[0] * 0.5, x[1] * 0.25]

    monkeypatch.setattr(comfy.model_prefetch, "pause_malloc_graph", Pause)
    holder = ne.EasyCacheHolder(0.5, 0.0, 1.0, 8, False, output_channels=4)
    holder.start_t = 1e9
    outputs = []
    for step in range(5):
        x = [torch.full((1, 4, 16, 16), 1.0 - step / 50), torch.full((1, 4, 16), 1.0 - step / 50)]
        sigma = torch.tensor([1.0 - step / 20])
        holder.begin_step()
        with Allocations():
            outputs += ne.easycache_forward_wrapper(model, x, sigma, None, None, {"easycache": holder, "sigmas": sigma, "uuids": ["cond"]})
    assert holder.total_steps_skipped > 0 and scope
    kept = [holder.x_prev_subsampled, holder.output_prev_subsampled, holder.output_prev_norm, holder.relative_transformation_rate,
            holder.cumulative_change_rate, *holder.uuid_cache_diffs.values(), *holder.uuid_cache_diffs_audio.values(), *outputs]
    assert not [t.shape for t in kept if storage(t) in scope]


@pytest.mark.parametrize("node", [easy, lazy])
def test_logged_speedup_counts_model_evaluations(wan, node, caplog):
    with caplog.at_level(logging.INFO):
        _, runs = count_model_runs(wan, lambda: sample(node(wan, 0.6), latent(), sampler="heun"))
    line = [r.getMessage() for r in caplog.records if "skipped" in r.getMessage()][-1]
    assert runs < 23
    assert line.endswith(f"skipped {23 - runs}/23 steps ({23 / runs:.2f}x speedup).")


@pytest.mark.parametrize("first, last", [(easy, lazy), (lazy, easy), (easy, easy)])
def test_last_cache_node_replaces_an_earlier_one(wan, first, last):
    assert torch.equal(sample(last(first(wan)), latent()), sample(last(wan), latent()))


def test_forecast_cache_follows_another_cond_when_the_first_one_ends(wan):
    set_range = ConditioningSetTimestepRange().set_range
    negative = ConditioningCombine().combine(set_range(cond(2), 0.0, 0.1)[0], set_range(cond(3), 0.1, 1.0)[0])[0]
    _, runs = count_model_runs(wan, lambda: sample(forecast(wan), latent(), steps=16))
    _, ranged_runs = count_model_runs(wan, lambda: sample(forecast(wan), latent(), negative=negative, steps=16))
    assert ranged_runs == runs < 12


@pytest.mark.parametrize("node", [easy, forecast])
def test_cache_nodes_run_triposplat(node):
    patcher = build(comfy.supported_models.TripoSplat, TRIPOSPLAT, 0.05)
    samples = comfy.nested_tensor.NestedTensor([torch.zeros(1, 64, 16), torch.zeros(1, 1, 5)])
    runs = []
    patcher.model.diffusion_model.input_layer.register_forward_pre_hook(lambda *_: runs.append(1))
    ref = sample(patcher, samples)
    assert len(runs) == 12
    out = sample(node(patcher, 1.0), samples)
    assert len(runs) - 12 <= 9
    for a, b in zip(out.unbind(), ref.unbind()):
        assert a.shape == b.shape and relative_error(a, b) < 0.2


def test_pose_branch_cache_selects_any_slot():
    cache = PoseBranchCache()
    keys = [torch.zeros(1, 4), torch.ones(1, 6), torch.full((1, 6), 2.0)]
    for key in keys:
        assert not cache.select(key)
    slots = list(cache.slots)
    assert cache.select(keys[1])
    assert cache.slot is slots[1]
    assert [id(s) for s in cache.slots] == [id(slots[i]) for i in (0, 2, 1)]


def test_trellis2_spatial2channel_keeps_batch_index_at_2048():
    coords = torch.tensor([[b, x, x, x] for b in range(8) for x in (0, 1024, 2047)], dtype=torch.int32)
    x = comfy.ldm.trellis2.vae.SparseTensor(torch.arange(24.0)[:, None], coords)
    out = comfy.ldm.trellis2.vae.SparseSpatial2Channel(2)(x)
    assert out.coords.dtype == torch.int32
    assert out.coords.tolist() == torch.cat([coords[:, :1], coords[:, 1:] // 2], dim=1).tolist()


def test_trellis2_nodes_name_the_missing_input():
    conditioning = [[torch.zeros(1, 4, 32), {}]]
    samples = {"samples": torch.zeros(1, 32, 2, 1), "coords": torch.zeros(2, 4), "coord_counts": torch.tensor([2]), "coord_resolution": 64}
    vae = SimpleNamespace(first_stage_model=SimpleNamespace(txt_enc=object()))
    image = torch.zeros(1, 64, 64, 3)
    with pytest.raises(ValueError, match="Pixal3D"):
        nodes_trellis2.Trellis2TextureGuide.execute(conditioning, conditioning, samples, None, vae, image, image, image, image[..., 0], 1, 0)
    with pytest.raises(ValueError, match="targets"):
        nodes_trellis2.SupraTexMaterialDecode.execute({"samples": torch.zeros(1, 64, 64, 64)}, None)
