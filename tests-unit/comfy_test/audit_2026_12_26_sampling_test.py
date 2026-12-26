from types import SimpleNamespace

import pytest
import torch

from comfy.cli_args import args as cli_args

if not torch.cuda.is_available():
    cli_args.cpu = True

import comfy.conds  # noqa: E402
import comfy.context_windows as cw  # noqa: E402
import comfy.controlnet  # noqa: E402
import comfy.latent_formats  # noqa: E402
import comfy.model_base  # noqa: E402
import comfy.model_patcher  # noqa: E402
import comfy.model_sampling as ms  # noqa: E402
import comfy.nested_tensor  # noqa: E402
import comfy.samplers  # noqa: E402
import comfy.utils  # noqa: E402
from comfy_extras.nodes_apg import APG  # noqa: E402
from comfy_extras.nodes_custom_sampler import AddNoise, RandomNoise  # noqa: E402
from comfy_extras.nodes_perpneg import PerpNeg, perp_neg  # noqa: E402

CPU = torch.device("cpu")


def run_windows(cond, schedule="standard_static", fuse="flat", frames=20, length=8, overlap=2, stride=1, step=0, causal=True):
    """Run one cond over context windows of a video whose frame i holds the value i, return (window frames, reached frames) per window."""
    x = torch.arange(float(frames)).reshape(1, 1, -1, 1, 1).expand(1, 4, frames, 20, 6)
    conds = [{"model_conds": {}, "uuid": 0, **cond}]
    comfy.samplers.resolve_areas_and_cond_masks_multidim(conds, x.shape[2:], CPU)
    windows = []

    def calc_cond_batch(model, conds, x_in, timestep, model_options):
        reached = set()
        for c in conds[0]:
            p = comfy.samplers.get_area_and_mult(c, x_in, timestep)
            reached |= set(p.input_x[p.mult.expand_as(p.input_x) > 0].tolist())
        windows.append((set(x_in.unique().tolist()), reached))
        return [x_in.clone()]

    model = SimpleNamespace(latent_format=SimpleNamespace(temporal_downscale_ratio=4), memory_required=lambda *args, **kwargs: 1.0,
                            resize_cond_for_context_window=lambda *args, **kwargs: None)
    handler = cw.IndexListContextHandler(cw.get_matching_context_schedule(schedule), cw.get_matching_fuse_method(fuse),
                                         context_length=length, context_overlap=overlap, context_stride=stride, dim=2, causal_window_fix=causal)
    sigmas = torch.linspace(1, 0, 9)
    out = handler.execute(calc_cond_batch, model, [conds], x, sigmas[step:step + 1], {"transformer_options": {"sample_sigmas": sigmas}})[0]
    return x, out, windows


@pytest.mark.parametrize("schedule, stride, step", [("standard_static", 1, 0), ("standard_uniform", 2, 1), ("looped_uniform", 1, 1), ("looped_uniform", 2, 3)])
@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("start, length", [(0.0, 0.5), (0.5, 0.5), (0.1, 0.8)])
def test_video_area_follows_context_windows(schedule, stride, step, causal, start, length):
    area = set(range(round(start * 20), round((start + length) * 20)))
    _, _, windows = run_windows({"area": ("percentage", length, 1.0, 1.0, start, 0.0, 0.0)}, schedule, stride=stride, step=step, causal=causal)
    assert len(windows) > 1
    for frames, reached in windows:
        assert reached == frames & area


@pytest.mark.parametrize("bounds", [False, True])
@pytest.mark.parametrize("causal", [False, True])
def test_mask_per_frame_follows_context_windows(bounds, causal):
    mask = torch.zeros(20, 20, 6)
    mask[10:] = 1.0
    _, _, windows = run_windows({"mask": mask, "set_area_to_bounds": bounds}, causal=causal)
    for frames, reached in windows:
        assert reached == frames & set(range(10, 20))


def test_still_mask_with_latent_height_equal_to_frame_count():
    _, _, windows = run_windows({"mask": torch.ones(1, 20, 6)})
    for frames, reached in windows:
        assert reached == frames


@pytest.mark.parametrize("frames", [31, 45, 61])
def test_overlap_linear_with_short_last_batched_window(frames):
    x, out, _ = run_windows({"mask": torch.ones(1, 20, 6)}, "batched", "overlap-linear", frames=frames, length=21, overlap=7)
    assert torch.allclose(out, x)


class HintRecorder(torch.nn.Module):
    dtype = torch.float32
    unshuffle_amount = 16

    def __init__(self):
        super().__init__()
        self.hints = []

    def forward(self, x, hint=None, **kwargs):
        self.hints.append(x if hint is None else hint)
        return {"input": [self.hints[-1].clone()], "middle": [], "output": []}


def make_control(kind, images, size=64):
    hint = torch.arange(1.0, images + 1).reshape(-1, 1, 1, 1).expand(images, 3, size, size)
    model = HintRecorder()
    if kind == "t2i":
        control = comfy.controlnet.T2IAdapter(model, 3, 8, "nearest-exact", device=CPU)
    else:
        control = comfy.controlnet.ControlNet(model, load_device=CPU, extra_conds=[])
        control.model_sampling_current = SimpleNamespace(timestep=lambda t: t, calculate_input=lambda t, x: x)
    return control.set_cond_hint(hint), model


def get_control(control, batch, passes, size=8):
    return control.get_control(torch.zeros(batch, 4, size, size), torch.ones(batch), {"c_crossattn": torch.zeros(batch, 1, 1)}, passes, {})


@pytest.mark.parametrize("kind", ["controlnet", "t2i"])
@pytest.mark.parametrize("latents, images", [(1, 1), (1, 2), (1, 3), (1, 5), (2, 1), (2, 2), (2, 3), (2, 4), (3, 2), (3, 6)])
def test_every_cond_pass_gets_the_same_control_images(kind, latents, images):
    control, model = make_control(kind, images)
    for _ in range(2):
        get_control(control, latents * 2, 2)
    expected = [float(i % images + 1) for i in range(latents)] * 2
    assert model.hints[-1].expand(latents * 2, -1, -1, -1)[:, 0, 0, 0].tolist() == expected


@pytest.mark.parametrize("size, hint_size", [(8, 64), (9, 80)])
def test_t2i_adapter_runs_once_for_padded_hint(size, hint_size):
    control, model = make_control("t2i", 1, size * 8)
    outs = [get_control(control, 2, 2, size)["input"][0] for _ in range(3)]
    assert len(model.hints) == 1
    assert outs[0].shape[-2:] == (hint_size, hint_size)
    assert all(torch.equal(outs[0], o) for o in outs)
    get_control(control, 2, 2, size + 4)
    assert len(model.hints) == 2


@pytest.mark.parametrize("sampler", ["dpm_fast", "dpm_adaptive"])
def test_dpm_single_step_to_zero_denoises(sampler):
    noise = 0.7 + 14.0 * torch.randn(2, 4, 8, 8, generator=torch.manual_seed(0))
    steps = []
    out = comfy.samplers.ksampler(sampler).sampler_function(lambda x, sigma, **kwargs: torch.full_like(x, 0.7), noise, torch.tensor([14.0, 0.0]),
                                                            extra_args={}, callback=lambda d: steps.append(d["i"]), disable=True)
    assert torch.allclose(out, torch.full_like(out, 0.7), atol=1e-5)
    assert steps == [0]


@pytest.mark.parametrize("steps", [1001, 1500, 2000])
def test_simple_scheduler_has_no_repeats_above_stored_sigmas(steps):
    model_sampling = ms.ModelSamplingDiscrete()
    sigmas = comfy.samplers.simple_scheduler(model_sampling, steps)
    assert len(sigmas) == steps + 1
    assert (sigmas[:-1] > sigmas[1:]).all()
    assert sigmas[0] == model_sampling.sigma_max and sigmas[-2] == model_sampling.sigma_min and sigmas[-1] == 0


@pytest.mark.parametrize("steps", [1, 20, 999, 1000])
def test_simple_scheduler_unchanged_up_to_stored_sigmas(steps):
    stored = ms.ModelSamplingDiscrete().sigmas
    expected = [float(stored[-(1 + int(x * (1000 / steps)))]) for x in range(steps)] + [0.0]
    assert torch.equal(comfy.samplers.simple_scheduler(ms.ModelSamplingDiscrete(), steps), torch.FloatTensor(expected))


@pytest.mark.parametrize("cfg", [1.0, 4.0])
def test_perp_neg_model_patch_uses_the_negative_at_cfg_1(cfg, monkeypatch):
    gen = torch.Generator().manual_seed(0)
    pos, neg, empty = (torch.randn(1, 4, 8, 8, generator=gen) for _ in range(3))

    def calc_cond_batch(model, conds, x, timestep, model_options):
        return [torch.zeros_like(x) if c is None else c[0]["pred"] for c in conds]

    monkeypatch.setattr(comfy.samplers, "calc_cond_batch", calc_cond_batch)
    patcher = comfy.model_patcher.ModelPatcher(torch.nn.Linear(1, 1), CPU, CPU)
    m = PerpNeg.execute(patcher, [[None, {"pred": empty}]], 1.0).args[0]
    x = torch.randn(1, 4, 8, 8, generator=gen)
    out = comfy.samplers.sampling_function(SimpleNamespace(extra_conds=lambda **kwargs: {}), x, torch.ones(1), [{"pred": neg}], [{"pred": pos}], cfg, m.model_options)
    assert torch.allclose(out, perp_neg(x, pos, neg, empty, 1.0, cfg), atol=1e-5)


@pytest.mark.parametrize("region", [{}, {"area": (4, 4, 4, 0)}, {"mask": torch.nn.functional.pad(torch.ones(1, 8, 4), (0, 4)), "area": (8, 4, 0, 0)}])
def test_default_cond_with_area(region):
    patcher = SimpleNamespace(prepare_state=lambda *args: None, get_free_memory=lambda device: 1e9, apply_hooks=lambda hooks: {})
    model = SimpleNamespace(current_patcher=patcher, memory_required=lambda *args, **kwargs: 1.0,
                            apply_model=lambda x, t, value, transformer_options: torch.full_like(x, value))
    top = {"model_conds": {"value": comfy.conds.CONDConstant(1.0)}, "uuid": 0, "area": (4, 8, 0, 0)}
    default = {"model_conds": {"value": comfy.conds.CONDConstant(2.0)}, "uuid": 1, "default": True, **region}
    out = comfy.samplers._calc_cond_batch(model, [[top, default]], torch.zeros(1, 4, 8, 8), torch.ones(1), {})[0]
    assert (out[:, :, :3] == 1.0).all()
    assert (out[:, :, 4:, :4] == 2.0).all()
    assert (out[:, :, 4:, 4:] == (0.0 if region else 2.0)).all()


def test_apg_momentum_does_not_outlive_a_run():
    def step(m, size, sigma, seed):
        cond, uncond = torch.randn(2, 1, 4, size, size, generator=torch.Generator().manual_seed(seed)).unbind()
        args = {"conds_out": [cond, uncond], "conds": [object(), object()], "sigma": torch.tensor([sigma]), "cond_scale": 4.0}
        return m.model_options["sampler_pre_cfg_function"][-1](args)[0]

    patcher = comfy.model_patcher.ModelPatcher(torch.nn.Linear(1, 1), CPU, CPU)
    fresh = APG.execute(patcher, 1.0, 5.0, -0.5).args[0]
    used = APG.execute(patcher, 1.0, 5.0, -0.5).args[0]
    for sigma in (14.0, 10.0):
        step(used, 8, sigma, 0)
    used.clone().cleanup()  # the sampler does this at the end of a run, also when it was cancelled
    for i, sigma in enumerate((3.0, 1.0)):
        assert torch.equal(step(used, 12, sigma, i), step(fresh, 12, sigma, i))


def make_sampling(kind, base=ms.ModelSamplingDiscreteFlow, **settings):
    return type("ModelSampling", (base, kind), {})(SimpleNamespace(sampling_settings=settings))


def add_noise(model, sigmas, latent):
    patcher = SimpleNamespace(model=model, get_model_object=lambda name: getattr(model, name))
    return AddNoise.execute(patcher, RandomNoise.execute(3).args[0], torch.tensor(sigmas), {"samples": latent}).args[0]["samples"]


def sampler_start(model, sigma, noise, latent):
    """The state sampling starts from, as CFGGuider.sample builds it."""
    model.latent_shapes = None
    if latent.is_nested:
        latent, model.latent_shapes = comfy.utils.pack_latents(latent.unbind())
        noise, _ = comfy.utils.pack_latents(noise.unbind())
    return model.model_sampling.noise_scaling(torch.tensor(sigma), noise, model.process_latent_in(latent))


def make_model(model_sampling, cls=comfy.model_base.BaseModel, latent_format=comfy.latent_formats.Flux):
    model = cls.__new__(cls)
    torch.nn.Module.__init__(model)
    model.model_sampling, model.latent_format, model.latent_shapes = model_sampling, latent_format(), None
    return model


@pytest.mark.parametrize("kind, settings", [(ms.EPS, {}), (ms.CONST, {}), (ms.CONST, {"noise_scale": 0.5}), (ms.CONST_NOISY_LATENT, {"noise_scale": 0.5}), (ms.COSMOS_RFLOW, {})])
@pytest.mark.parametrize("sigmas", [[0.75, 0.3, 0.0], [0.2]])
def test_add_noise_matches_the_noise_of_the_sampler(kind, settings, sigmas):
    latent = torch.randn(2, 16, 8, 8, generator=torch.manual_seed(1))
    model = make_model(make_sampling(kind, **settings))
    noise = RandomNoise.execute(3).args[0].generate_noise({"samples": latent})
    expected = sampler_start(model, sigmas[0], noise, latent)

    noisy = add_noise(model, sigmas, latent)

    assert torch.allclose(sampler_start(model, sigmas[0], torch.zeros_like(latent), noisy), expected, atol=1e-5)
    if kind in (ms.EPS, ms.COSMOS_RFLOW):
        assert torch.equal(noisy, model.process_latent_out(expected))


def test_add_noise_keeps_noise_at_sigma_1_and_image_to_image_latents():
    latent = torch.randn(1, 16, 8, 8, generator=torch.manual_seed(1))
    model = make_model(make_sampling(ms.CONST))
    noise = RandomNoise.execute(3).args[0].generate_noise({"samples": latent})
    assert torch.equal(add_noise(model, [1.0, 0.5, 0.0], latent), model.process_latent_out(noise))
    model = make_model(make_sampling(ms.IMG_TO_IMG_FLOW))
    assert torch.allclose(add_noise(model, [0.75, 0.0], latent), latent, atol=1e-6)


@pytest.mark.parametrize("h3", [False, True])
def test_add_noise_on_audio_video_latents(h3):
    gen = torch.manual_seed(1)
    latent = comfy.nested_tensor.NestedTensor([torch.randn(1, 24, 3, 4, 6, generator=gen), torch.randn(1, 32, 2, 20, generator=gen)])
    if h3:
        model = make_model(make_sampling(ms.CONST, ms.ModelSamplingAV, shift=12.0, audio_shift=3.0), comfy.model_base.MiniMaxH3, comfy.latent_formats.MiniMaxH3AV)
    else:
        model = make_model(make_sampling(ms.CONST), latent_format=comfy.latent_formats.LTXAV)
    noise = RandomNoise.execute(3).args[0].generate_noise({"samples": latent})

    noisy = add_noise(model, [0.75, 0.3, 0.0], latent)

    assert [x.shape for x in noisy.unbind()] == [x.shape for x in latent.unbind()]
    zeros = comfy.nested_tensor.NestedTensor([torch.zeros_like(x) for x in latent.unbind()])
    assert torch.allclose(sampler_start(model, 0.75, zeros, noisy), sampler_start(model, 0.75, noise, latent), atol=1e-5)
