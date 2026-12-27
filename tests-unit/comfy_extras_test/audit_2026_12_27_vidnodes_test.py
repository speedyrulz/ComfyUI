import math
from types import SimpleNamespace

import pytest
import torch

from comfy.cli_args import args as cli_args

if not torch.cuda.is_available():
    cli_args.cpu = True

import comfy.conds  # noqa: E402
import comfy.context_windows as cw  # noqa: E402
import comfy.model_base  # noqa: E402
import comfy.model_management  # noqa: E402
import comfy.model_patcher  # noqa: E402
import comfy.patcher_extension  # noqa: E402
import comfy.sample  # noqa: E402
import comfy.supported_models  # noqa: E402
import comfy.utils  # noqa: E402
from comfy_extras import nodes_cosmos, nodes_hunyuan, nodes_lt, nodes_lt_keyframes, nodes_minimax_h3, nodes_model_patch, nodes_train, nodes_wan  # noqa: E402
from comfy_extras.nodes_context_windows import ContextWindowsManualNode  # noqa: E402

CPU = torch.device("cpu")
WAN = dict(image_model="wan2.1", model_type="t2v", dim=48, ffn_dim=96, num_heads=2, num_layers=1, patch_size=(1, 2, 2), freq_dim=32,
           window_size=(-1, -1), qk_norm=True, cross_attn_norm=True, eps=1e-6, text_dim=32, in_dim=16, out_dim=16)


class MeanVAE:
    """Frame arithmetic of a causal video VAE, a latent frame is the mean of the frames it covers."""
    def __init__(self, channels=16, spatial=8, temporal=4):
        self.channels, self.spatial, self.temporal = channels, spatial, temporal
        self.downscale_index_formula = (temporal, spatial, spatial)

    def spacial_compression_encode(self):
        return self.spatial

    def temporal_compression_decode(self):
        return self.temporal

    def encode(self, pixels):
        x = torch.nn.functional.avg_pool2d(pixels.movedim(-1, 1), self.spatial).mean(dim=1)
        chunks = [x[:1]] + [x[i:i + self.temporal] for i in range(1, len(x) - self.temporal + 1, self.temporal)]
        return torch.stack([c.mean(dim=0) for c in chunks])[None, None].repeat(1, self.channels, 1, 1, 1)


def cond(seed=0, **extra):
    return [[torch.randn(1, 5, 32, generator=torch.Generator().manual_seed(seed)), extra]]


def tiny_wan():
    config = comfy.supported_models.WAN21_T2V(dict(WAN))
    config.set_inference_dtype(torch.float32, None)
    model = config.get_model({}, "", device=CPU)
    gen = torch.Generator().manual_seed(0)
    for name, p in model.diffusion_model.named_parameters():
        p.data = torch.ones_like(p) if p.ndim < 2 and "norm" in name else torch.randn(p.shape, generator=gen) * 0.05
    return comfy.model_patcher.ModelPatcher(model, load_device=CPU, offload_device=CPU)


def test_humo_silence_has_the_frames_of_encoded_audio():
    audio = {"encoded_audio_all_layers": [torch.rand(1, 50, 1280)] * 33, "audio_samples": 640 * 25}
    shapes = [nodes_wan.WanHuMoImageToVideo.execute(cond(), cond(), MeanVAE(), 64, 48, 17, 1, audio_encoder_output=a).args[0][0][1]["audio_embed"].shape
              for a in (None, audio)]
    assert shapes[0] == shapes[1] == (1, 5, 8, 5, 1280)


@pytest.mark.parametrize("shape", [(4, 8, 8), (13, 16, 24), (31, 34, 60), (16, 68, 120), (31, 68, 120)])
def test_ltxv_scheduler_stretch_matches_exact_sigmas(shape):
    latent = {"samples": torch.zeros(1, 1, 1, 1, 1).expand(1, 1, *shape)}
    sigmas = nodes_lt.LTXVScheduler.execute(20, 2.05, 0.95, True, 0.1, latent).args[0]
    shift = math.prod(shape) * (2.05 - 0.95) / 3072 + 0.95 - (2.05 - 0.95) / 3
    complement = [(20 / (20 - i) - 1) / (1 + (20 / (20 - i) - 1) * math.exp(-shift)) for i in range(20)]
    expected = torch.tensor([1 - c / complement[-1] * 0.9 for c in complement] + [0.0])
    assert torch.allclose(sigmas, expected, atol=1e-5)


def test_hunyuan_sr_start_image_mask_keeps_low_quality_latent():
    latent = {"samples": torch.full((1, 32, 5, 4, 4), 0.25)}
    out = nodes_hunyuan.HunyuanVideo15SuperResolution.execute(cond(), cond(), latent, 0.7, vae=MeanVAE(32, 16), start_image=torch.rand(1, 64, 64, 3)).args
    concat = out[0][0][1]["concat_latent_image"]
    assert concat[0, 32, :, 0, 0].tolist() == [1, 0, 0, 0, 0]
    assert torch.equal(concat[:, 33:65], latent["samples"])


@pytest.mark.parametrize("length, motion", [(17, 0), (17, 5), (20, 0)])
def test_animate_character_mask_frames_line_up_with_latent_frames(length, motion):
    mask = torch.arange(1.0, length + 1).view(-1, 1, 1).expand(-1, 32, 32)  # the value is the frame number
    out = nodes_wan.WanAnimateToVideo.execute(cond(), cond(), MeanVAE(), 32, 32, length, 1, 5, 0, background_video=torch.rand(length, 32, 32, 3),
                                              character_mask=mask, continue_motion=torch.rand(motion, 32, 32, 3) if motion else None).args
    slots = out[0][0][1]["concat_mask"][0, :, 1:, 0, 0].T.tolist()
    expected = [[1] * 4] + [list(range(i, i + 4)) for i in range(2, 18, 4)]
    if motion:
        expected[:2] = [[0] * 4] * 2
    assert slots == expected


@pytest.mark.parametrize("frames", [80, 116, 120, 240])
def test_track_rows_match_video_length(frames):
    tracks = torch.zeros(121, 1, 1, 3)
    tracks[:, 0, 0, 0] = torch.arange(121)
    rows = nodes_wan.process_tracks(tracks.numpy(), (2, 2), frames)[:, 0, 1] + 1  # back to the row number
    assert rows.shape[0] == frames + 1
    assert rows[0] == 0 and rows[1] == 1 and rows[-1] == 120


def test_s2v_extend_pads_audio_that_ends_inside_the_chunk():
    audio = {"encoded_audio_all_layers": [torch.ones(1, 100, 32)] * 25}  # 2 seconds
    video = {"samples": torch.zeros(1, 16, 7, 4, 4)}
    out = nodes_wan.WanSoundImageToVideoExtend.execute(cond(), cond(), MeanVAE(), 17, video, audio_encoder_output=audio).args
    embed = out[0][0][1]["audio_embed"]
    assert embed.shape == (1, 25, 32, 20)
    assert embed[0, 0, 0, :4].all() and not embed[..., -4:].any()


@pytest.mark.parametrize("total", [13, 25])
@pytest.mark.parametrize("anchor", [None, 3])
def test_s2v_context_window_gets_its_own_audio(total, anchor):
    audio = torch.arange(total * 4.0).expand(1, 25, 8, -1)
    window = cw.IndexListContextWindow([4, 5, 6], dim=2, total_frames=total)
    if anchor is not None:
        window.causal_anchor_index = anchor
    model = object.__new__(comfy.model_base.WAN22_S2V)
    out = model.resize_cond_for_context_window("audio_embed", comfy.conds.CONDRegular(audio), window, torch.zeros(1, 16, total, 4, 4), CPU)
    assert out.cond.shape[:3] == (1, 25, 8)
    assert out.cond[0, 0, 0].tolist() == list(range(16 if anchor is None else 12, 28))


@pytest.mark.parametrize("anchor, appended, expected", [(None, 0, [4, 5, 6]), (3, 0, [3, 4, 5, 6]), (3, 1, [3, 4, 5, 6, 9])])
def test_uni3c_window_sees_its_part_of_the_render_video(anchor, appended, expected):
    video = torch.linspace(0, 1, 37).view(-1, 1, 1, 1).expand(-1, 32, 32, 3)
    patch = nodes_model_patch.WanUni3CCnetPatch(None, video, MeanVAE(), SimpleNamespace(process_in=lambda x: x), 1.0, 1.0, 0.0)
    window = cw.IndexListContextWindow([4, 5, 6], dim=2, total_frames=9)
    if anchor is not None:
        window.causal_anchor_index = anchor
    out = patch.build_controlnet_input(torch.zeros(1, 16, len(expected), 4, 4), torch.float32, 1, window)
    full = MeanVAE().encode(video)
    assert torch.equal(out[0, 20, :, 0, 0], full[0, 0, expected, 0, 0])


def test_h3_fun_control_window_sees_its_part_of_the_control_video():
    class H3VAE:
        def spacial_compression_encode(self):
            return 16

        def encode(self, pixels):
            count = (pixels.shape[0] - 5) // 17 * 5 + 2
            return pixels[torch.linspace(0, pixels.shape[0] - 1, count).long()].mean(dim=(1, 2, 3)).view(1, 1, -1, 1, 1).expand(1, 4, -1, 2, 2)

    seen = []

    def init_stream(stream, control, layout, t_emb):
        seen.append(control)
        return stream

    model = SimpleNamespace(injection_layers=[0], init_stream=init_stream, step=lambda i, stream, *args, **kwargs: (stream, torch.zeros(2, 4)))
    video = torch.linspace(0, 1, 73).view(-1, 1, 1, 1).expand(-1, 32, 32, 3)
    patch = nodes_minimax_h3.MiniMaxH3FunControlPatch(SimpleNamespace(model=model), H3VAE(), video, None, None, 1.0, 1.0, 0.0)
    layout = SimpleNamespace(audio_pos=torch.zeros(2, dtype=torch.bool))
    full = H3VAE().encode(video)

    def run(x, transformer_options):
        def blocks(*args, **kwargs):
            img = torch.zeros(2, 4)
            block_args = {"img": img, "layout": layout, "t_emb": None, "mod_segments": None, "rope_freqs": None, "transformer_options": transformer_options}
            patch.before_block(0, block_args)
            patch.after_block(0, block_args, {"img": img})
        patch.diffusion_model_wrapper(blocks, [x], torch.tensor([500.0]), None, transformer_options)
        return seen.pop()

    for start in (0, 10):
        window = cw.IndexListContextWindow(list(range(start, start + 12)), dim=2, total_frames=22)
        control = run(torch.zeros(1, 4, 12, 2, 2), {"sigmas": torch.tensor([0.5]), "context_window": window})
        assert torch.allclose(control, full[:, :, start:start + 12])
    assert torch.allclose(run(torch.zeros(1, 4, 22, 2, 2), {"sigmas": torch.tensor([0.5])}), full)


def test_sequential_context_windows_tell_the_model_which_window_runs():
    model = tiny_wan()
    seen = []

    def record(executor, x, timestep, context, clip_fea, time_dim_concat, transformer_options, **kwargs):
        seen.append((x.shape[2], transformer_options["context_window"].index_list[0]))
        return executor(x, timestep, context, clip_fea, time_dim_concat, transformer_options, **kwargs)

    model.add_wrapper(comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL, record)
    model = ContextWindowsManualNode.execute(model, 4, 1, "standard_static", 1, False, "pyramid", 2, False, causal_window_fix=False, sequential_steps=1).args[0]
    samples = torch.zeros(1, 16, 7, 4, 4)
    comfy.sample.sample(model, comfy.sample.prepare_noise(samples, 1), 2, 1.0, "euler", "simple", cond(1), cond(2), samples, disable_pbar=True, seed=1)
    assert seen == [(4, 0), (4, 3)] * 2


@pytest.mark.parametrize("node, temporal", [(nodes_cosmos.CosmosImageToVideoLatent, 8), (nodes_cosmos.CosmosPredict2ImageToVideoLatent, 4)])
@pytest.mark.parametrize("frames", [1, 9, 12, 40])
def test_cosmos_end_clip_of_any_length(node, temporal, frames):
    clip = torch.rand(frames, 32, 32, 3)
    vae = MeanVAE(temporal=temporal)
    out = node.execute(vae, 32, 32, 33, 1, end_image=clip).args[0]
    count = (min(frames, 33) - 1) // temporal + 1
    encoded = vae.encode(clip[:(count - 1) * temporal + 1])
    assert out["samples"].shape[2] == 32 // temporal + 1
    assert out["noise_mask"][0, 0, :, 0, 0].sum() == 32 // temporal + 1 - count
    assert torch.allclose(out["samples"][:, :, -count:], encoded, atol=1e-5)


@pytest.mark.parametrize("iclora", [None, {"reference_downscale_factor": 2}])
def test_ltxv_add_guide_with_a_latent_batch(iclora):
    vae = MeanVAE(128, 32, 8)
    image = torch.rand(1, 128, 128, 3)
    outs = [nodes_lt.LTXVAddGuide.execute(cond(), cond(), vae, {"samples": torch.zeros(batch, 128, 3, 4, 4)}, image, 8, 1.0, iclora_parameters=iclora).args[2]
            for batch in (1, 2)]
    for key in ("samples", "noise_mask"):
        assert torch.equal(outs[1][key], outs[0][key].repeat(2, 1, 1, 1, 1))


@pytest.mark.parametrize("frames", [12, 25, 33, 40])
def test_ltxv_inplace_trims_long_clips(frames):
    vae = MeanVAE(128, 32, 8)
    clip = torch.rand(frames, 64, 64, 3)
    out = nodes_lt.LTXVImgToVideoInplace.execute(vae, clip, {"samples": torch.zeros(1, 128, 4, 2, 2)}, 1.0).args[0]
    encoded = vae.encode(clip[:25])
    assert out["samples"].shape == (1, 128, 4, 2, 2)
    assert torch.equal(out["samples"][:, :, :encoded.shape[2]], encoded)


@pytest.mark.parametrize("algorithm", ["LoRA", "LoHa"])
@pytest.mark.parametrize("alpha", [1.0, 8.0, None])
def test_continued_lora_starts_with_the_changes_in_the_file(algorithm, alpha):
    linear, norm = torch.nn.Linear(6, 5), torch.nn.LayerNorm(6)
    trained = nodes_train.adapter_maps[algorithm].create_train(linear.weight, rank=4)
    sd = {f"m.{k}": torch.randn(p.shape) for k, p in trained.named_parameters() if k != "alpha"}
    if alpha is not None:
        sd["m.alpha"] = torch.tensor(alpha)
    sd.update({"m.diff_b": torch.randn(5), "n.diff": torch.randn(6)})

    adapter, _ = nodes_train._create_weight_adapter(linear, "m", sd, algorithm, torch.float32, 2)
    loaded = nodes_train.adapter_maps[algorithm].load("m", sd, alpha, None)
    expected = loaded.calculate_weight(linear.weight.data.clone(), "m.weight", 1.0, 1.0, None, lambda x: x)
    assert torch.allclose(adapter(linear.weight), expected, atol=1e-5)
    bias, _ = nodes_train._create_bias_adapter(linear, "m", torch.float32, sd)
    assert torch.equal(bias.bias, sd["m.diff_b"]) and bias.bias.requires_grad
    weight, _ = nodes_train._create_weight_adapter(norm, "n", sd, algorithm, torch.float32, 2)
    assert torch.equal(weight.bias, sd["n.diff"]) and weight.bias.requires_grad


def test_offload_checkpoint_trains_layers_whose_input_needs_no_grad():
    layer, x = torch.nn.Linear(4, 3), torch.randn(2, 4)
    layer(x).square().sum().backward()
    expected = [p.grad for p in layer.parameters()]
    layer.zero_grad()
    nodes_train.patch(layer, offloading=True)
    layer(x).square().sum().backward()
    assert all(torch.equal(p.grad, e) for p, e in zip(layer.parameters(), expected))
    assert not x.requires_grad


def test_offload_checkpoint_accepts_conds_made_in_inference_mode():
    layer = torch.nn.Linear(4, 3)
    with torch.inference_mode():  # nodes run in inference mode, so the conditioning they output is an inference tensor
        x = torch.randn(2, 4)
    nodes_train.patch(layer, offloading=True)
    layer(x).square().sum().backward()
    assert all(p.grad.any() for p in layer.parameters())


def train(positive, bucket_mode=False, images=(1,)):
    def make(disable_dynamic=False):
        model = tiny_wan()
        model.cached_patcher_init = (make, ())
        return model

    options = dict(batch_size=1, steps=1, grad_accumulation_steps=1, learning_rate=0.01, rank=2, optimizer="AdamW", loss_function="MSE", seed=5,
                   training_dtype="none", lora_dtype="fp32", quantized_backward=False, algorithm="LoRA", gradient_checkpointing=True, checkpoint_depth=1,
                   offloading=False, existing_lora="[None]", bucket_mode=bucket_mode, bypass_mode=False)
    latents = [{"samples": torch.ones(n, 16, 1, 4, 4 + 2 * i)} for i, n in enumerate(images)]
    return nodes_train.TrainLoraNode.execute(model=[make()], latents=latents, positive=positive, **{k: [v] for k, v in options.items()}).args


def test_train_lora_seed_controls_the_initialisation(monkeypatch):
    monkeypatch.setattr(comfy.model_management, "training_fp8_bwd", comfy.model_management.training_fp8_bwd)
    monkeypatch.setattr(comfy.utils, "PROGRESS_BAR_ENABLED", False)
    first = train([cond()])[0]
    torch.rand(3)  # the global random state differs between runs
    second = train([cond()])[0]
    assert all(torch.equal(first[k], second[k]) for k in first)


def test_train_lora_bucket_mode_repeats_a_single_prompt(monkeypatch):
    monkeypatch.setattr(comfy.model_management, "training_fp8_bwd", comfy.model_management.training_fp8_bwd)
    monkeypatch.setattr(comfy.utils, "PROGRESS_BAR_ENABLED", False)
    assert len(train([cond()], bucket_mode=True, images=(2, 2))[1]["loss"]) == 1
    with pytest.raises(ValueError, match="does not match number of images"):
        train([cond(), cond(1)], bucket_mode=True, images=(2, 2))


@pytest.mark.parametrize("patch_class", [nodes_model_patch.ZImageControlPatch, nodes_model_patch.DiffSynthCnetPatch])
def test_control_image_batch_is_repeated_for_the_uncond(patch_class):
    class ControlModel:
        additional_in_dim = 0
        n_control_layers = 1

        def process_input_latent_image(self, latent):
            return latent.flatten(2).transpose(1, 2)

        def control_block(self, img, control, block_index):
            return img + control

        def __call__(self, txt, control, pe, vec):
            return self.process_input_latent_image(control)

        def forward_control_block(self, layer, control, img, mask, pe, vec):
            return control + img, control

    class ImageVAE:
        def spacial_compression_encode(self):
            return 8

        def encode(self, pixels):
            return pixels.mean(dim=(1, 2, 3)).view(-1, 1, 1, 1).expand(-1, 16, 4, 4)

    images = torch.linspace(0, 1, 3).view(3, 1, 1, 1).expand(-1, 32, 32, 3)

    def run(image, batch):
        patch = patch_class(SimpleNamespace(model=ControlModel()), ImageVAE(), image, 1.0)
        img = torch.zeros(batch, 16, 16)
        patch({"x": torch.zeros(batch, 16, 4, 4), "img": img, "img_input": torch.zeros_like(img), "txt": None, "block_index": 0,
               "transformer_options": {"sigmas": torch.ones(1), "cond_or_uncond": [1, 0] if batch > 1 else [0]}})
        return img

    single = [run(images[i:i + 1], 1) for i in range(3)]
    # both conds of a latent get the same control image, whatever the number of images
    for count, latents in ((2, 2), (2, 1), (3, 2), (2, 3)):
        expected = [single[i % count] for i in range(latents)]
        assert torch.allclose(run(images[:count], latents * 2), torch.cat(expected * 2))


@pytest.mark.parametrize("options, expected", [({}, [24, 48, 72, 96, 120]), ({"frame_indices": "40, 80"}, [40, 80])])
def test_generated_keyframes_on_a_finished_video_without_mask(options, expected):
    video = {"samples": torch.randn(1, 128, 16, 2, 2)}
    out = nodes_lt_keyframes.LTXVAddGeneratedKeyframes.execute(cond(), cond(), MeanVAE(128, 32, 8), video, **options).args
    assert nodes_lt_keyframes.get_generated_keyframes(out[0])["frame_indices"] == expected
    assert out[2]["samples"].shape[2] == 16 + len(expected)


def test_images_in_an_empty_latent_still_occupy_their_frames():
    samples = torch.zeros(1, 128, 16, 2, 2)
    samples[:, :, [0, 3]] = 1.0
    assert nodes_lt_keyframes.occupied_pixel_frames({"samples": samples}, 8, 121) == {0, 24}
