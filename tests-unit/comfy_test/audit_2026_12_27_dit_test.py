from types import SimpleNamespace

import pytest
import torch

from comfy.cli_args import args as cli_args

if not torch.cuda.is_available():
    cli_args.cpu = True

import comfy.ldm.ace.ace_step15  # noqa: E402
import comfy.ldm.audio.dit  # noqa: E402
import comfy.ldm.common_dit  # noqa: E402
import comfy.ldm.hidream_o1.model  # noqa: E402
import comfy.ldm.sam3.sam  # noqa: E402
import comfy.model_management  # noqa: E402
import comfy.model_patcher  # noqa: E402
import comfy.ops  # noqa: E402
import comfy.samplers  # noqa: E402
import comfy.supported_models  # noqa: E402
from comfy_extras import nodes_hidream_o1, nodes_sam3  # noqa: E402

CPU = torch.device("cpu")
HUNYUAN_VIDEO = dict(image_model="hunyuan_video", in_channels=16, out_channels=16, vec_in_dim=32, context_in_dim=48, hidden_size=64, mlp_ratio=2.0, num_heads=2, depth=1,
                     depth_single_blocks=1, axes_dim=[8, 12, 12], theta=256, patch_size=[1, 2, 2], qkv_bias=True, guidance_embed=True, byt5=False, meanflow=False,
                     use_cond_type_embedding=False, vision_in_dim=None, meanflow_sum=False)
KANDINSKY5 = dict(image_model="kandinsky5", in_visual_dim=16, out_visual_dim=16, in_text_dim=48, in_text_dim2=32, time_dim=32, model_dim=64, ff_dim=96, visual_embed_dim=132,
                  patch_size=(1, 2, 2), num_text_blocks=1, num_visual_blocks=2, axes_dims=(8, 12, 12))


def rand(*shape, seed=0):
    return torch.randn(shape, generator=torch.Generator().manual_seed(seed))


def build(name, config, cast=None):
    """A model_base object of a tiny config with random weights."""
    model_config = getattr(comfy.supported_models, name)(config)
    model_config.set_inference_dtype(torch.float32, cast)
    model = model_config.get_model({}, "", device=CPU)
    for i, p in enumerate(model.diffusion_model.parameters()):
        p.data = rand(*p.shape, seed=i) * (0.1 if p.ndim < 2 else (p[0].numel()) ** -0.5)
    return model


def test_flux1_index_timestep_zero():
    model = build("Flux", dict(image_model="flux", in_channels=16, out_channels=16, vec_in_dim=32, context_in_dim=48, hidden_size=64, mlp_ratio=2.0, num_heads=2,
                               depth=1, depth_single_blocks=1, axes_dim=[8, 12, 12], theta=10000, patch_size=2, qkv_bias=True, guidance_embed=True, txt_ids_dims=[])).diffusion_model
    x, context, y, guidance = rand(2, 16, 8, 8), rand(2, 5, 48, seed=1), rand(2, 32, seed=2), torch.tensor([2.5, 2.5])
    ref = rand(2, 16, 6, 8, seed=3)

    def run(method, t, items=slice(None), y=y):
        return model(x[items], torch.full((2,), t)[items], context[items], y=None if y is None else y[items], guidance=guidance[items], ref_latents=[ref[items]], ref_latents_method=method)

    out = run("index_timestep_zero", 0.7)
    torch.testing.assert_close(out[1:], run("index_timestep_zero", 0.7, slice(1, 2)))
    # only the reference tokens are modulated for t = 0, so the methods differ, except at t = 0 itself
    assert (out - run("index", 0.7)).abs().max() > 1e-3
    torch.testing.assert_close(run("index_timestep_zero", 0.0), run("index", 0.0))
    torch.testing.assert_close(run("index_timestep_zero", 0.7, y=None), run("index_timestep_zero", 0.7, y=torch.zeros_like(y)))


def test_hunyuan_video_ref_latent_batch():
    model = build("HunyuanVideo", HUNYUAN_VIDEO).diffusion_model
    x, context, y, ref = rand(2, 16, 2, 8, 8), rand(2, 5, 48, seed=1), rand(2, 32, seed=2), rand(2, 16, 1, 8, 8, seed=3)

    def run(items):
        return model(x[items], torch.full((2,), 0.7)[items], context[items], y=y[items], guidance=torch.full((2,), 6.0)[items], ref_latent=ref[items])

    torch.testing.assert_close(run(slice(None))[1:], run(slice(1, 2)))


@pytest.mark.parametrize("name, config, channels", [("HunyuanVideo15", {**HUNYUAN_VIDEO, "in_channels": 65, "out_channels": 32, "patch_size": [1, 1, 1]}, 32), ("Kandinsky5", KANDINSKY5, 16)])
def test_noise_mask_gives_one_mask_channel(name, config, channels):
    noise = rand(1, channels, 3, 8, 8)
    mask = rand(1, 1, 3, 8, 8, seed=1).sigmoid()
    # the sampler expands the noise mask to the channels of the latent
    out = build(name, config).concat_cond(noise=noise, device=CPU, denoise_mask=mask.expand_as(noise))
    assert out.shape[1] == channels + 1
    torch.testing.assert_close(out[:, -1:], 1.0 - mask)


def pass_through(blocks):
    return {"patches_replace": {"dit": {("double_block", i): lambda args, extra: extra["original_block"](args) for i in range(blocks)}}}


def test_kandinsky5_block_replace_original_block():
    model = build("Kandinsky5", KANDINSKY5).diffusion_model
    x, t, context, y = rand(1, 33, 2, 8, 8), torch.tensor([700.0]), rand(1, 5, 48, seed=1), rand(1, 32, seed=2)
    assert torch.equal(model(x, t, context, y=y, transformer_options=pass_through(2)), model(x, t, context, y=y, transformer_options={}))


def test_stable_audio3_block_replace_original_block():
    transformer = comfy.ldm.audio.dit.ContinuousTransformer(dim=64, depth=2, dim_heads=32, cross_attend=True, cond_token_dim=64, global_cond_dim=64, local_add_cond_dim=8, operations=comfy.ops.disable_weight_init)
    for i, p in enumerate(transformer.parameters()):
        p.data = rand(*p.shape, seed=i) * (0.1 if p.ndim < 2 else (p[0].numel()) ** -0.5)
    x, context, global_cond, local = rand(1, 10, 64), rand(1, 5, 64, seed=1), rand(1, 64, seed=2), rand(1, 10, 8, seed=3)

    def run(options):
        return transformer(x, context=context, global_cond=global_cond, local_add_cond=local, transformer_options=options)

    assert torch.equal(run(pass_through(2)), run({}))


def wan22_fun():
    return build("WAN22_T2V", dict(image_model="wan2.1", model_type="t2v", dim=72, out_dim=48, num_heads=2, ffn_dim=96, num_layers=1, patch_size=(1, 2, 2), freq_dim=256, window_size=(-1, -1),
                                   qk_norm=True, cross_attn_norm=True, eps=1e-6, in_dim=48, in_dim_ref_conv=48, text_dim=48, text_len=32)).diffusion_model


def test_wan_reference_latent_odd_size():
    model = wan22_fun()
    x, t, context, ref = rand(1, 48, 2, 5, 8), torch.tensor([700.0]), rand(1, 6, 48, seed=1), rand(1, 48, 5, 8, seed=2)
    out = model(x, t, context, reference_latent=ref)
    assert out.shape == x.shape
    # both are padded the same way
    pad = comfy.ldm.common_dit.pad_to_patch_size
    torch.testing.assert_close(out, model(pad(x, (1, 2, 2)), t, context, reference_latent=pad(ref, (2, 2)))[..., :5, :])


def test_wan_reference_latent_with_timestep_per_frame():
    model = wan22_fun()
    seen = []
    model.blocks[0].self_attn.register_forward_pre_hook(lambda module, args: seen.append(args[0]))
    # zero weights leave only the timestep modulation of each token
    model.patch_embedding.weight.data.zero_()
    model.patch_embedding.bias.data.zero_()
    model.ref_conv.weight.data.zero_()
    model.ref_conv.bias.data.zero_()
    model(rand(1, 48, 4, 4, 4), torch.tensor([[0.0, 700.0, 700.0, 700.0]]), rand(1, 6, 48, seed=1), reference_latent=rand(1, 48, 4, 4, seed=2))
    reference, kept, *others = seen[0][0].split(4)
    torch.testing.assert_close(reference, others[0])
    assert (kept == kept[0]).all() and (kept[0] - others[0][0]).abs().max() > 1e-3
    assert all(torch.equal(frame, others[0]) for frame in others)


ACE_STEP15 = dict(audio_model="ace1.5", hidden_size=64, encoder_hidden_size=64, fsq_dim=64, num_heads=2, encoder_num_heads=2, num_kv_heads=1, head_dim=32, intermediate_size=96,
                  encoder_intermediate_size=96, num_dit_layers=1, num_lyric_layers=1, num_timbre_layers=1, num_tokenizer_layers=1, text_hidden_dim=48)


def test_ace_step15_timbre_silence_is_30_seconds():
    model = build("ACEStep15", ACE_STEP15)

    def frames(seconds, **kwargs):
        return model.extra_conds(noise=torch.zeros(1, 64, 25 * seconds), device=CPU, **kwargs)["refer_audio"].cond.shape[2]

    codes = [[0] * 300]
    assert frames(60, audio_codes=codes) == 750
    assert frames(20, audio_codes=codes) == 500
    assert frames(60) == 1500
    assert frames(60, audio_codes=codes, reference_audio_timbre_latents=[torch.zeros(1, 64, 500)]) == 1500


def test_wan_memory_estimate_counts_context_latents():
    model = build("WAN21_T2V", dict(image_model="wan2.1", model_type="t2v", dim=72, out_dim=16, num_heads=2, ffn_dim=96, num_layers=1, patch_size=(1, 2, 2), freq_dim=256, window_size=(-1, -1),
                                    qk_norm=True, cross_attn_norm=True, eps=1e-6, in_dim=16, text_dim=48, text_len=32))
    shape = [1, 16, 3, 8, 8]
    context = [torch.zeros(shape), torch.zeros(shape)]
    text_only = model.memory_required(shape)
    # before loading the model, and before batching the conds
    loading = model.extra_conds_shapes(context_latents=context)["context_latents"]
    batching = model.extra_conds(noise=torch.zeros(shape), device=CPU, context_latents=context)["context_latents"].size()
    for size in (loading, batching):
        assert model.memory_required(shape, cond_shapes={"context_latents": [size]}) == pytest.approx(3 * text_only)
    assert model.extra_conds_shapes() == {}


@pytest.fixture(scope="module")
def sam31():
    return build("SAM31", dict(image_model="SAM31", embed_dim=64, depth=1, global_att_blocks=(), num_queries=8)).diffusion_model


def set_presence(model, logit):
    head = [m for m in model.detector.transformer.decoder.presence_token_head.modules() if isinstance(m, torch.nn.Linear)][-1]
    head.weight.data.zero_()
    head.bias.data.fill_(logit)


def test_sam3_video_detection_uses_presence(sam31, monkeypatch):
    trunk, prompts = rand(1, 64, 6, 6), [(rand(1, 5, 64, seed=i), torch.ones(1, 5)) for i in range(2)]
    monkeypatch.setattr(sam31.tracker, "track_video_with_detection", lambda backbone_fn, images, initial_masks, detect_fn, **kwargs: detect_fn(trunk)["scores"].sigmoid())
    set_presence(sam31, 20.0)
    present = sam31.forward_video(None, None, text_prompts=prompts)
    assert present.shape == (1, 16) and present.max() > 0.1
    set_presence(sam31, 0.0)
    torch.testing.assert_close(sam31.forward_video(None, None, text_prompts=prompts), present / 2)
    set_presence(sam31, -20.0)
    assert sam31.forward_video(None, None, text_prompts=prompts).max() < 1e-6


def test_sam3_detect_uses_presence(monkeypatch):
    scores = torch.tensor([[2.0, 0.0]])

    def detect(presence, threshold=0.5):
        results = {"boxes": torch.tensor([[[0.0, 0.0, 0.5, 0.5], [0.5, 0.5, 1.0, 1.0]]]), "scores": scores, "masks": torch.ones(1, 2, 4, 4), "presence": torch.tensor([[presence]])}
        sam3 = torch.nn.Identity()
        sam3.forward = lambda *args, **kwargs: results
        sam3.forward_trunk = lambda images: None
        model = SimpleNamespace(model=SimpleNamespace(get_dtype=lambda: torch.float32, diffusion_model=sam3))
        cond = [[torch.zeros(1, 5, 64), {}]]
        return nodes_sam3.SAM3_Detect.execute(model, torch.zeros(1, 16, 16, 3), conditioning=cond, threshold=threshold, refine_iterations=0).args[1][0]

    monkeypatch.setattr(comfy.model_management, "load_model_gpu", lambda model: None)
    monkeypatch.setattr(comfy.model_management, "get_torch_device", lambda: CPU)
    assert [d["score"] for d in detect(20.0)] == pytest.approx([scores[0, 0].sigmoid().item()])
    assert detect(-20.0) == []
    assert [d["score"] for d in detect(0.0, 0.4)] == pytest.approx([scores[0, 0].sigmoid().item() / 2])


def test_sam3_detect_runs_backbone_once_per_image(sam31, monkeypatch):
    trunks = []

    def trunk(self, images):
        trunks.append(images)
        return torch.nn.functional.interpolate(images, size=(72, 72), mode="area")

    monkeypatch.setattr(comfy.ldm.sam3.sam.ViTDet, "forward", trunk)
    # the real feature convolutions and mask decoder are slow on a CPU
    monkeypatch.setattr(comfy.ldm.sam3.sam.FPNScaleConv, "forward", lambda self, x: torch.nn.functional.interpolate(x.mean(1, keepdim=True), size=(72, 72)).expand(-1, 256, -1, -1))
    monkeypatch.setattr(sam31.tracker, "_forward_sam_heads", lambda backbone_features, **kwargs: (None, backbone_features.mean(1, keepdim=True), None, None))
    detections = (torch.tensor([[[0.1, 0.1, 0.6, 0.6]]]), torch.tensor([[5.0]]), torch.ones(1, 1, 72, 72), {"presence": torch.tensor([[5.0]])})
    monkeypatch.setattr(sam31.detector, "_detect", lambda *args, **kwargs: detections)
    monkeypatch.setattr(comfy.model_management, "load_model_gpu", lambda model: None)
    monkeypatch.setattr(comfy.model_management, "get_torch_device", lambda: CPU)
    model = SimpleNamespace(model=SimpleNamespace(get_dtype=lambda: torch.float32, diffusion_model=sam31))
    images = torch.rand(2, 32, 32, 3, generator=torch.Generator().manual_seed(0))

    def runs(**kwargs):
        trunks.clear()
        nodes_sam3.SAM3_Detect.execute(model, images, **kwargs)
        return len(trunks)

    cond = [[torch.zeros(1, 5, 64), {"sam3_multi_cond": [{"cond": torch.zeros(1, 5, 64), "attention_mask": None}] * 3}]]
    assert runs(bboxes=[dict(x=2, y=2, width=9, height=9), dict(x=12, y=12, width=9, height=9)]) == 2
    assert runs(positive_coords='[{"x": 5, "y": 5}]') == 2
    assert runs(conditioning=cond, refine_iterations=0) == 2
    assert runs(conditioning=cond, refine_iterations=2) == 2 + 6  # and once for the crop of each detection
    assert runs() == 0

    x = rand(1, 3, 1008, 1008)
    box = torch.tensor([[[100.0, 100.0], [500.0, 500.0]]])
    assert torch.equal(sam31.forward_segment(x, box_inputs=box, cached_trunk=sam31.forward_trunk(x)), sam31.forward_segment(x, box_inputs=box))


def sample(model, x, positive, negative, steps=3, hook_patches=None):
    patcher = comfy.model_patcher.ModelPatcher(model, load_device=CPU, offload_device=CPU)
    patcher.hook_patches = hook_patches or {}
    model.memory_required = lambda *args, **kwargs: 0  # batch cond and uncond whatever memory is free
    guider = comfy.samplers.CFGGuider(patcher)
    guider.set_conds(positive, negative)
    guider.set_cfg(3.0)
    return guider.sample(x, torch.zeros_like(x), comfy.samplers.ksampler("euler"), torch.linspace(1, 0, steps + 1), disable_pbar=True, seed=0)


def test_ace_step15_encodes_conditioning_once_per_run(monkeypatch):
    model = build("ACEStep15", ACE_STEP15, cast=torch.bfloat16)
    prepare = comfy.ldm.ace.ace_step15.AceStepConditionGenerationModel.prepare_condition
    calls = []
    monkeypatch.setattr(comfy.ldm.ace.ace_step15.AceStepConditionGenerationModel, "prepare_condition", lambda self, *args, **kwargs: calls.append(1) or prepare(self, *args, **kwargs))

    def cond(seed, length=5):
        return [[rand(1, 4, 48, seed=seed), {"pooled_output": None, "conditioning_lyrics": rand(1, length, 48, seed=seed + 1), "audio_codes": [[seed] * 4]}]]

    x = rand(1, 64, 20)
    runs = {}
    for name, positive, negative in (("batched", cond(1), cond(3)), ("separate", cond(1), cond(3, length=7)), ("zeroed", cond(1), [[torch.zeros(1, 4, 48), cond(1)[0][1]]])):
        calls.clear()
        runs[name] = sample(model, x, positive, negative)
        assert len(calls) == (1 if name == "batched" else 2)
        assert model.diffusion_model.condition_cache is None
        # hooks can change the weights between steps: nothing is reused, with the same result
        calls.clear()
        assert torch.equal(sample(model, x, positive, negative, hook_patches={"hook": {}}), runs[name])
        assert len(calls) == (3 if name == "batched" else 6)

    model.diffusion_model.encoder.text_projector.weight.data.mul_(2)
    changed = sample(model, x, cond(1), cond(3))
    assert not torch.equal(changed, runs["batched"])
    assert torch.equal(sample(model, x, cond(1), cond(3), hook_patches={"hook": {}}), changed)


def test_ace_step15_cache_compares_all_inputs():
    model = build("ACEStep15", ACE_STEP15).diffusion_model
    base = dict(x=rand(1, 64, 20), context=rand(1, 4, 48, seed=1), lyric_embed=rand(1, 5, 48, seed=2), refer_audio=rand(1, 64, 20, seed=3))
    changes = [{}, dict(context=rand(1, 4, 48, seed=4)), dict(lyric_embed=rand(1, 5, 48, seed=5)), dict(refer_audio=rand(1, 64, 20, seed=6)), dict(audio_codes=torch.tensor([[1, 2, 3, 4]])),
               dict(audio_codes=torch.tensor([[1, 2, 3, 5]])), dict(is_covers=False), dict(replace_with_null_embeds=True), dict(x=rand(1, 64, 15)), {}]
    plain = [model(timestep=torch.tensor([0.5]), **{**base, **change}) for change in changes]
    model.condition_cache = []
    for change, expected in zip(changes, plain):
        assert torch.equal(model(timestep=torch.tensor([0.5]), **{**base, **change}), expected)
    assert len(model.condition_cache) == 4


def test_hidream_o1_caches_hit_in_bf16_and_end_with_the_run(monkeypatch):
    model = build("HiDreamO1", dict(image_model="hidream_o1", text_config_overrides=dict(vocab_size=151936, hidden_size=64, intermediate_size=96, num_hidden_layers=2, num_attention_heads=2,
                                                                                       num_key_value_heads=1, head_dim=32, rope_dims=[6, 5, 5]),
                                    vision_config_overrides=dict(hidden_size=32, num_heads=2, intermediate_size=48, depth=2)), cast=torch.bfloat16)
    dit = model.diffusion_model
    encoded, prefixes = [], []
    dit.visual.register_forward_hook(lambda *args: encoded.append(1))
    dit.language_model.layers[0].register_forward_pre_hook(lambda module, args, kwargs: prefixes.append(not kwargs.get("past_key_value")), with_kwargs=True)
    refs = [torch.rand(1, 96, 64, 3, generator=torch.Generator().manual_seed(i)) for i in range(2)]

    def cond(tokens, seed, ref):
        ids = torch.randint(100, 1000, (1, tokens), generator=torch.Generator().manual_seed(seed))
        cond = [[torch.zeros(1, 1, 1), {"pooled_output": None, "text_input_ids": torch.cat((ids, torch.tensor([[comfy.ldm.hidream_o1.model.TMS_TOKEN_ID]])), 1)}]]
        return nodes_hidream_o1.HiDreamO1ReferenceImages.execute(positive=cond, negative=cond, images={"image_1": ref}).args[0]

    def run(batch, negative_tokens, ref=refs[0], negative_ref=None, **kwargs):
        encoded.clear()
        prefixes.clear()
        out = sample(model, rand(batch, 3, 64, 96), cond(12, 1, ref), cond(negative_tokens, 2, ref if negative_ref is None else negative_ref), **kwargs)
        assert dit._visual_cache == [] and dit._kv_cache_entries == []
        return out

    for batch, negative_tokens, passes in ((1, 9, 2), (2, 9, 2), (1, 12, 1)):
        out = run(batch, negative_tokens)
        assert len(encoded) == 1 and sum(prefixes) == passes
        # hooks can change the weights between steps: nothing is reused, with the same result
        torch.testing.assert_close(run(batch, negative_tokens, hook_patches={"hook": {}}), out)
        assert len(encoded) == len(prefixes) == sum(prefixes) == 3 * passes

    # different references in the positive and the negative conditioning
    out = run(1, 9, negative_ref=refs[1])
    assert len(encoded) == sum(prefixes) == 2
    torch.testing.assert_close(run(1, 9, negative_ref=refs[1], hook_patches={"hook": {}}), out)

    assert not torch.equal(run(1, 9, refs[1]), run(1, 9))
