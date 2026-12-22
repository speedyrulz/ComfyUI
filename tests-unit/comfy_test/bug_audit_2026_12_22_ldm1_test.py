from types import SimpleNamespace

import pytest
import torch

from comfy.cli_args import args as cli_args

if not torch.cuda.is_available():
    cli_args.cpu = True

import comfy.ldm.common_dit
import comfy.ldm.modules.attention as attention_module
import comfy.ops
from comfy.ldm.chroma_radiance.model import ChromaRadiance
from comfy.ldm.cosmos.model import GeneralDIT
from comfy.ldm.flux.model import Flux
from comfy.ldm.hunyuan3dv2_1.hunyuandit import HunYuanDiTPlain
from comfy.ldm.hunyuan_video.model import HunyuanVideo
from comfy.ldm.lightricks.vae.causal_video_autoencoder import VideoVAE
from comfy.ldm.lumina.model import NextDiT
from comfy.ldm.wan.ar_model import CausalWanModel
from comfy.ldm.wan.model_multitalk import SingleStreamMultiAttention, get_attn_map_with_target
from comfy.ldm.wan.model_wandancer import WanDancerModel

ops = comfy.ops.disable_weight_init


def fill(model):
    generator = torch.Generator().manual_seed(0)
    for tensor in list(model.parameters()) + list(model.buffers()):
        if tensor.is_floating_point():
            tensor.data = torch.randn(tensor.shape, generator=generator, dtype=tensor.dtype) * 0.02
    return model.eval().requires_grad_(False)


def rand(*shape, seed=1):
    return torch.randn(shape, generator=torch.Generator().manual_seed(seed))


def test_ltxv_timestep_conditioned_decode_batch_matches_single():
    config = VideoVAE.get_default_config(None, 1)
    config.update(decoder_base_channels=8, encoder_base_channels=8, latent_channels=128, decode_noise_scale=0.0)
    config["decoder_blocks"] = [["res_x", {"num_layers": 1, "inject_noise": False}], ["compress_all", {"residual": True, "multiplier": 2}], ["res_x", {"num_layers": 1}]]
    vae = fill(VideoVAE(config=config))
    latent = rand(2, 128, 2, 2, 2)

    out = vae.decode(latent)

    assert not torch.allclose(out[0], out[1])
    torch.testing.assert_close(out, torch.cat([vae.decode(latent[:1]), vae.decode(latent[1:])]))


def test_z_image_omni_pads_odd_reference_latent():
    model = fill(NextDiT(patch_size=2, in_channels=4, dim=256, n_layers=1, n_refiner_layers=1, n_heads=8, multiple_of=16, ffn_dim_multiplier=1.0, qk_norm=True, cap_feat_dim=8,
                         axes_dims=[8, 12, 12], axes_lens=[8, 8, 8], z_image_modulation=True, pad_tokens_multiple=4, operations=ops, dtype=torch.float32))
    ref = rand(1, 4, 7, 5, seed=2)

    def run(ref):
        return model(rand(1, 4, 6, 6), torch.tensor([0.5]), rand(1, 3, 8), 3, ref_latents=[ref], ref_contexts=[rand(1, 3, 8, seed=3), rand(1, 2, 8, seed=4)])

    out = run(ref)

    assert out.shape == (1, 4, 6, 6)
    torch.testing.assert_close(out, run(comfy.ldm.common_dit.pad_to_patch_size(ref, (2, 2))))


@pytest.mark.parametrize("speakers", [1, 2])
def test_multitalk_audio_attention_batch_matches_single(speakers):
    shape = (3, 2, 2)
    attention = fill(SingleStreamMultiAttention(32, 16, num_heads=2, qkv_bias=True, operations=ops))
    audio = rand(1, 3, 4, 16)
    masks = torch.tensor([[True, True, False, False], [False, False, True, True]])

    def run(x, q):
        attn_map = get_attn_map_with_target(q, q, shape, ref_target_masks=masks) if speakers == 2 else None
        return attention(x, audio, shape=shape, x_ref_attn_map=attn_map)

    x, q = rand(3, 12, 32, seed=2), rand(3, 12, 2, 16, seed=3)
    out = run(x, q)

    assert out.shape == x.shape
    torch.testing.assert_close(out, torch.cat([run(x[i:i + 1], q[i:i + 1]) for i in range(3)]))


@pytest.mark.parametrize("batch", [2, 3])
def test_hunyuan3d_2_1_batch_matches_single(batch):
    model = fill(HunYuanDiTPlain(in_channels=4, hidden_size=32, context_dim=8, depth=3, num_heads=2, num_moe_layers=1, guidance_cond_proj_dim=8, num_experts=2, dtype=torch.float32, operations=ops))
    x, t, context = rand(batch, 4, 6), torch.full((batch,), 0.4), rand(batch, 5, 8, seed=2)

    out = model(x, t, context)

    torch.testing.assert_close(out, torch.cat([model(x[i:i + 1], t[i:i + 1], context[i:i + 1]) for i in range(batch)]), rtol=1e-4, atol=1e-6)


def fake_xformers_attention(q, k, v, attn_bias=None, scale=None):
    assert attn_bias.dtype == q.dtype
    q, k, v = (t.transpose(1, 2) for t in (q, k, v))
    return torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=attn_bias, scale=scale).transpose(1, 2)


@pytest.mark.parametrize("queries", [1, 6])
@pytest.mark.parametrize("name", ["attention_sub_quad", "attention_split", "attention_xformers"])
def test_bool_mask_matches_pytorch_attention(monkeypatch, name, queries):
    monkeypatch.setattr(attention_module, "xformers", SimpleNamespace(ops=SimpleNamespace(memory_efficient_attention=fake_xformers_attention)), raising=False)
    monkeypatch.setattr(attention_module, "BROKEN_XFORMERS", False)
    q, k, v = (rand(2, 6, 32, seed=seed) for seed in (1, 2, 3))
    mask = torch.ones(2, 1, queries, 6, dtype=torch.bool)
    mask[1, ..., 3:] = False

    out = getattr(attention_module, name)(q, k, v, 4, mask=mask)

    torch.testing.assert_close(out, attention_module.attention_pytorch(q, k, v, 4, mask=mask), rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize("batch", [2, 3])
def test_hunyuan_video_replace_guidance_batch_matches_single(batch):
    model = fill(HunyuanVideo(dtype=torch.float32, operations=ops, in_channels=4, out_channels=4, vec_in_dim=6, context_in_dim=8, hidden_size=32, mlp_ratio=2, num_heads=2, depth=1,
                              depth_single_blocks=1, axes_dim=[4, 6, 6], theta=256, patch_size=[1, 2, 2], qkv_bias=True, guidance_embed=True, byt5=False, meanflow=False,
                              use_cond_type_embedding=False, vision_in_dim=None, meanflow_sum=False))
    # default sized weights so the guidance has a visible effect
    for tensor in model.parameters():
        tensor.mul_(10)
    x, context, y, guidance = rand(batch, 4, 2, 4, 4), rand(batch, 3, 8), rand(batch, 6), torch.tensor([1.0, 6.0, 30.0])[:batch]

    def run(s):
        return model(x[s], torch.full((batch,), 500.0)[s], context[s], y=y[s], guidance=guidance[s], guiding_frame_index=torch.zeros(batch)[s])

    torch.testing.assert_close(run(slice(None)), torch.cat([run(slice(i, i + 1)) for i in range(batch)]), rtol=1e-4, atol=1e-5)


def test_flux2_index_timestep_zero_guidance_batch_matches_single():
    model = fill(Flux(dtype=torch.float32, operations=ops, in_channels=4, out_channels=4, vec_in_dim=None, context_in_dim=8, hidden_size=32, mlp_ratio=2, num_heads=2, depth=1,
                      depth_single_blocks=1, axes_dim=[4, 4, 4, 4], theta=2000, patch_size=1, qkv_bias=False, guidance_embed=True, txt_ids_dims=[3], global_modulation=True))
    x, ref, context = rand(2, 4, 4, 4), rand(2, 4, 4, 4, seed=2), rand(2, 3, 8)
    timestep, guidance = torch.tensor([0.5, 0.8]), torch.tensor([1.0, 4.0])

    def run(s):
        return model(x[s], timestep[s], context[s], guidance=guidance[s], ref_latents=[ref[s]], ref_latents_method="index_timestep_zero")

    torch.testing.assert_close(run(slice(None)), torch.cat([run(slice(0, 1)), run(slice(1, 2))]), rtol=1e-4, atol=1e-5)


def test_radiance_x0_residual_uses_unpadded_image():
    model = fill(ChromaRadiance(dtype=torch.float32, operations=ops, txt_ids_dims=[], vec_in_dim=None, in_channels=3, out_channels=3, context_in_dim=8, hidden_size=32, mlp_ratio=2,
                                num_heads=2, depth=1, depth_single_blocks=1, axes_dim=[4, 6, 6], theta=10000, patch_size=16, qkv_bias=True, in_dim=64, out_dim=32, hidden_dim=32,
                                n_layers=1, nerf_hidden_size=16, nerf_mlp_ratio=2, nerf_depth=1, nerf_max_freqs=4, nerf_tile_size=512, nerf_final_head_type="conv",
                                nerf_embedder_dtype=torch.float32, use_x0=False, use_sequential_txt_ids=False))
    x = rand(1, 3, 40, 24)

    def run():
        return model(x, torch.tensor([0.5]), rand(1, 3, 8), guidance=torch.zeros(1))

    x0 = run()
    model.register_buffer("__x0__", torch.tensor([]))

    torch.testing.assert_close(run(), (x - x0) / 0.5)


class StopHere(Exception):
    pass


def test_wandancer_music_position_ids_are_exact_in_bf16(monkeypatch):
    model = fill(WanDancerModel(in_dim=4, out_dim=4, dim=48, ffn_dim=32, freq_dim=32, text_dim=8, num_heads=4, num_layers=1, operations=ops, dtype=torch.bfloat16, audio_inject_layers=[0]))
    seen = []

    def record(ids):
        seen.append(ids)
        raise StopHere

    monkeypatch.setattr(model.music_rope_embedder, "forward", record)
    with pytest.raises(StopHere):
        model(rand(1, 4, 3, 4, 4).bfloat16(), torch.ones(1), rand(1, 3, 8).bfloat16(), audio_embed=rand(1, 600, 35).bfloat16(), fps=30)

    assert seen[0].flatten().tolist() == list(range(600))


def test_cosmos1_pads_and_crops_odd_latent():
    model = fill(GeneralDIT(max_img_h=16, max_img_w=16, max_frames=8, in_channels=4, out_channels=4, patch_spatial=2, patch_temporal=1, block_x_format="THWBD", concat_padding_mask=True,
                            block_config="FA-CA-MLP", model_channels=48, num_blocks=1, num_heads=2, mlp_ratio=2, crossattn_emb_channels=8, pos_emb_cls="rope3d", use_adaln_lora=True,
                            adaln_lora_dim=8, affline_emb_norm=True, extra_per_block_abs_pos_emb=True, extra_per_block_abs_pos_emb_type="learnable", extra_h_extrapolation_ratio=1,
                            extra_w_extrapolation_ratio=1, extra_t_extrapolation_ratio=1, dtype=torch.float32, operations=ops))
    x = rand(2, 4, 2, 7, 5)

    def run(x):
        return model(x, torch.full((2,), 0.5), rand(2, 3, 8))

    out = run(x)

    assert out.shape == x.shape
    torch.testing.assert_close(out, run(comfy.ldm.common_dit.pad_to_patch_size(x, (1, 2, 2)))[..., :7, :5])


def test_causal_wan_block_crops_odd_latent():
    model = fill(CausalWanModel(in_dim=4, out_dim=4, dim=48, ffn_dim=32, freq_dim=32, text_dim=8, num_heads=4, num_layers=1, operations=ops, dtype=torch.float32))
    x = rand(1, 4, 1, 5, 3)

    def run(x):
        return model.forward_block(x, torch.ones(1, 1), rand(1, 3, 8), 0, model.init_kv_caches(1, 64, "cpu", torch.float32), model.init_crossattn_caches(1, "cpu", torch.float32))

    out = run(x)

    assert out.shape == x.shape
    torch.testing.assert_close(out, run(comfy.ldm.common_dit.pad_to_patch_size(x, (1, 2, 2)))[..., :5, :3])
