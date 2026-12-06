import torch

from comfy.cli_args import args as cli_args

if not torch.cuda.is_available():
    cli_args.cpu = True

import comfy.ops
import comfy.ldm.common_dit
from comfy.ldm.hunyuan_video.model import HunyuanVideo


def make_model(patch_size, axes_dim, dtype=torch.float32):
    torch.manual_seed(0)
    model = HunyuanVideo(image_model="hunyuan_video", in_channels=4, out_channels=4, vec_in_dim=None, context_in_dim=16, hidden_size=64,
                        mlp_ratio=2.0, num_heads=2, depth=1, depth_single_blocks=1, axes_dim=axes_dim, theta=256, patch_size=patch_size, qkv_bias=True,
                        guidance_embed=False, byt5=False, meanflow=False, use_cond_type_embedding=False, vision_in_dim=None, meanflow_sum=False,
                        dtype=dtype, device="cpu", operations=comfy.ops.manual_cast).eval()
    with torch.no_grad():
        for p in model.parameters():
            p.normal_(0.0, 0.1)
    return model


def pad_latent(x, patch_size):
    return comfy.ldm.common_dit.pad_to_patch_size(x, patch_size)


def old_unpatchify(model, img, initial_shape):
    shape = initial_shape[-len(model.patch_size):]
    for i in range(len(shape)):
        shape[i] = shape[i] // model.patch_size[i]
    img = img.reshape([img.shape[0]] + shape + [model.out_channels] + model.patch_size)
    if img.ndim == 8:
        img = img.permute(0, 4, 1, 5, 2, 6, 3, 7)
        return img.reshape(initial_shape[0], model.out_channels, initial_shape[2], initial_shape[3], initial_shape[4])
    img = img.permute(0, 3, 1, 4, 2, 5)
    return img.reshape(initial_shape[0], model.out_channels, initial_shape[2], initial_shape[3])


def run(model, x, **kwargs):
    ctx = torch.randn(1, 6, 16, generator=torch.Generator().manual_seed(1))
    with torch.inference_mode():
        return model(x, torch.tensor([0.5]), ctx, guidance=None, transformer_options={}, **kwargs)


def test_f1_odd_latent_size_3d_matches_padded_input():
    model = make_model([1, 2, 2], [8, 12, 12])
    for hw in ((5, 4), (4, 5), (5, 5)):
        x = torch.randn(1, 4, 2, *hw, generator=torch.Generator().manual_seed(2))
        out = run(model, x)
        assert out.shape == x.shape
        assert torch.equal(out, run(model, pad_latent(x, model.patch_size))[..., :hw[0], :hw[1]])


def test_f1_odd_latent_size_2d_matches_padded_input():
    model = make_model([2, 2], [16, 16])
    for hw in ((5, 4), (4, 5), (5, 5)):
        x = torch.randn(1, 4, *hw, generator=torch.Generator().manual_seed(2))
        ids = model.img_ids_2d(x)
        txt_ids = torch.zeros((1, 6, 2))
        ctx = torch.randn(1, 6, 16, generator=torch.Generator().manual_seed(1))
        with torch.inference_mode():
            out = model.forward_orig(x, ids, ctx, txt_ids, None, torch.tensor([0.5]), None, None, None, None, None, None)
            ref = model.forward_orig(pad_latent(x, model.patch_size), ids, ctx, txt_ids, None, torch.tensor([0.5]), None, None, None, None, None, None)
        assert out.shape == x.shape
        assert torch.equal(out, ref[..., :hw[0], :hw[1]])


def test_f1_odd_size_with_ref_latent_and_guiding_frame():
    model = make_model([1, 2, 2], [8, 12, 12])
    x = torch.randn(1, 4, 2, 5, 5, generator=torch.Generator().manual_seed(2))
    ref = torch.randn(1, 4, 1, 5, 5, generator=torch.Generator().manual_seed(3))
    gfi = torch.tensor([0.0])
    out = run(model, x, ref_latent=ref, guiding_frame_index=gfi)
    expected = run(model, pad_latent(x, model.patch_size), ref_latent=pad_latent(ref, model.patch_size), guiding_frame_index=gfi)[..., :5, :5]
    assert torch.equal(out, expected)


def test_f1_even_sizes_unpatchify_unchanged():
    for patch_size, axes in (([1, 2, 2], [8, 12, 12]), ([2, 2], [16, 16])):
        model = make_model(patch_size, axes)
        captured = {}
        model.final_layer.register_forward_hook(lambda m, i, o: captured.update(tokens=o))
        if len(patch_size) == 3:
            x = torch.randn(1, 4, 2, 4, 6, generator=torch.Generator().manual_seed(2))
            out = run(model, x)
        else:
            x = torch.randn(1, 4, 4, 6, generator=torch.Generator().manual_seed(2))
            ctx = torch.randn(1, 6, 16, generator=torch.Generator().manual_seed(1))
            with torch.inference_mode():
                out = model.forward_orig(x, model.img_ids_2d(x), ctx, torch.zeros((1, 6, 2)), None, torch.tensor([0.5]), None, None, None, None, None, None)
        assert torch.equal(out, old_unpatchify(model, captured["tokens"], list(x.shape)))


def test_d3_hunyuan_ids_exact_above_256_in_bfloat16():
    model = make_model([1, 2, 2], [8, 12, 12], dtype=torch.bfloat16)
    x = torch.zeros(1, 4, 1, 4, 2 * 300, dtype=torch.bfloat16)
    ids = model.img_ids(x)
    assert ids.dtype == torch.float32
    assert torch.equal(ids[0, :300, 2], torch.arange(300, dtype=torch.float32))
    x2d = torch.zeros(1, 4, 4, 2 * 300, dtype=torch.bfloat16)
    model2d = make_model([2, 2], [16, 16], dtype=torch.bfloat16)
    ids2d = model2d.img_ids_2d(x2d)
    assert torch.equal(ids2d[0, :300, 1], torch.arange(300, dtype=torch.float32))


def test_d3_hunyuan_ids_unchanged_up_to_256_in_bfloat16():
    def old_ids(x, patch_size):
        bs, c, t, h, w = x.shape
        t_len = ((t + (patch_size[0] // 2)) // patch_size[0])
        h_len = ((h + (patch_size[1] // 2)) // patch_size[1])
        w_len = ((w + (patch_size[2] // 2)) // patch_size[2])
        ids = torch.zeros((t_len, h_len, w_len, 3), dtype=x.dtype)
        ids[:, :, :, 0] = ids[:, :, :, 0] + torch.linspace(0, t_len - 1, steps=t_len, dtype=x.dtype).reshape(-1, 1, 1)
        ids[:, :, :, 1] = ids[:, :, :, 1] + torch.linspace(0, h_len - 1, steps=h_len, dtype=x.dtype).reshape(1, -1, 1)
        ids[:, :, :, 2] = ids[:, :, :, 2] + torch.linspace(0, w_len - 1, steps=w_len, dtype=x.dtype).reshape(1, 1, -1)
        return ids.reshape(bs, -1, 3)

    model = make_model([1, 2, 2], [8, 12, 12], dtype=torch.bfloat16)
    for shape in ((1, 4, 3, 8, 10), (1, 4, 33, 20, 40), (1, 4, 2, 4, 2 * 256)):
        x = torch.zeros(*shape, dtype=torch.bfloat16)
        new = model.img_ids(x)
        assert torch.equal(new, old_ids(x, model.patch_size).float())
        assert torch.equal(model.pe_embedder(new), model.pe_embedder(old_ids(x, model.patch_size)))


def test_d3_hunyuan_bfloat16_forward_keeps_output_dtype():
    model = make_model([1, 2, 2], [8, 12, 12], dtype=torch.bfloat16)
    x = torch.randn(1, 4, 2, 4, 4, dtype=torch.bfloat16)
    ctx = torch.randn(1, 6, 16, dtype=torch.bfloat16)
    with torch.inference_mode():
        out = model(x, torch.tensor([0.5], dtype=torch.bfloat16), ctx, guidance=None, transformer_options={})
    assert out.dtype == torch.bfloat16 and out.shape == x.shape
