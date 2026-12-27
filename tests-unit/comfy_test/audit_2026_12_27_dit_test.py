import torch

from comfy.cli_args import args as cli_args

if not torch.cuda.is_available():
    cli_args.cpu = True

import comfy.supported_models  # noqa: E402

CPU = torch.device("cpu")
HUNYUAN_VIDEO = dict(image_model="hunyuan_video", in_channels=16, out_channels=16, vec_in_dim=32, context_in_dim=48, hidden_size=64, mlp_ratio=2.0, num_heads=2, depth=1,
                     depth_single_blocks=1, axes_dim=[8, 12, 12], theta=256, patch_size=[1, 2, 2], qkv_bias=True, guidance_embed=True, byt5=False, meanflow=False,
                     use_cond_type_embedding=False, vision_in_dim=None, meanflow_sum=False)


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
