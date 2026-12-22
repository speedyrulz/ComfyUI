import torch

from comfy.cli_args import args as cli_args

if not torch.cuda.is_available():
    cli_args.cpu = True

import comfy.ops
from comfy.ldm.lightricks.vae.causal_video_autoencoder import VideoVAE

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
