import pytest
import torch

from comfy.cli_args import args as cli_args

if not torch.cuda.is_available():
    cli_args.cpu = True

import comfy.sd  # noqa: E402
import comfy.taesd.taehv  # noqa: E402
import comfy.taesd.taesd  # noqa: E402
import nodes  # noqa: E402

CPU = torch.device("cpu")


@pytest.fixture(autouse=True)
def inference_mode():  # nodes run in it
    with torch.inference_mode():
        yield


def random_weights(model, std=0.1):
    generator = torch.Generator().manual_seed(0)
    for p in list(model.parameters()) + list(model.buffers()):
        if p.ndim > 1:
            p.data.normal_(0, std, generator=generator)
        else:
            p.data.fill_(0.05)
    return model


def test_flux2_taesd_is_a_16x_vae():
    model = random_weights(comfy.taesd.taesd.TAESD(latent_channels=128))
    vae = comfy.sd.VAE(sd=model.state_dict(), metadata={"tae_latent_channels": 128}, dtype=torch.float32, device=CPU)
    samples = torch.randn(1, 128, 10, 12)
    decoded = vae.decode(samples)
    assert decoded.shape == (1, 160, 192, 3)
    for tile_size in (128, 512):
        assert nodes.VAEDecodeTiled().decode(vae, {"samples": samples}, tile_size, 32)[0].shape == decoded.shape
    image = torch.rand(1, 136, 200, 3)
    encoded = vae.encode(image)
    assert encoded.shape == (1, 128, 8, 12)
    assert nodes.VAEEncodeTiled().encode(vae, image, 128, 32)[0]["samples"].shape == encoded.shape


def video_tae(latent_channels, dtype=torch.float32):
    model = random_weights(comfy.taesd.taehv.TAEHV(latent_channels=latent_channels), std=0.02).to(dtype)
    return comfy.sd.VAE(sd=model.state_dict(), dtype=torch.float32, device=CPU)


def test_ltx2_tae_is_32x_in_space_and_8x_in_time():
    vae = video_tae(128)
    samples = torch.randn(1, 128, 3, 3, 4)
    decoded = vae.decode(samples)
    assert decoded.shape == (1, 17, 96, 128, 3)
    for tile in ((512, 64, 64, 8), (64, 32, 8, 8)):
        assert nodes.VAEDecodeTiled().decode(vae, {"samples": samples}, *tile)[0].shape == decoded.shape[1:]
    encoded = vae.encode(torch.rand(9, 112, 144, 3))
    assert encoded.shape == (1, 128, 2, 3, 4)
    assert nodes.VAEEncodeTiled().encode(vae, torch.rand(9, 112, 144, 3), 64, 32)[0]["samples"].shape == encoded.shape
    assert vae.downscale_index_formula == (8, 32, 32)
