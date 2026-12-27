import functools
import json

import pytest
import torch

from comfy.cli_args import args as cli_args

if not torch.cuda.is_available():
    cli_args.cpu = True

import comfy.audio_encoders.audio_encoders  # noqa: E402
import comfy.bg_removal_model  # noqa: E402
import comfy.clip_model  # noqa: E402
import comfy.latent_formats  # noqa: E402
import comfy.ldm.audio.vae_sa3  # noqa: E402
import comfy.ldm.cogvideo.vae  # noqa: E402
import comfy.ldm.lightricks.vae.audio_vae  # noqa: E402
import comfy.ldm.minimax.audio_vae  # noqa: E402
import comfy.ldm.minimax.vae  # noqa: E402
import comfy.ldm.seedvr.vae  # noqa: E402
import comfy.model_management  # noqa: E402
import comfy.model_patcher  # noqa: E402
import comfy.ops  # noqa: E402
import comfy.sd  # noqa: E402
import comfy.taesd.taehv  # noqa: E402
import comfy.taesd.taesd  # noqa: E402
import comfy.utils  # noqa: E402
import folder_paths  # noqa: E402
import latent_preview  # noqa: E402
import nodes  # noqa: E402
from comfy.cli_args import LatentPreviewMethod  # noqa: E402
from comfy.ldm.supir.supir_patch import SUPIRPatch  # noqa: E402
from comfy_extras.nodes_audio import VAEDecodeAudio, VAEDecodeAudioTiled, VAEEncodeAudio  # noqa: E402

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


@pytest.mark.parametrize("latent_format, dtype", [
    (comfy.latent_formats.HunyuanVideo, torch.float16),
    (comfy.latent_formats.Wan21, torch.float32),
    (comfy.latent_formats.Wan22, torch.float32),
    (comfy.latent_formats.MiniMaxH3Video, torch.float32),
])
def test_video_preview_shows_what_vae_decode_shows(monkeypatch, latent_format, dtype):
    latent_format = latent_format()
    model = random_weights(comfy.taesd.taehv.TAEHV(latent_channels=latent_format.latent_channels)).to(dtype)
    monkeypatch.setattr(cli_args, "preview_method", LatentPreviewMethod.TAESD)
    monkeypatch.setattr(folder_paths, "get_filename_list", lambda folder: [latent_format.taesd_decoder_name + ".safetensors"])
    monkeypatch.setattr(folder_paths, "get_full_path", lambda folder, name: name)
    monkeypatch.setattr(comfy.utils, "load_torch_file", lambda path: model.state_dict())
    previewer = latent_preview.get_previewer(CPU, latent_format)

    x0 = torch.randn(1, latent_format.latent_channels, 1, 4, 4, generator=torch.Generator().manual_seed(0))
    seen = []
    monkeypatch.setattr(latent_preview, "preview_to_image", lambda image, do_scale: seen.append(image.clone()))
    previewer.decode_latent_to_preview(x0)
    assert torch.equal(seen[0], previewer.taesd.decode(latent_format.process_out(x0))[0, 0])


def test_decode_oom_fallback_uses_tiles_of_512_pixels(monkeypatch):
    sizes = {}
    for ratio, sd in ((8, comfy.taesd.taesd.TAESD().state_dict()), (16, comfy.taesd.taesd.TAESD(latent_channels=64).state_dict())):
        vae = comfy.sd.VAE(sd=sd, dtype=torch.float32, device=CPU)
        sizes[ratio] = seen = []

        def decode(z):
            height, width = z.shape[2] * ratio, z.shape[3] * ratio
            seen.append((height, width))
            if height * width > 768 * 768:
                raise comfy.model_management.OOM_EXCEPTION("out of memory")
            return torch.zeros(1, vae.output_channels, height, width)
        monkeypatch.setattr(vae.first_stage_model, "decode", decode)
        assert vae.decode(torch.zeros(1, vae.latent_channels, 1024 // ratio, 1024 // ratio)).shape[1:3] == (1024, 1024)
    assert set(sizes[8]) == set(sizes[16])


def oom_once(monkeypatch, vae, name):
    real = getattr(vae.first_stage_model, name)

    def fail(*args, **kwargs):
        monkeypatch.setattr(vae.first_stage_model, name, real)
        raise comfy.model_management.OOM_EXCEPTION("out of memory")
    monkeypatch.setattr(vae.first_stage_model, name, fail)


def test_minimax_h3_audio_vae_tiles_along_time(monkeypatch):
    small = functools.partial(comfy.ldm.minimax.audio_vae.MiniMaxH3AudioVAE, encoder_dim=8, latent_dim=64, decoder_dim=128)
    model = random_weights(small())
    monkeypatch.setattr(comfy.ldm.minimax.audio_vae, "MiniMaxH3AudioVAE", small)
    vae = comfy.sd.VAE(sd=model.state_dict(), device=CPU)

    latent = {"samples": torch.randn(1, 32, 2, 40)}
    decoded = VAEDecodeAudio.execute(vae, latent)[0]["waveform"]
    assert VAEDecodeAudioTiled.execute(vae, latent, 32, 8)[0]["waveform"].shape == decoded.shape
    oom_once(monkeypatch, vae, "decode")
    assert torch.equal(VAEDecodeAudio.execute(vae, latent)[0]["waveform"], decoded)

    audio = {"waveform": torch.randn(1, 2, 24000) * 0.1, "sample_rate": 32000}
    encoded = VAEEncodeAudio.execute(vae, audio)[0]["samples"]
    oom_once(monkeypatch, vae, "encode")
    assert torch.equal(VAEEncodeAudio.execute(vae, audio)[0]["samples"], encoded)

    # the default encode tile is not a whole number of latents of this VAE
    lengths = []
    monkeypatch.setattr(vae.first_stage_model, "encode", lambda x: lengths.append(x.shape[-1]) or torch.zeros(1, 32, 2, x.shape[-1] // 800))
    vae.encode_tiled_1d(torch.zeros(1, 2, 800 * 400))
    assert len(lengths) == 2 and all(length % 800 == 0 for length in lengths)


def ltx_audio_vae():
    ddconfig = {"double_z": True, "mel_bins": 64, "z_channels": 8, "resolution": 256, "in_channels": 2, "out_ch": 2, "ch": 8, "ch_mult": [1, 2, 4],
                "num_res_blocks": 1, "attn_resolutions": [], "dropout": 0.0, "mid_block_add_attention": False, "norm_type": "pixel", "causality_axis": "height"}
    config = {"audio_vae": {"model": {"params": {"ddconfig": ddconfig, "sampling_rate": 16000}}, "preprocessing": {"stft": {"filter_length": 1024, "hop_length": 160}}},
              "vocoder": {"upsample_rates": [5, 4, 2, 2, 2], "upsample_initial_channel": 32, "output_sample_rate": 16000}}
    metadata = {"config": json.dumps(config)}
    model = random_weights(comfy.ldm.lightricks.vae.audio_vae.AudioVAE(metadata))
    return comfy.sd.VAE(sd=model.state_dict(), metadata=metadata, device=CPU)


def test_ltx_audio_vae_tiles_along_time(monkeypatch):
    vae = ltx_audio_vae()
    latent = {"samples": torch.randn(1, 8, 200, 16, generator=torch.Generator().manual_seed(0))}
    decoded = VAEDecodeAudio.execute(vae, latent)[0]["waveform"]
    decoded = decoded[..., :797 * 160]  # this vocoder adds 32 samples
    for tile_size in (96, 512):
        tiled = VAEDecodeAudioTiled.execute(vae, latent, tile_size, 32)[0]["waveform"]
        assert tiled.shape == decoded.shape
        assert torch.nn.functional.mse_loss(tiled, decoded) < 0.01 * decoded.var()
    without_overlap = VAEDecodeAudioTiled.execute(vae, latent, 96, 0)[0]["waveform"]
    assert without_overlap.shape == decoded.shape and without_overlap.isfinite().all()
    oom_once(monkeypatch, vae, "decode")
    assert VAEDecodeAudio.execute(vae, latent)[0]["waveform"].shape == decoded.shape

    oom_once(monkeypatch, vae, "encode")
    with pytest.raises(RuntimeError, match="Not enough memory"):
        VAEEncodeAudio.execute(vae, {"waveform": torch.zeros(1, 2, 44100), "sample_rate": 44100})


def test_background_removal_loads_one_frame_at_a_time(monkeypatch):
    class Model(torch.nn.Module):
        def __init__(self, dtype, device, operations):
            super().__init__()

        def forward(self, pixel_values):
            return pixel_values.mean(dim=1, keepdim=True)

    preprocess = comfy.clip_model.clip_preprocess
    batches = []

    def record(image, **kwargs):
        batches.append(image.shape[0])
        return preprocess(image, **kwargs)
    monkeypatch.setattr(comfy.clip_model, "clip_preprocess", record)
    model = comfy.bg_removal_model.BackgroundRemovalModel(Model, [torch.float32])
    image = torch.rand(3, 40, 60, 3)
    masks = model.encode_image(image, 32)
    assert batches == [1, 1, 1]
    pixels = preprocess(image, size=32, mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225], crop=False)
    expected = torch.nn.functional.interpolate(pixels.mean(dim=1, keepdim=True), size=(40, 60), mode="bicubic").sigmoid()[:, 0]
    assert torch.allclose(masks, expected, atol=1e-6)


def test_audio_encoder_output_leaves_the_load_device(monkeypatch):
    class Model(torch.nn.Module):
        def forward(self, audio):
            return audio, (audio, audio * 2)

    encoder = object.__new__(comfy.audio_encoders.audio_encoders.AudioEncoderModel)
    encoder.model, encoder.patcher, encoder.load_device, encoder.model_sample_rate = Model(), None, CPU, 16000
    monkeypatch.setattr(comfy.model_management, "load_model_gpu", lambda patcher: None)
    monkeypatch.setattr(comfy.model_management, "intermediate_device", lambda: torch.device("meta"))
    out = encoder.encode_audio(torch.rand(1, 2, 100), 16000)
    assert out["encoded_audio"].is_meta
    assert [x.is_meta for x in out["encoded_audio_all_layers"]] == [True, True]


def test_ltx_audio_encode_keeps_the_whole_waveform(monkeypatch):
    vae = ltx_audio_vae()
    waveform = torch.rand(1, 2, 22050 + 123)
    seen = []
    monkeypatch.setattr(vae.first_stage_model, "encode", lambda x: seen.append(x.clone()) or torch.zeros(1, 8, 13, 16))
    VAEEncodeAudio.execute(vae, {"waveform": waveform, "sample_rate": 44100})
    assert torch.equal(seen[0], waveform)


def test_cogvideox_vae_decodes_even_latent_lengths_to_4t_minus_3_frames(monkeypatch):
    small = functools.partial(comfy.ldm.cogvideo.vae.AutoencoderKLCogVideoX, block_out_channels=(8, 8, 8, 8), layers_per_block=1, groups=4)
    model = random_weights(small(latent_channels=16), std=0.2)
    monkeypatch.setattr(comfy.ldm.cogvideo.vae, "AutoencoderKLCogVideoX", small)
    vae = comfy.sd.VAE(sd=model.state_dict(), dtype=torch.float32, device=CPU)

    samples = torch.randn(1, 16, 12, 2, 2, generator=torch.Generator().manual_seed(0))
    decoded = vae.decode(samples)[0]
    assert decoded.shape[0] == 45
    assert torch.equal(nodes.VAEDecodeTiled().decode(vae, {"samples": samples}, 64, 0, 64, 8)[0], decoded)
    # tiles of 8 latents, the first one covers the first 29 frames
    tiled = nodes.VAEDecodeTiled().decode(vae, {"samples": samples}, 64, 0, 32, 8)[0]
    shifted = (tiled[3:21] - decoded[:18]).abs().mean()
    assert (tiled[:21] - decoded[:21]).abs().mean() < 0.1 * shifted


def test_minimax_h3_tae_is_not_tiled_in_time(monkeypatch):
    vae = video_tae(24)
    samples = torch.randn(1, 24, 27, 2, 2, generator=torch.Generator().manual_seed(0))
    decoded = vae.decode(samples)[0]
    assert torch.equal(nodes.VAEDecodeTiled().decode(vae, {"samples": samples}, 512, 64, 64, 8)[0], decoded)
    encoded = vae.encode(decoded)
    assert torch.equal(nodes.VAEEncodeTiled().encode(vae, decoded, 512, 64, 64, 8)[0]["samples"], encoded)

    oom_once(monkeypatch, vae, "decode")
    monkeypatch.setattr(vae, "memory_used_decode", lambda shape, dtype: shape[2] * 2**50)
    assert torch.equal(vae.clone().decode(samples)[0], decoded)


def test_supir_control_is_known_to_the_model_patcher():
    control = comfy.model_patcher.ModelPatcher(torch.nn.Linear(1, 1), CPU, CPU)
    control.model.control_model = lambda *args: [torch.ones(1)] * 10
    adapters = [lambda c, h, h_ori=None, control_scale=1: h] * 12
    model = comfy.model_patcher.ModelPatcher(torch.nn.Linear(1, 1), CPU, CPU)
    patch = SUPIRPatch(control, adapters, torch.ones(1, 4, 2, 2), 1.0, 1.0)
    patch.register(model)
    assert model.model_patches_models() == [control]

    patches = model.model_options["transformer_options"]["patches"]
    x = torch.ones(1, 4, 2, 2)
    patches["middle_block_after_patch"][0]({"h": x, "x": x, "timesteps": x, "context": x, "y": x, "transformer_options": {}})
    options = {"block": ("output", 0)}
    for block in range(9):
        assert patch.cached_features is not None
        patches["output_block_patch"][0](x, x, options)
        if block in (2, 5):
            patches["forward_timestep_embed_patch"][0][1](lambda h, output_shape: h, x, None, None, options, None)
    assert patch.cached_features is None


@pytest.mark.parametrize("length", [5, 17, 68, 70, 136, 200])
def test_stable_audio_3_window_attention_matches_the_full_mask(length):
    sa3 = comfy.ldm.audio.vae_sa3
    generator = torch.Generator().manual_seed(0)
    q, k, v = (torch.randn(2, 3, length, 8, generator=generator) for _ in range(3))
    mask = sa3._sliding_window_mask(length, 17, q.device, q.dtype)
    expected = sa3.optimized_attention(q, k, v, 3, mask=mask, skip_reshape=True)
    out = sa3._window_attention(q, k, v, 3, 17, skip_reshape=True)
    assert torch.allclose(out, expected, atol=1e-5)


def test_stable_audio_3_vae_does_not_attend_to_the_whole_clip(monkeypatch):
    sa3 = comfy.ldm.audio.vae_sa3
    block = random_weights(sa3.TransformerResamplingBlock(8, 32, 16, type="decoder", transformer_depth=1, dim_heads=16, sliding_window=[1, 1],
                                                          operations=comfy.ops.disable_weight_init))
    attention = sa3.optimized_attention
    keys = []

    def record(q, k, v, heads, **kwargs):
        keys.append(k.shape[2])
        return attention(q, k, v, heads, **kwargs)
    monkeypatch.setattr(sa3, "optimized_attention", record)
    assert block(torch.randn(1, 8, 40)).shape == (1, 32, 640)
    assert keys == [102, 102]


@pytest.mark.parametrize("key, model_class, method", [
    ("decoder.transformer_blocks.0.scale1", comfy.ldm.minimax.vae.MiniMaxH3VideoVAE, "encode_temporal"),
    ("decoder.up_blocks.2.upsamplers.0.upscale_conv.weight", comfy.ldm.seedvr.vae.VideoAutoencoderKLWrapper, "slicing_encode"),
])
def test_tiled_encode_leaves_the_clip_on_the_cpu(monkeypatch, key, model_class, method):
    monkeypatch.setattr(torch.nn.Module, "load_state_dict", lambda self, *args, **kwargs: ([], []))
    vae = comfy.sd.VAE(sd={key: torch.zeros(1), "encoder.down.5.block.0.nin_shortcut.weight": torch.zeros(1)}, dtype=torch.float32, device=CPU)
    assert isinstance(vae.first_stage_model, model_class)
    monkeypatch.setattr(comfy.model_management, "load_models_gpu", lambda *args, **kwargs: None)
    vae.device = torch.device("meta")

    class Reached(Exception):
        pass

    def encode(self, x, device=None):
        assert x.device == CPU
        assert (device or self.device) == vae.device
        raise Reached
    monkeypatch.setattr(model_class, method, encode)
    with pytest.raises(Reached):
        nodes.VAEEncodeTiled().encode(vae, torch.rand(5, 32, 32, 3), 512, 64)
