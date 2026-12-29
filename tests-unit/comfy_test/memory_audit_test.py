import threading

import numpy as np
import pytest
import torch
from PIL import Image
from torch.multiprocessing.reductions import StorageWeakRef
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_flatten

from comfy.cli_args import args as cli_args

if not torch.cuda.is_available():
    cli_args.cpu = True

import comfy.ldm.lightricks.vae.causal_video_autoencoder as cva  # noqa: E402
import comfy.model_management  # noqa: E402
import comfy.sd  # noqa: E402
import comfy.sd1_clip  # noqa: E402
import comfy.utils  # noqa: E402
import nodes  # noqa: E402
from comfy_extras import nodes_post_processing  # noqa: E402
from comfy.ldm.lightricks.vae.causal_conv3d import CausalConv3d  # noqa: E402
from comfy.text_encoders.lt import LTXAVTEModel  # noqa: E402
from comfy.weight_adapter.loha import LoHaAdapter  # noqa: E402
from comfy.weight_adapter.lora import LoRAAdapter  # noqa: E402

MB = 1024 ** 2


class PeakTracker(TorchDispatchMode):
    def __init__(self):
        super().__init__()
        self.live = {}
        self.peak = 0

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))
        for t in tree_flatten(out)[0]:
            if isinstance(t, torch.Tensor):
                s = t.untyped_storage()
                self.live.setdefault(s._cdata, (StorageWeakRef(s), s.nbytes()))
        self.live = {k: v for k, v in self.live.items() if not v[0].expired()}
        self.peak = max(self.peak, sum(v[1] for v in self.live.values()))
        return out


def _nbytes(t):
    return t.numel() * t.element_size()


def _vae():
    config = {'params': {'embed_dim': 4, 'ddconfig': {'double_z': True, 'z_channels': 4, 'resolution': 256, 'in_channels': 3, 'out_ch': 3, 'ch': 32, 'ch_mult': [1, 2, 4, 4], 'num_res_blocks': 1, 'attn_resolutions': [], 'dropout': 0.0}}}
    return comfy.sd.VAE(sd={}, config=config, dtype=torch.float32)


def test_vae_decode_does_not_copy_output_twice():
    vae = _vae()
    shape = (1, 3, 512, 512)
    vae.first_stage_model.decode = lambda samples, **kwargs: torch.linspace(-2.0, 2.0, 3 * 512 * 512).reshape(shape).to(torch.bfloat16)
    expected = torch.linspace(-2.0, 2.0, 3 * 512 * 512).reshape(shape).to(torch.bfloat16).float().add_(1.0).div_(2.0).clamp_(0.0, 1.0).movedim(1, -1)
    samples = torch.zeros(1, 4, 64, 64)
    vae.decode(samples)
    with PeakTracker() as tracker:
        out = vae.decode(samples)
    assert torch.equal(out, expected)
    assert tracker.peak < 1.75 * _nbytes(expected), tracker.peak / _nbytes(expected)


def test_vae_process_input_has_one_temporary():
    vae = _vae()
    x = torch.rand(4, 3, 256, 256)
    with PeakTracker() as tracker:
        out = vae.process_input(x)
    assert torch.equal(out, x * 2.0 - 1.0)
    assert tracker.peak < 1.5 * _nbytes(x), tracker.peak / _nbytes(x)


def _lora_inputs(rank=4, size=1024):
    gen = torch.Generator().manual_seed(0)
    return torch.randn(size, rank, generator=gen), torch.randn(rank, size, generator=gen), torch.randn(size, size, generator=gen)


def test_lora_calculate_weight_scales_diff_in_place():
    mat1, mat2, weight = _lora_inputs()
    adapter = LoRAAdapter(set(), (mat1, mat2, 2.0, None, None, None))
    expected = weight.clone()
    expected += (0.7 * (2.0 / mat2.shape[0])) * torch.mm(mat1, mat2).reshape(weight.shape)
    with PeakTracker() as tracker:
        out = adapter.calculate_weight(weight, "k", 0.7, 1.0, None, lambda a: a)
    assert torch.equal(out, expected)
    assert tracker.peak < 2.5 * _nbytes(weight), tracker.peak / _nbytes(weight)


def test_loha_calculate_weight_scales_diff_in_place():
    gen = torch.Generator().manual_seed(1)
    w1a, w1b, w2a, w2b = (torch.randn(1024, 4, generator=gen), torch.randn(4, 1024, generator=gen), torch.randn(1024, 4, generator=gen), torch.randn(4, 1024, generator=gen))
    weight = torch.randn(1024, 1024, generator=gen)
    adapter = LoHaAdapter(set(), (w1a, w1b, 2.0, w2a, w2b, None, None, None))
    expected = weight.clone()
    expected += (0.7 * (2.0 / w1b.shape[0])) * (torch.mm(w1a, w1b) * torch.mm(w2a, w2b))
    with PeakTracker() as tracker:
        out = adapter.calculate_weight(weight, "k", 0.7, 1.0, None, lambda a: a)
    assert torch.equal(out, expected)
    assert tracker.peak < 4.5 * _nbytes(weight), tracker.peak / _nbytes(weight)


def _old_lanczos(samples, width, height):
    if samples.ndim == 4:
        samples = samples.squeeze(1) if samples.shape[1] == 1 else samples.movedim(1, -1)
    images = [Image.fromarray(np.clip(255. * image.cpu().numpy(), 0, 255).astype(np.uint8)) for image in samples]
    images = [image.resize((width, height), resample=Image.Resampling.LANCZOS) for image in images]
    images = [torch.from_numpy(t).movedim(-1, 0) if (t := np.array(image).astype(np.float32) / 255.0).ndim == 3 else torch.from_numpy(t) for image in images]
    result = torch.stack(images)
    return result.to(samples.device, samples.dtype)


@pytest.mark.parametrize("channels", [3, 1])
def test_lanczos_writes_frames_into_one_result(channels, monkeypatch):
    monkeypatch.setattr(comfy.utils, "hasattr", lambda *args: False, raising=False)  # take the Pillow path used before PyTorch 2.12
    samples = torch.rand(16, channels, 32, 32, generator=torch.Generator().manual_seed(2))
    expected = _old_lanczos(samples, 96, 96)
    with PeakTracker() as tracker:
        out = comfy.utils.lanczos(samples, 96, 96)
    assert torch.equal(out, expected)
    assert tracker.peak < 1.5 * _nbytes(expected), tracker.peak / _nbytes(expected)


class _StubClip(comfy.sd1_clip.ClipTokenWeightEncoder):
    special_tokens = {"start": 1, "end": 2, "pad": 0}

    def __init__(self, out):
        self.out = out

    def encode(self, tokens):
        return self.out, None


def test_encode_token_weights_single_section_is_not_copied():
    out = torch.randn(1, 3, 8)
    cond, _ = _StubClip(out).encode_token_weights([[(1, 1.0), (5, 1.0), (2, 1.0)]])
    assert cond.untyped_storage().data_ptr() == out.untyped_storage().data_ptr()
    assert torch.equal(cond, out)


def test_encode_token_weights_with_weights_unchanged():
    out = torch.randn(2, 3, 8)
    z = out[0:1].clone()
    z_empty = out[-1].clone()
    cond, _ = _StubClip(out).encode_token_weights([[(1, 1.0), (5, 0.5), (2, 1.0)]])
    for j, weight in enumerate((1.0, 0.5, 1.0)):
        if weight != 1.0:
            z[0][j] = (z[0][j] - z_empty[j]) * weight + z_empty[j]
    assert torch.equal(cond, z)


class _StubGemma:
    def __init__(self, make_out):
        self.make_out = make_out

    def encode_token_weights(self, token_weight_pairs):
        return self.make_out(), None, {"attention_mask": torch.ones(1, 10, dtype=torch.long)}


def test_ltxav_single_linear_normalisation():
    te = LTXAVTEModel.__new__(LTXAVTEModel)
    torch.nn.Module.__init__(te)
    te.text_encoder_key = "gemma3_12b"
    te.execution_device = torch.device("cpu")  # None picks bf16 when there is a GPU
    te.text_projection_type = "single_linear"
    te.compat_mode = False
    te.text_embedding_projection = torch.nn.Identity()
    shape = (1, 8, 10, 256)
    x = torch.randn(shape, generator=torch.Generator().manual_seed(3)).movedim(1, -1)
    te.gemma3_12b = _StubGemma(lambda: torch.randn(shape, generator=torch.Generator().manual_seed(3)))
    expected = 8.0 * (x - x.mean(dim=(1, 2), keepdim=True)) / (x.amax(dim=(1, 2), keepdim=True) - x.amin(dim=(1, 2), keepdim=True) + 1e-6)
    expected = expected.reshape((expected.shape[0], expected.shape[1], -1))
    del x
    with PeakTracker() as tracker:
        cond, _, _ = te.encode_token_weights({"gemma3_12b": []})
    assert torch.equal(cond, expected)
    assert tracker.peak < 2.5 * _nbytes(expected), tracker.peak / _nbytes(expected)


def test_causal_conv3d_cache_does_not_pin_input():
    for kernel, stride, frames in ((3, 1, 8), (2, 2, 7)):
        conv = CausalConv3d(4, 4, kernel_size=kernel, stride=stride)
        conv(torch.randn(1, 4, frames, 6, 6))
        cache = conv.temporal_cache_state[threading.get_ident()][0]
        assert cache.untyped_storage().nbytes() == _nbytes(cache)


def test_add_exchange_cache_does_not_pin_new_input():
    dest = torch.zeros(1, 2, 2, 3, 3)
    new_input = torch.randn(1, 2, 5, 3, 3)
    tail = new_input[:, :, 2:].clone()
    cache = cva.add_exchange_cache(dest, None, new_input)
    assert torch.equal(cache, tail)
    assert torch.equal(dest, new_input[:, :, :2])
    assert cache.untyped_storage().nbytes() == _nbytes(cache)
    assert cva.add_exchange_cache(torch.zeros(1, 2, 2, 3, 3), None, torch.randn(1, 2, 2, 3, 3)) is None


def _small_video_vae():
    config = cva.VideoVAE.get_default_config(None, 2)
    config["decoder_base_channels"] = 8
    gen = torch.Generator().manual_seed(0)
    vae = cva.VideoVAE(version=2, config=config).eval().requires_grad_(False)
    for p in vae.parameters():
        p.copy_(torch.randn(p.shape, generator=gen) * 0.05)
    vae.per_channel_statistics.get_buffer("std-of-means").fill_(1.0)
    vae.per_channel_statistics.get_buffer("mean-of-means").fill_(0.0)
    return vae


def test_video_vae_decode_chunk_caches_do_not_pin_chunks(monkeypatch):
    vae = _small_video_vae()
    latent = torch.randn(1, 128, 9, 6, 8, generator=torch.Generator().manual_seed(1))
    monkeypatch.setattr(cva, "get_max_chunk_size", lambda device: 4 * MB)
    torch.manual_seed(5)
    with PeakTracker() as tracker:
        vae.decode(latent)
    assert tracker.peak < 100 * MB, tracker.peak / MB


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
def test_empty_image(monkeypatch, dtype):
    monkeypatch.setattr(comfy.model_management, "intermediate_dtype", lambda: dtype)
    color = 0xFF8040
    r = torch.full([2, 192, 256, 1], ((color >> 16) & 0xFF) / 0xFF, dtype=dtype)
    g = torch.full([2, 192, 256, 1], ((color >> 8) & 0xFF) / 0xFF, dtype=dtype)
    b = torch.full([2, 192, 256, 1], ((color) & 0xFF) / 0xFF, dtype=dtype)
    expected = torch.cat((r, g, b), dim=-1)
    with PeakTracker() as tracker:
        out = nodes.EmptyImage().generate(256, 192, 2, color)[0]
    assert out.dtype == dtype and torch.equal(out, expected)
    assert tracker.peak < 1.5 * _nbytes(expected), tracker.peak / _nbytes(expected)


def test_image_pad_for_outpaint_fills_in_one_step():
    image = torch.rand(1, 128, 128, 3, generator=torch.Generator().manual_seed(4))
    expected = torch.ones((1, 128 + 64 + 64, 128 + 64 + 64, 3), dtype=torch.float32) * 0.5
    expected[:, 64:64 + 128, 64:64 + 128, :] = image
    with PeakTracker() as tracker:
        out = nodes.ImagePadForOutpaint().expand_image(image, 64, 64, 64, 64, 0)[0]
    assert torch.equal(out, expected)
    assert tracker.peak < 1.5 * _nbytes(expected), tracker.peak / _nbytes(expected)


@pytest.mark.parametrize("shape", [(16, 128, 160, 3), (16, 128, 160)], ids=["image", "mask"])
@pytest.mark.parametrize("node", ["blur", "sharpen"])
def test_blur_and_sharpen_filter_one_frame_at_a_time(node, shape, monkeypatch):
    monkeypatch.setattr(comfy.model_management, "get_torch_device", lambda: torch.device("cpu"))
    image = torch.rand(shape, generator=torch.Generator().manual_seed(6))
    x = image.movedim(-1, 1) if image.ndim == 4 else image.unsqueeze(1)
    kernel = nodes_post_processing.gaussian_kernel(5, 1.0)
    if node == "sharpen":
        kernel = kernel * -10.0
        kernel[2, 2] = kernel[2, 2] - kernel.sum() + 1.0
    kernel = kernel.repeat(x.shape[1], 1, 1).unsqueeze(1)
    expected = torch.nn.functional.conv2d(torch.nn.functional.pad(x, (2,) * 4, "reflect"), kernel, padding=2, groups=x.shape[1])[:, :, 2:-2, 2:-2]
    if node == "sharpen":
        expected = expected.clamp(0, 1)
    expected = expected.movedim(1, -1) if image.ndim == 4 else expected.squeeze(1)

    with PeakTracker() as tracker:
        if node == "blur":
            out = nodes_post_processing.Blur.execute(image, 2, 1.0).result[0]
        else:
            out = nodes_post_processing.Sharpen.execute(image, 2, 1.0, 1.0).result[0]
    assert torch.allclose(out, expected, rtol=0, atol=2e-5)
    # the sliced input and the output, plus one frame's temporaries
    assert tracker.peak < 2.5 * _nbytes(image), tracker.peak / _nbytes(image)
