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
