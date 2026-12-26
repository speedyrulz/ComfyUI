import pytest
import torch

from comfy.cli_args import args as cli_args

if not torch.cuda.is_available():
    cli_args.cpu = True

import comfy.model_patcher  # noqa: E402
import comfy.sample  # noqa: E402
import comfy.supported_models  # noqa: E402
from comfy_extras import nodes_easycache as ne  # noqa: E402
from comfy_extras.nodes_model_advanced import ModelSamplingSD3  # noqa: E402

CPU = torch.device("cpu")
WAN = dict(image_model="wan2.1", model_type="t2v", dim=48, ffn_dim=96, num_heads=2, num_layers=2, patch_size=(1, 2, 2), freq_dim=32,
           window_size=(-1, -1), qk_norm=True, cross_attn_norm=True, eps=1e-6, text_dim=32, in_dim=16, out_dim=16)


def build(config, unet_config, scale):
    config = config(dict(unet_config))
    config.set_inference_dtype(torch.float32, None)
    model = config.get_model({}, "", device=CPU)
    gen = torch.Generator().manual_seed(0)
    for name, p in model.diffusion_model.named_parameters():
        p.data = torch.ones_like(p) if p.ndim < 2 and "norm" in name else torch.randn(p.shape, generator=gen) * scale
    return comfy.model_patcher.ModelPatcher(model, load_device=CPU, offload_device=CPU)


@pytest.fixture
def wan():
    return build(comfy.supported_models.WAN21_T2V, WAN, 0.08)


def cond(seed):
    return [[torch.randn(1, 5, 32, generator=torch.Generator().manual_seed(seed)), {}]]


def latent(frames=2, size=8):
    return torch.zeros(1, 16, frames, size, size)


def sample(patcher, samples, positive=None, negative=None, steps=12, sampler="euler"):
    noise = comfy.sample.prepare_noise(samples, 1)
    return comfy.sample.sample(patcher, noise, steps, 3.0, sampler, "simple", positive or cond(1), negative or cond(2), samples,
                               disable_pbar=True, seed=1)


def easy(patcher, threshold=0.3):
    return ne.EasyCacheNode.execute(patcher, threshold, 0.1, 0.95, False).result[0]


def lazy(patcher, threshold=0.3):
    return ne.LazyCacheNode.execute(patcher, threshold, 0.1, 0.95, False).result[0]


@pytest.mark.parametrize("node", [easy, lazy])
def test_first_run_uses_the_patched_model_sampling(wan, node):
    # the shift patch is only applied to the model when the first run loads it
    patcher = node(ModelSamplingSD3().patch(wan, 1.0)[0])
    assert torch.equal(sample(patcher, latent()), sample(patcher, latent()))


@pytest.mark.parametrize("first, last", [(easy, lazy), (lazy, easy), (easy, easy)])
def test_last_cache_node_replaces_an_earlier_one(wan, first, last):
    assert torch.equal(sample(last(first(wan)), latent()), sample(last(wan), latent()))
