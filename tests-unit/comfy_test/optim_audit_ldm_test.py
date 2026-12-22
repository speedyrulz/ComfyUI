import gc
import weakref

import numpy as np
import pytest
import torch

from comfy.cli_args import args as cli_args

if not torch.cuda.is_available():
    cli_args.cpu = True

import comfy.ops
from comfy.ldm.chroma_radiance.layers import NerfEmbedder
from comfy.ldm.hidream.model import MOEFeedForwardSwiGLU
from comfy.ldm.triposplat.model import TimestepEmbedder
from comfy.ldm.triposplat.vae import LevelEmbedder
from comfy.ldm.wan.model import FramePackMotioner, sinusoidal_embedding_1d


class StopHere(Exception):
    pass


def record_arange(monkeypatch):
    calls = []
    real = torch.arange

    def arange(*args, **kwargs):
        calls.append(kwargs)
        return real(*args, **kwargs)

    monkeypatch.setattr(torch, "arange", arange)
    return calls


def test_wan_sinusoidal_embedding_matches_reference_and_allocates_on_device(monkeypatch):
    position = torch.arange(7)
    dim = 16
    half = dim // 2
    p = position.type(torch.float32)
    sinusoid = torch.outer(p, torch.pow(10000, -torch.arange(half).to(p).div(half)))
    ref = torch.cat([torch.cos(sinusoid), torch.sin(sinusoid)], dim=1)
    calls = record_arange(monkeypatch)
    out = sinusoidal_embedding_1d(dim, position)
    assert torch.equal(out, ref)
    assert all("device" in kwargs for kwargs in calls)


@pytest.mark.parametrize("cls,name,max_period", [(TimestepEmbedder, "timestep_embedding", 10000), (LevelEmbedder, "level_embedding", 1024)])
def test_triposplat_embedding_matches_reference_and_allocates_on_device(monkeypatch, cls, name, max_period):
    t = torch.tensor([0.0, 0.3, 1.0])
    dim = 33
    half = dim // 2
    freqs = torch.exp(-np.log(max_period) * torch.arange(start=0, end=half, dtype=torch.float32) / half)
    args = t[:, None].float() * freqs[None]
    if name == "level_embedding":
        args = args * 2 * torch.pi
    ref = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
    ref = torch.cat([ref, torch.zeros_like(ref[:, :1])], dim=-1)
    calls = record_arange(monkeypatch)
    out = getattr(cls, name)(t, dim)
    assert torch.equal(out, ref)
    assert all("device" in kwargs for kwargs in calls)


def test_wan_frame_packer_allocates_padding_on_target_device(monkeypatch):
    packer = FramePackMotioner(inner_dim=8, num_heads=2, zip_frame_buckets=[1, 2, 4], operations=comfy.ops.disable_weight_init)
    motion = torch.randn(1, 16, 3, 4, 4, dtype=torch.bfloat16)
    calls = []

    def zeros(*args, **kwargs):
        calls.append(kwargs)
        raise StopHere

    monkeypatch.setattr(torch, "zeros", zeros)
    with pytest.raises(StopHere):
        packer(motion, None)
    assert calls[0]["device"] == motion.device
    assert calls[0]["dtype"] == motion.dtype


def test_nerf_embedder_is_not_kept_alive_and_output_unchanged():
    torch.manual_seed(0)
    embedder = NerfEmbedder(3, 12, max_freqs=4, dtype=torch.float32, device="cpu", operations=comfy.ops.disable_weight_init)
    for p in embedder.parameters():
        p.data.normal_()
    x = torch.randn(3, 16, 3)
    out = embedder(x)
    dct = embedder.fetch_pos(4, x.device, torch.float32)
    ref = embedder.embedder(torch.cat((x, dct.repeat(3, 1, 1)), dim=-1))
    assert torch.equal(out, ref)
    ref_module = weakref.ref(embedder)
    del embedder
    gc.collect()
    assert ref_module() is None


def test_hidream_moe_matches_reference_forward():
    torch.manual_seed(0)
    moe = MOEFeedForwardSwiGLU(16, 32, 4, 2, dtype=torch.float32, device="cpu", operations=comfy.ops.disable_weight_init).eval()
    for p in moe.parameters():
        p.data.normal_(std=0.2)
    x = torch.randn(2, 5, 16)

    wtype = x.dtype
    identity = x
    topk_idx, topk_weight, _ = moe.gate(x)
    flat = x.view(-1, 16).repeat_interleave(2, dim=0)
    flat_idx = topk_idx.view(-1)
    y = torch.empty_like(flat, dtype=wtype)
    for i, expert in enumerate(moe.experts):
        y[flat_idx == i] = expert(flat[flat_idx == i]).to(dtype=wtype)
    y = (y.view(*topk_weight.shape, -1) * topk_weight.unsqueeze(-1)).sum(dim=1).view(*x.shape)
    ref = y + moe.shared_experts(identity)

    assert torch.equal(moe(x), ref)
    assert not hasattr(moe, "moe_infer")
