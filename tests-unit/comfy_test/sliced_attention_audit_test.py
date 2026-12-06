import torch

from comfy.cli_args import args as cli_args

if not torch.cuda.is_available():
    cli_args.cpu = True

import comfy.model_management as model_management
import comfy.ldm.modules.attention as attention
import comfy.ldm.modules.diffusionmodules.model as vae_model


def split_attention(monkeypatch, n, free):
    monkeypatch.setattr(model_management, "get_free_memory", lambda *a, **k: free)
    sizes = []
    original = attention.einsum

    def recorder(equation, a, b):
        if equation == 'b i d, b j d -> b i j':
            sizes.append(a.shape[1])
        return original(equation, a, b)

    monkeypatch.setattr(attention, "einsum", recorder)
    torch.manual_seed(0)
    q, k, v = (torch.randn(1, n, 16) for _ in range(3))
    return sizes, attention.attention_split(q, k, v, heads=2)


def vae_attention(monkeypatch, n, free):
    monkeypatch.setattr(model_management, "get_free_memory", lambda *a, **k: free)
    sizes = []
    original = torch.bmm

    def recorder(a, b):
        if a.shape[2] == 8:
            sizes.append(a.shape[1])
        return original(a, b)

    monkeypatch.setattr(torch, "bmm", recorder)
    torch.manual_seed(0)
    q = torch.randn(1, n, 8)
    k = torch.randn(1, 8, n)
    v = torch.randn(1, 8, n)
    return sizes, vae_model.slice_attention(q, k, v)


def test_f3_attention_split_slices_a_non_divisible_token_count(monkeypatch):
    _, reference = split_attention(monkeypatch, 4095, 1e12)
    sizes, out = split_attention(monkeypatch, 4095, 200e6)
    assert sizes == [1024, 1024, 1024, 1023]
    assert torch.allclose(out, reference, atol=1e-6, rtol=1e-5)


def test_f3_attention_split_divisible_token_count_unchanged(monkeypatch):
    sizes, _ = split_attention(monkeypatch, 4096, 200e6)
    assert sizes == [1024] * 4


def test_f3_vae_slice_attention_slices_a_non_divisible_token_count(monkeypatch):
    _, reference = vae_attention(monkeypatch, 4095, 1e12)
    sizes, out = vae_attention(monkeypatch, 4095, 50e6)
    assert sizes == [1024, 1024, 1024, 1023]
    assert torch.allclose(out, reference, atol=1e-6, rtol=1e-5)


def test_f3_vae_slice_attention_divisible_token_count_unchanged(monkeypatch):
    sizes, _ = vae_attention(monkeypatch, 4096, 50e6)
    assert sizes == [1024] * 4
