from types import SimpleNamespace

import pytest
import torch

from comfy.cli_args import args as cli_args

if not torch.cuda.is_available():
    cli_args.cpu = True

from comfy.ldm.flux.layers import EmbedND
from comfy.ldm.chroma.model import Chroma
from comfy.ldm.chroma_radiance.model import ChromaRadiance
from comfy.ldm.flux.controlnet import ControlNetFlux
from comfy.ldm.qwen_image.model import QwenImageTransformer2DModel
from comfy.ldm.wan.model import WanModel
from comfy.ldm.wan.model_wandancer import WanDancerModel
from comfy.ldm.wan.uni3c import WanUni3CControlnet

BF16 = torch.bfloat16


class Captured(Exception):
    pass


def capture_ids(*args, **kwargs):
    raise Captured(args)


def old_grid_ids(h_len, w_len, dtype, bs=1):
    ids = torch.zeros((h_len, w_len, 3), dtype=dtype)
    ids[:, :, 1] = ids[:, :, 1] + torch.linspace(0, h_len - 1, steps=h_len, dtype=dtype).unsqueeze(1)
    ids[:, :, 2] = ids[:, :, 2] + torch.linspace(0, w_len - 1, steps=w_len, dtype=dtype).unsqueeze(0)
    return ids.reshape(1, -1, 3).repeat(bs, 1, 1)


def grid_forward_ids(fn, shape, ctx_len=4, **stub):
    x = torch.zeros(shape, dtype=BF16)
    context = torch.zeros(1, ctx_len, 8, dtype=BF16)
    with pytest.raises(Captured) as e:
        fn(x, context)
    return e.value.args[0]


def chroma_ids(shape, ctx_len=4):
    stub = SimpleNamespace(patch_size=2, forward_orig=capture_ids)
    args = grid_forward_ids(lambda x, c: Chroma._forward(stub, x, torch.zeros(1), c, None), shape, ctx_len)
    return args[1], args[3]


def controlnet_ids(shape, ctx_len=4):
    stub = SimpleNamespace(latent_input=True, mistoline=False, forward_orig=capture_ids)
    x = torch.zeros(shape, dtype=BF16)
    hint = torch.zeros(shape, dtype=BF16)
    with pytest.raises(Captured) as e:
        ControlNetFlux.forward(stub, x, torch.zeros(1), torch.zeros(1, ctx_len, 8, dtype=BF16), hint=hint)
    return e.value.args[0][0 + 1], e.value.args[0][4]


def radiance_ids(shape, ctx_len=4, sequential=True):
    stub = SimpleNamespace(patch_size=2, forward_orig=capture_ids)
    stub.radiance_get_override_params = lambda options: SimpleNamespace(use_sequential_txt_ids=sequential)
    args = grid_forward_ids(lambda x, c: ChromaRadiance._forward(stub, x, torch.zeros(1), c, None), shape, ctx_len)
    return args[1], args[3]


@pytest.mark.parametrize("get_ids", [chroma_ids, controlnet_ids, radiance_ids])
def test_d3_grid_ids_unchanged_up_to_256_and_exact_above(get_ids):
    img_ids, txt_ids = get_ids((1, 4, 8, 20))
    assert torch.equal(img_ids.float(), old_grid_ids(4, 10, BF16).float())
    img_ids, txt_ids = get_ids((1, 4, 4, 2 * 300))
    assert img_ids.dtype == torch.float32
    assert torch.equal(img_ids[0, :300, 2], torch.arange(300, dtype=torch.float32))
    assert not torch.equal(old_grid_ids(2, 300, BF16)[0, :300, 2].float(), torch.arange(300, dtype=torch.float32))


def test_d3_chroma_family_pe_unchanged_up_to_256():
    embedder = EmbedND(dim=32, theta=10000, axes_dim=[8, 12, 12])
    for get_ids in (chroma_ids, controlnet_ids, radiance_ids):
        img_ids, txt_ids = get_ids((1, 4, 8, 20))
        new_pe = embedder(torch.cat((txt_ids, img_ids), dim=1))
        old_pe = embedder(torch.cat((torch.zeros_like(txt_ids).to(BF16) if not txt_ids.any() else txt_ids, old_grid_ids(4, 10, BF16)), dim=1))
        assert new_pe.dtype == old_pe.dtype == torch.float32
        assert torch.equal(new_pe, old_pe)


def test_d3_radiance_sequential_txt_ids_exact_above_256():
    _, txt_ids = radiance_ids((1, 4, 4, 8), ctx_len=300)
    assert torch.equal(txt_ids[0, :, 0], torch.arange(300, dtype=torch.float32))
    _, txt_ids = radiance_ids((1, 4, 4, 8), ctx_len=200)
    assert torch.equal(txt_ids[0, :, 0], torch.arange(200, dtype=torch.float32))
    _, txt_ids = radiance_ids((1, 4, 4, 8), ctx_len=300, sequential=False)
    assert not txt_ids.any()


def old_qwen_ids(patch_size, x, index=0, h_offset=0, w_offset=0):
    bs, c, t, h, w = x.shape
    t_len = t
    h_len = ((h + (patch_size // 2)) // patch_size)
    w_len = ((w + (patch_size // 2)) // patch_size)
    h_offset = ((h_offset + (patch_size // 2)) // patch_size)
    w_offset = ((w_offset + (patch_size // 2)) // patch_size)
    img_ids = torch.zeros((t_len, h_len, w_len, 3))
    if t_len > 1:
        img_ids[:, :, :, 0] = img_ids[:, :, :, 0] + torch.linspace(0, t_len - 1, steps=t_len, dtype=x.dtype).unsqueeze(1).unsqueeze(1)
    else:
        img_ids[:, :, :, 0] = img_ids[:, :, :, 0] + index
    img_ids[:, :, :, 1] = img_ids[:, :, :, 1] + torch.linspace(h_offset, h_len - 1 + h_offset, steps=h_len, dtype=x.dtype).unsqueeze(1).unsqueeze(0) - (h_len // 2)
    img_ids[:, :, :, 2] = img_ids[:, :, :, 2] + torch.linspace(w_offset, w_len - 1 + w_offset, steps=w_len, dtype=x.dtype).unsqueeze(0).unsqueeze(0) - (w_len // 2)
    return img_ids.reshape(bs, -1, 3)


def qwen_ids(x, **kwargs):
    return QwenImageTransformer2DModel.process_img(SimpleNamespace(patch_size=2), x, **kwargs)[1]


def test_d3_qwen_ids_unchanged_up_to_256():
    embedder = EmbedND(dim=32, theta=10000, axes_dim=[8, 12, 12])
    for kwargs in ({}, {"index": 1}, {"h_offset": 64, "w_offset": 128}):
        for shape in ((1, 4, 1, 16, 24), (1, 4, 3, 16, 24)):
            x = torch.zeros(shape, dtype=BF16)
            new = qwen_ids(x, **kwargs)
            old = old_qwen_ids(2, x, **kwargs)
            assert new.dtype == old.dtype == torch.float32
            assert torch.equal(new, old)
            assert torch.equal(embedder(new), embedder(old))


def test_d3_qwen_ids_exact_above_256():
    x = torch.zeros((1, 4, 1, 4, 2 * 600), dtype=BF16)
    new = qwen_ids(x)
    assert new.dtype == torch.float32
    assert torch.equal(new[0, :600, 2], torch.arange(600, dtype=torch.float32) - 300)
    assert not torch.equal(old_qwen_ids(2, x)[0, :600, 2], torch.arange(600, dtype=torch.float32) - 300)


def wan_stub(patch_size=(1, 2, 2)):
    stub = SimpleNamespace(patch_size=patch_size, dim=48, num_heads=2)
    stub.rope_embedder = EmbedND(dim=24, theta=10000.0, axes_dim=[8, 8, 8])
    return stub


def old_wan_freqs(stub, t, h, w, t_start=0, device=None, dtype=None, transformer_options={}):
    patch_size = stub.patch_size
    t_len = ((t + (patch_size[0] // 2)) // patch_size[0])
    h_len = ((h + (patch_size[1] // 2)) // patch_size[1])
    w_len = ((w + (patch_size[2] // 2)) // patch_size[2])
    steps_t, steps_h, steps_w = t_len, h_len, w_len
    h_start = 0
    w_start = 0
    rope_options = transformer_options.get("rope_options", None)
    if rope_options is not None:
        t_len = (t_len - 1.0) * rope_options.get("scale_t", 1.0) + 1.0
        h_len = (h_len - 1.0) * rope_options.get("scale_y", 1.0) + 1.0
        w_len = (w_len - 1.0) * rope_options.get("scale_x", 1.0) + 1.0
        t_start += rope_options.get("shift_t", 0.0)
        h_start += rope_options.get("shift_y", 0.0)
        w_start += rope_options.get("shift_x", 0.0)
    img_ids = torch.zeros((steps_t, steps_h, steps_w, 3), device=device, dtype=dtype)
    img_ids[:, :, :, 0] = img_ids[:, :, :, 0] + torch.linspace(t_start, t_start + (t_len - 1), steps=steps_t, device=device, dtype=dtype).reshape(-1, 1, 1)
    img_ids[:, :, :, 1] = img_ids[:, :, :, 1] + torch.linspace(h_start, h_start + (h_len - 1), steps=steps_h, device=device, dtype=dtype).reshape(1, -1, 1)
    img_ids[:, :, :, 2] = img_ids[:, :, :, 2] + torch.linspace(w_start, w_start + (w_len - 1), steps=steps_w, device=device, dtype=dtype).reshape(1, 1, -1)
    img_ids = img_ids.reshape(1, -1, img_ids.shape[-1])
    return stub.rope_embedder(img_ids).movedim(1, 2)


def wan_freqs(stub, *args, **kwargs):
    return WanModel.rope_encode(stub, *args, device=torch.device("cpu"), dtype=BF16, **kwargs)


def test_d3_wan_rope_unchanged_up_to_256_for_integer_positions():
    stub = wan_stub()
    for args, kwargs in (((21, 64, 64), {}), ((33, 200, 400), {}), ((21, 64, 64), {"t_start": 30}), ((21, 64, 64), {"transformer_options": {"rope_options": {"shift_t": 3.0, "shift_x": 10.0}}})):
        new = wan_freqs(stub, *args, **kwargs)
        old = old_wan_freqs(stub, *args, device=torch.device("cpu"), dtype=BF16, **kwargs)
        assert new.dtype == old.dtype == torch.float32
        assert torch.equal(new, old)


def test_d3_wan_rope_exact_above_256():
    stub = wan_stub()
    new = wan_freqs(stub, 1, 4, 2 * 300)
    old = old_wan_freqs(stub, 1, 4, 2 * 300, device=torch.device("cpu"), dtype=BF16)
    exact = old_wan_freqs(stub, 1, 4, 2 * 300, device=torch.device("cpu"), dtype=torch.float32)
    assert torch.equal(new, exact)
    assert not torch.equal(old, exact)


def test_d3_wan_rope_fractional_scale_uses_float32_positions():
    stub = wan_stub()
    options = {"rope_options": {"scale_x": 0.3, "scale_y": 0.3}}
    new = wan_freqs(stub, 1, 16, 40, transformer_options=options)
    exact = old_wan_freqs(stub, 1, 16, 40, device=torch.device("cpu"), dtype=torch.float32, transformer_options=options)
    assert torch.equal(new, exact)
    assert not torch.equal(old_wan_freqs(stub, 1, 16, 40, device=torch.device("cpu"), dtype=BF16, transformer_options=options), exact)


def old_wandancer_freqs(stub, t, h, w, fps, dtype, t_start=0):
    t_len = ((t + (stub.patch_size[0] // 2)) // stub.patch_size[0])
    h_len = ((h + (stub.patch_size[1] // 2)) // stub.patch_size[1])
    w_len = ((w + (stub.patch_size[2] // 2)) // stub.patch_size[2])
    img_ids = torch.zeros((t_len, h_len, w_len, 3), dtype=dtype)
    if int(fps + 0.5) != 30:
        time_scale = 30.0 / fps
        positions_new = torch.arange(t_len, dtype=dtype) * time_scale + t_start
        positions_new[-1] = t_start + (int(time_scale * t_len + 0.5) - 1)
        img_ids[:, :, :, 0] = img_ids[:, :, :, 0] + positions_new.reshape(-1, 1, 1)
    else:
        img_ids[:, :, :, 0] = img_ids[:, :, :, 0] + torch.linspace(t_start, t_start + (t_len - 1), steps=t_len, dtype=dtype).reshape(-1, 1, 1)
    img_ids[:, :, :, 1] = img_ids[:, :, :, 1] + torch.linspace(0, h_len - 1, steps=h_len, dtype=dtype).reshape(1, -1, 1)
    img_ids[:, :, :, 2] = img_ids[:, :, :, 2] + torch.linspace(0, w_len - 1, steps=w_len, dtype=dtype).reshape(1, 1, -1)
    return stub.rope_embedder(img_ids.reshape(1, -1, 3)).movedim(1, 2)


def wandancer_freqs(stub, t, h, w, fps):
    return WanDancerModel.rope_encode(stub, t, h, w, fps=fps, device=torch.device("cpu"), dtype=BF16)


def test_d3_wandancer_rope_unchanged_for_exact_positions():
    stub = wan_stub()
    for fps in (30, 24):
        assert torch.equal(wandancer_freqs(stub, 21, 32, 48, fps), old_wandancer_freqs(stub, 21, 32, 48, fps, BF16))


def test_d3_wandancer_rope_uses_float32_positions():
    stub = wan_stub()
    new = wandancer_freqs(stub, 21, 32, 48, 25)
    assert torch.equal(new, old_wandancer_freqs(stub, 21, 32, 48, 25, torch.float32))
    assert not torch.equal(old_wandancer_freqs(stub, 21, 32, 48, 25, BF16), new)


def old_uni3c_freqs(stub, t_len, h_len, w_len, dtype):
    img_ids = torch.zeros((t_len, h_len, w_len, 3), dtype=dtype)
    img_ids[:, :, :, 0] = img_ids[:, :, :, 0] + torch.arange(t_len, dtype=dtype).reshape(-1, 1, 1)
    img_ids[:, :, :, 1] = img_ids[:, :, :, 1] + torch.arange(h_len, dtype=dtype).reshape(1, -1, 1)
    img_ids[:, :, :, 2] = img_ids[:, :, :, 2] + torch.arange(w_len, dtype=dtype).reshape(1, 1, -1)
    return stub.rope_embedder(img_ids.reshape(1, -1, 3)).movedim(1, 2)


def test_d3_uni3c_rope_exact_above_256():
    stub = wan_stub()
    small = WanUni3CControlnet.rope_encode(stub, 5, 30, 40, device=torch.device("cpu"), dtype=BF16)
    assert torch.equal(small, old_uni3c_freqs(stub, 5, 30, 40, BF16))
    new = WanUni3CControlnet.rope_encode(stub, 1, 2, 300, device=torch.device("cpu"), dtype=BF16)
    assert torch.equal(new, old_uni3c_freqs(stub, 1, 2, 300, torch.float32))
    assert not torch.equal(old_uni3c_freqs(stub, 1, 2, 300, BF16), new)
