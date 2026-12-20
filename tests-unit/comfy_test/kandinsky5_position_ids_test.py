import pytest
import torch
from torch import nn

from comfy.cli_args import args as cli_args

if not torch.cuda.is_available():
    cli_args.cpu = True

from comfy.ldm.flux.layers import EmbedND
from comfy.ldm.kandinsky5.model import Kandinsky5

BF16 = torch.bfloat16
AXES = (4, 6, 6)


class Captured(Exception):
    pass


def make_model(model_dim=64, rope_scale_factor=(1.0, 2.0, 2.0)):
    model = object.__new__(Kandinsky5)
    nn.Module.__init__(model)
    model.patch_size = (1, 2, 2)
    model.model_dim = model_dim
    model.rope_scale_factor = rope_scale_factor
    model.baked_timesteps = None
    model.rope_embedder_3d = EmbedND(dim=sum(AXES), theta=10000.0, axes_dim=list(AXES))
    model.rope_embedder_1d = EmbedND(dim=sum(AXES), theta=10000.0, axes_dim=[sum(AXES)])

    def forward_orig(x, timestep, context, y, freqs, freqs_text, **kwargs):
        raise Captured(freqs, freqs_text)

    model.forward_orig = forward_orig
    return model


def run_forward(model, h, w, text_len, dtype):
    x = torch.zeros(1, 16, 1, h, w, dtype=dtype)
    context = torch.zeros(1, text_len, 8, dtype=dtype)
    with pytest.raises(Captured) as exc:
        model._forward(x, torch.zeros(1), context=context, y=None)
    return exc.value.args


def reference_1d(model, text_len):
    ids = torch.arange(text_len, dtype=torch.float64).reshape(1, -1, 1)
    return model.rope_embedder_1d(ids.float()).movedim(1, 2)


def test_text_positions_above_256_bf16():
    model = make_model()
    _, freqs_text = run_forward(model, 4, 4, 700, BF16)
    assert torch.equal(freqs_text, reference_1d(model, 700))


def test_small_positions_bit_identical_to_bf16_ids():
    model = make_model()
    freqs, freqs_text = run_forward(model, 8, 8, 200, BF16)
    assert torch.equal(freqs_text, model.rope_encode_1d(200, device="cpu", dtype=BF16))
    assert torch.equal(freqs, model.rope_encode_3d(1, 8, 8, device="cpu", dtype=BF16))


def test_pro_high_res_fractional_positions_bf16():
    model = make_model(model_dim=4096)
    h = w = 240
    freqs, _ = run_forward(model, h, w, 8, BF16)
    expected = model.rope_encode_3d(1, h, w, device="cpu", dtype=torch.float64)
    assert torch.allclose(freqs, expected, atol=1e-5)
