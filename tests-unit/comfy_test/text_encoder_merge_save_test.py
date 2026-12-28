import pytest
import torch

from comfy.cli_args import args as cli_args

if not torch.cuda.is_available():
    cli_args.cpu = True

import comfy.model_patcher  # noqa: E402
import comfy.ops  # noqa: E402
from comfy.diffusers_convert import convert_text_enc_state_dict_v20  # noqa: E402

CPU = torch.device("cpu")
PROJECTIONS = ("q_proj", "k_proj", "v_proj")


def _text_encoder(seed):
    ops = comfy.ops.manual_cast
    layer = torch.nn.Module()
    layer.self_attn = torch.nn.Module()
    for name in PROJECTIONS:
        setattr(layer.self_attn, name, ops.Linear(4, 4))
    transformer = torch.nn.Module()
    transformer.text_model = torch.nn.Module()
    transformer.text_model.encoder = torch.nn.Module()
    transformer.text_model.encoder.layers = torch.nn.ModuleList([layer])
    transformer.text_projection = ops.Linear(4, 3, bias=False)
    model = torch.nn.Module()
    model.clip_g = torch.nn.Module()
    model.clip_g.transformer = transformer
    g = torch.Generator().manual_seed(seed)
    model.load_state_dict({k: torch.randn(v.shape, generator=g) for k, v in model.state_dict().items()})
    return comfy.model_patcher.ModelPatcher(model, load_device=CPU, offload_device=CPU)


@pytest.mark.parametrize("ratio", [0.0, 0.5])
def test_saving_a_merged_text_encoder_applies_the_patches(ratio):
    a, b = _text_encoder(0), _text_encoder(1)
    merged = a.clone()
    merged.add_patches(b.get_key_patches(), 1.0 - ratio, ratio)
    sd_a, sd_b = a.model.state_dict(), b.model.state_dict()
    expected = {k: ratio * sd_a[k] + (1.0 - ratio) * sd_b[k] for k in sd_a}

    # weights that are not loaded yet are only patched when something moves them with .to()
    saved = convert_text_enc_state_dict_v20(merged.model_state_dict_for_saving(), "clip_g")

    attn = "clip_g.transformer.text_model.encoder.layers.0.self_attn."
    for kind in ("weight", "bias"):
        key = [k for k in saved if k.endswith(".in_proj_" + kind)]
        assert len(key) == 1
        torch.testing.assert_close(saved[key[0]].to("cpu"), torch.cat([expected[attn + p + "." + kind] for p in PROJECTIONS]))
    torch.testing.assert_close(saved["clip_g.text_projection"].to("cpu"), expected["clip_g.transformer.text_projection.weight"].T)
