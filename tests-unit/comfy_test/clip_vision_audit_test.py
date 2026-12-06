import torch

from comfy.cli_args import args as cli_args

if not torch.cuda.is_available():
    cli_args.cpu = True

import comfy.clip_vision  # noqa: E402


def test_a3_4_unknown_siglip_returns_none():
    sd = {
        "vision_model.encoder.layers.22.layer_norm1.weight": torch.empty(1152, device="meta"),
        "vision_model.encoder.layers.0.layer_norm1.weight": torch.empty(1152, device="meta"),
        "vision_model.embeddings.position_embedding.weight": torch.empty(256, 1152, device="meta"),
        "vision_model.embeddings.patch_embedding.weight": torch.empty(1152, 3, 14, 14, device="meta"),
    }
    assert comfy.clip_vision.load_clipvision_from_sd(sd) is None
