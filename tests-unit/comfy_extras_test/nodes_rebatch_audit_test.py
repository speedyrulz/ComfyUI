import torch

from comfy.cli_args import args as cli_args

if not torch.cuda.is_available():
    cli_args.cpu = True

from comfy_extras.nodes_rebatch import LatentRebatch  # noqa: E402


def test_x9_get_batch_resizes_mask_to_latent_size():
    latents = [{"samples": torch.zeros(1, 4, 4, 4), "noise_mask": torch.ones(1, 1, 16, 16)}]
    _, mask, _ = LatentRebatch.get_batch(latents, 0, 0)
    assert mask.shape == (1, 1, 32, 32)


def test_x9_rebatch_mixed_mask_sizes():
    latents = [
        {"samples": torch.zeros(1, 4, 4, 4), "noise_mask": torch.zeros(1, 1, 16, 16)},
        {"samples": torch.zeros(1, 4, 4, 4), "noise_mask": torch.zeros(1, 1, 32, 32)},
    ]
    out = LatentRebatch.execute(latents, [2]).args[0]
    assert out[0]["noise_mask"].shape == (2, 1, 32, 32)
