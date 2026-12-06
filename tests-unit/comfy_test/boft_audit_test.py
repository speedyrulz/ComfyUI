import logging

import torch

from comfy.cli_args import args as cli_args

if not torch.cuda.is_available():
    cli_args.cpu = True

from comfy.weight_adapter.boft import BOFTAdapter  # noqa: E402


def _merge(alpha):
    weight = torch.randn(4, 3, generator=torch.Generator().manual_seed(1))
    blocks = torch.randn(1, 2, 2, 2, generator=torch.Generator().manual_seed(2)) * 0.3
    adapter = BOFTAdapter(set(), (blocks, None, alpha, None))
    original = weight.clone()
    return original, adapter.calculate_weight(weight, "layer.weight", 1.0, 1.0, None, lambda a: a)


def test_c7_boft_without_alpha_is_applied(caplog):
    with caplog.at_level(logging.ERROR):
        original, merged = _merge(None)
    assert not [r for r in caplog.records if r.levelno >= logging.ERROR]
    assert (merged - original).abs().max() > 1e-4
    assert torch.equal(merged, _merge(0)[1])
