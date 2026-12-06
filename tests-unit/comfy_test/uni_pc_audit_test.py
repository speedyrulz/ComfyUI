import pytest
import torch

from comfy.cli_args import args as cli_args

if not torch.cuda.is_available():
    cli_args.cpu = True

from comfy.extra_samplers import uni_pc  # noqa: E402


def model(x, sigma, **kwargs):
    return x * 0.5


@pytest.mark.parametrize("variant", ["bh1", "bh2"])
def test_s6_unipc_does_not_edit_caller_sigmas(variant):
    sigmas = torch.tensor([14.6, 5.0, 2.0, 0.8, 0.3, 0.0])
    before = sigmas.clone()

    uni_pc.sample_unipc(model, torch.randn(1, 4, 8, 8), sigmas, extra_args={}, disable=True, variant=variant)

    assert torch.equal(sigmas, before)
