import re

import pytest
import torch

from comfy.cli_args import args as cli_args

if not torch.cuda.is_available():
    cli_args.cpu = True

from comfy_extras.nodes_custom_sampler import ManualSigmas, SplitSigmasDenoise  # noqa: E402


def test_s10_split_sigmas_denoise_zero_keeps_all_steps_high():
    sigmas = torch.tensor([1.0, 0.8, 0.6, 0.4, 0.2, 0.0])

    high, low = SplitSigmasDenoise.execute(sigmas, 0.0).result

    assert torch.equal(high, sigmas)
    assert torch.equal(low, sigmas[-1:])


@pytest.mark.parametrize("length", [0, 1, 2, 3, 6, 21])
def test_s10_split_sigmas_denoise_nonzero_unchanged(length):
    sigmas = torch.linspace(14.6, 0.0, length)
    steps = max(length - 1, 0)
    for denoise in [i / 100 for i in range(151)]:
        total_steps = round(steps * denoise)
        if total_steps == 0:
            continue
        high, low = SplitSigmasDenoise.execute(sigmas, denoise).result
        assert torch.equal(high, sigmas[:-(total_steps)])
        assert torch.equal(low, sigmas[-(total_steps + 1):])


def test_t8_manual_sigmas_scientific_notation():
    sigmas = ManualSigmas.execute("1e-3, 0.5, 2.5e-2, 1E+1").result[0]
    assert torch.equal(sigmas, torch.FloatTensor([1e-3, 0.5, 2.5e-2, 10.0]))


@pytest.mark.parametrize("text", ["1, 0.5", "1, .5, 0.25", "-1 2 3", "14.6,7,0", "+3;-0.5", "  0.0  ", "1e", "1e+", "1 e2", "a1b2.5", ""])
def test_t8_manual_sigmas_plain_inputs_unchanged(text):
    old = torch.FloatTensor([float(i) for i in re.findall(r"[-+]?(?:\d*\.*\d+)", text)])
    assert torch.equal(ManualSigmas.execute(text).result[0], old)
