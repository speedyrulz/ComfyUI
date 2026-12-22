import pytest
import torch

from comfy.cli_args import args as cli_args

if not torch.cuda.is_available():
    cli_args.cpu = True

import comfy.ops  # noqa: E402
from comfy.ldm.ace.ace_step15 import AceStepConditionGenerationModel  # noqa: E402

ops = comfy.ops.disable_weight_init


@pytest.fixture(autouse=True)
def seeded_inference():
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        torch.manual_seed(0)
        yield


def init_weights(model):
    for p in model.parameters():
        p.normal_(0, 0.05)
        if p.ndim == 1:
            p.add_(0.3)
    return model.eval()


def test_ace_step15_batch_rows_match_single_run():
    model = init_weights(AceStepConditionGenerationModel(
        hidden_size=32, encoder_hidden_size=32, text_hidden_dim=16, num_dit_layers=1, num_lyric_layers=1, num_timbre_layers=1,
        num_heads=4, num_kv_heads=2, encoder_num_heads=4, head_dim=8, intermediate_size=32, encoder_intermediate_size=32,
        fsq_dim=32, num_tokenizer_layers=0, device="cpu", dtype=torch.float32, operations=ops))
    x, context, lyrics, refer = torch.randn(2, 64, 20), torch.randn(2, 5, 16), torch.randn(2, 6, 16), torch.randn(2, 64, 20)
    timestep = torch.tensor([0.5, 0.5])

    def run(rows):
        return model(x[rows], timestep[rows], context[rows], lyric_embed=lyrics[rows], refer_audio=refer[rows], is_covers=False)

    single = torch.cat([run(slice(0, 1)), run(slice(1, 2))])
    torch.testing.assert_close(run(slice(0, 2)), single, rtol=0, atol=2e-6 * single.abs().max().item())
