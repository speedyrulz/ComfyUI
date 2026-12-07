import pytest
import torch

from comfy.cli_args import args as cli_args

if not torch.cuda.is_available():
    cli_args.cpu = True

from comfy_extras.nodes_perpneg import perp_neg  # noqa: E402


def perpendicular_component(x, y):
    return x - ((torch.mul(x, y).sum()) / (torch.norm(y) ** 2)) * y


def single_sample_reference(pos_pred, neg_pred, nocond_pred, neg_scale, cond_scale):
    out = []
    for i in range(pos_pred.shape[0]):
        nocond = nocond_pred[i:i + 1]
        pos = pos_pred[i:i + 1] - nocond
        neg = neg_pred[i:i + 1] - nocond
        perp_neg_i = perpendicular_component(neg, pos) * neg_scale
        out.append(nocond + cond_scale * (pos - perp_neg_i))
    return torch.cat(out)


@pytest.mark.parametrize("shape", [(3, 4, 5, 6), (2, 4, 3, 5, 6), (3, 4, 10)])
def test_perp_neg_projects_per_sample(shape):
    gen = torch.Generator().manual_seed(0)
    pos, neg, nocond = (torch.randn(shape, generator=gen, dtype=torch.float64) for _ in range(3))
    expected = single_sample_reference(pos, neg, nocond, 0.7, 5.0)
    result = perp_neg(None, pos, neg, nocond, 0.7, 5.0)
    torch.testing.assert_close(result, expected)


def test_perp_neg_batch_of_one_matches_whole_tensor_formula():
    gen = torch.Generator().manual_seed(1)
    pos, neg, nocond = (torch.randn((1, 4, 5, 6), generator=gen) for _ in range(3))
    expected = single_sample_reference(pos, neg, nocond, 0.7, 5.0)
    result = perp_neg(None, pos, neg, nocond, 0.7, 5.0)
    torch.testing.assert_close(result, expected)
