import torch

from comfy.cli_args import args as cli_args

if not torch.cuda.is_available():
    cli_args.cpu = True

from comfy.weight_adapter import LoKrAdapter  # noqa: E402


def _adapter(cls, seed=0, alpha=1.5, **shapes):
    g = torch.Generator().manual_seed(seed)
    return cls.load("m", {"m.{}".format(k): 0.5 * torch.randn(s, generator=g) for k, s in shapes.items()}, alpha, None, set())


def _merge(adapter, weight, strength=1.0):
    return adapter.calculate_weight(weight.detach().clone(), "m.weight", strength, 1.0, None, lambda a: a)


TUCKER = {"lokr_w1": (2, 2), "lokr_w2_a": (3, 4), "lokr_w2_b": (3, 3), "lokr_t2": (3, 3, 3, 3)}


def test_tucker_lokr_is_merged(caplog):
    adapter = _adapter(LoKrAdapter, **TUCKER)
    w1, _, alpha, _, _, w2_a, w2_b, t2, _ = adapter.weights
    weight = torch.randn(8, 6, 3, 3, generator=torch.Generator().manual_seed(1))

    w2 = torch.einsum("ijkl,ip,jr->prkl", t2, w2_a, w2_b).flatten(1)
    diff = alpha / 3 * torch.einsum("ab,pq->apbq", w1, w2).reshape(weight.shape)
    torch.testing.assert_close(_merge(adapter, weight), weight + diff)
    torch.testing.assert_close(adapter.to_train()(weight).detach(), weight + diff)
    assert not caplog.records
