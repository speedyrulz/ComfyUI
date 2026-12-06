import torch

from comfy.cli_args import args as cli_args

if not torch.cuda.is_available():
    cli_args.cpu = True

from comfy_extras.nodes_hypernetwork import load_hypernetwork_patch  # noqa: E402


def _layers(dim):
    d = {}
    for i, (o, n) in enumerate([(dim * 2, dim), (dim * 2, dim * 2), (dim, dim * 2)]):
        d[f"{i}.weight"] = torch.randn(o, n) * 0.1
        d[f"{i}.bias"] = torch.zeros(o)
    return d


def test_t4_hypernetwork_with_dropout_flag_is_deterministic(tmp_path):
    torch.manual_seed(0)
    hn = {"activation_func": "relu", "is_layer_norm": False, "use_dropout": True, "activate_output": False,
          "last_layer_dropout": False, 16: [_layers(16), _layers(16)]}
    path = str(tmp_path / "hn.pt")
    torch.save(hn, path)
    patch = load_hypernetwork_patch(path, 1.0)
    k = torch.randn(1, 5, 16)
    v = torch.randn(1, 5, 16)
    _, k1, v1 = patch(None, k, v, {})
    _, k2, v2 = patch(None, k, v, {})
    assert torch.equal(k1, k2) and torch.equal(v1, v2)
    linear = patch.hypernet[16][0][0]
    assert torch.equal(linear.weight, hn[16][0]["0.weight"])
