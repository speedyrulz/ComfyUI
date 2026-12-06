import builtins
import hashlib
import os

import pytest
import torch

from comfy.cli_args import args

if not torch.cuda.is_available():
    args.cpu = True

import folder_paths  # noqa: E402
import nodes  # noqa: E402


class _ReadRecorder:
    def __init__(self, f, sizes):
        self.f = f
        self.sizes = sizes

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.f.close()

    def read(self, *args):
        data = self.f.read(*args)
        self.sizes.append(len(data))
        return data


@pytest.mark.parametrize("node,name", [(nodes.LoadImage, "big.png"), (nodes.LoadLatent, "big.latent"), (nodes.LoadImage, "empty.png")])
def test_x6_is_changed_hashes_in_chunks(node, name, tmp_path, monkeypatch):
    monkeypatch.setattr(folder_paths, "input_directory", str(tmp_path))
    data = b"" if name.startswith("empty") else os.urandom(3 * 1024 * 1024 + 17)
    (tmp_path / name).write_bytes(data)
    sizes = []
    monkeypatch.setattr(nodes, "open", lambda *a, **k: _ReadRecorder(builtins.open(*a, **k), sizes), raising=False)
    assert node.IS_CHANGED(name) == hashlib.sha256(data).hexdigest()
    if data:
        assert max(sizes) < len(data)
