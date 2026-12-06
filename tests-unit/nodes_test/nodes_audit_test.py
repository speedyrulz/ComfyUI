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


def test_x8_repeat_latent_batch_uses_expanded_mask():
    latent = torch.rand(4, 4, 8, 8)
    masks = torch.rand(3, 1, 8, 8)
    out = nodes.RepeatLatentBatch().repeat({"samples": latent, "noise_mask": masks}, 2)[0]
    assert out["samples"].shape[0] == 8
    per_latent = torch.cat((masks, masks[:1]))
    assert torch.equal(out["noise_mask"], torch.cat((per_latent, per_latent)))


def test_x8_repeat_latent_batch_full_mask_batch_unchanged():
    latent = torch.rand(2, 4, 8, 8)
    masks = torch.rand(2, 1, 8, 8)
    out = nodes.RepeatLatentBatch().repeat({"samples": latent, "noise_mask": masks}, 3)[0]
    assert torch.equal(out["noise_mask"], masks.repeat(3, 1, 1, 1))


def _old_expand_image(image, left, top, right, bottom, feathering):
    d1, d2, d3, d4 = image.size()
    new_image = torch.ones((d1, d2 + top + bottom, d3 + left + right, d4), dtype=torch.float32) * 0.5
    new_image[:, top:top + d2, left:left + d3, :] = image
    mask = torch.ones((d2 + top + bottom, d3 + left + right), dtype=torch.float32)
    t = torch.zeros((d2, d3), dtype=torch.float32)
    if feathering > 0 and feathering * 2 < d2 and feathering * 2 < d3:
        for i in range(d2):
            for j in range(d3):
                dt = i if top != 0 else d2
                db = d2 - i if bottom != 0 else d2
                dl = j if left != 0 else d3
                dr = d3 - j if right != 0 else d3
                d = min(dt, db, dl, dr)
                if d >= feathering:
                    continue
                v = (feathering - d) / feathering
                t[i, j] = v * v
    mask[top:top + d2, left:left + d3] = t
    return (new_image, mask.unsqueeze(0))


@pytest.mark.parametrize("shape,pad", [
    ((1, 64, 64, 3), (16, 16, 16, 16, 10)),
    ((1, 64, 64, 3), (0, 0, 24, 0, 7)),
    ((1, 48, 80, 3), (0, 8, 0, 0, 13)),
    ((1, 48, 80, 3), (8, 0, 0, 32, 3)),
    ((1, 64, 64, 3), (16, 16, 16, 16, 0)),
    ((1, 64, 64, 3), (16, 16, 16, 16, 32)),
    ((1, 64, 64, 3), (16, 16, 16, 16, 40)),
    ((1, 40, 96, 3), (8, 8, 8, 8, 19)),
    ((2, 56, 72, 3), (24, 0, 8, 16, 21)),
    ((2, 56, 72, 3), (0, 0, 0, 0, 5)),
])
def test_p27_pad_for_outpaint_matches_loop(shape, pad, monkeypatch):
    image = torch.rand(shape, generator=torch.Generator().manual_seed(0))
    expected = _old_expand_image(image, *pad)
    t_calls = []
    real_setitem = torch.Tensor.__setitem__

    def count_setitem(self, key, value):
        t_calls.append(key)
        return real_setitem(self, key, value)

    monkeypatch.setattr(torch.Tensor, "__setitem__", count_setitem)
    out = nodes.ImagePadForOutpaint().expand_image(image, *pad)
    monkeypatch.undo()
    assert torch.equal(out[0], expected[0])
    assert torch.equal(out[1], expected[1])
    assert len(t_calls) <= 2  # image paste and mask paste, no per-pixel writes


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
