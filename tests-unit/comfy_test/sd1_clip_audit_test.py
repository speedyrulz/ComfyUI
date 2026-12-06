import logging
import zipfile

import torch

from comfy.cli_args import args as cli_args

if not torch.cuda.is_available():
    cli_args.cpu = True

import comfy.sd1_clip  # noqa: E402


def test_a3_3_raw_tensor_embedding_is_skipped(tmp_path, caplog):
    torch.save(torch.randn(2, 768), tmp_path / "raw.pt")
    with caplog.at_level(logging.WARNING):
        assert comfy.sd1_clip.load_embed("raw", str(tmp_path), 768, "clip_l") is None
    assert "skipping loading" in caplog.text


def test_a3_3_zip_without_data_is_skipped(tmp_path, caplog):
    with zipfile.ZipFile(tmp_path / "nodata.pt", "w") as z:
        z.writestr("archive/data.pkl", b"not a pickle")
    with caplog.at_level(logging.WARNING):
        assert comfy.sd1_clip.load_embed("nodata", str(tmp_path), 768, "clip_l") is None
    assert "skipping loading" in caplog.text


def test_a3_3_valid_embeddings_still_load(tmp_path):
    a1111 = torch.randn(3, 768)
    torch.save({"string_to_param": {"*": a1111}}, tmp_path / "a1111.pt")
    assert torch.equal(comfy.sd1_clip.load_embed("a1111", str(tmp_path), 768, "clip_l"), a1111)
    keyed = torch.randn(2, 768)
    torch.save({"clip_l": keyed}, tmp_path / "keyed.pt")
    assert torch.equal(comfy.sd1_clip.load_embed("keyed", str(tmp_path), 768, "clip_l"), keyed)
