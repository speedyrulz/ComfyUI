import asyncio
import hashlib
import os
from unittest.mock import AsyncMock, MagicMock, patch

import aiohttp
import pytest
import torch
from aiohttp import web
from aiohttp.test_utils import TestServer
from PIL import Image

from comfy.cli_args import args

if not torch.cuda.is_available():
    args.cpu = True

import folder_paths  # noqa: E402
import node_helpers  # noqa: E402
import nodes  # noqa: E402
import server  # noqa: E402
from app.assets.manager import NoAssets  # noqa: E402
from app.model_manager import ModelFileManager  # noqa: E402
from comfy_extras.nodes_video import LoadVideo  # noqa: E402


def make_model_tree(root):
    os.makedirs(root / "sub")
    (root / "a.safetensors").write_bytes(b"x")
    (root / "sub" / "b.safetensors").write_bytes(b"x")


def bump_mtime(path):
    st = os.stat(path)
    os.utime(path, (st.st_atime, st.st_mtime + 10))


def test_model_file_list_cache_hits(tmp_path):
    make_model_tree(tmp_path)
    manager = ModelFileManager()
    with patch.dict(folder_paths.folder_names_and_paths, {"optim_audit": ([str(tmp_path)], {".safetensors"})}):
        first = manager.get_model_file_list("optim_audit")
        with patch.object(manager, "recursive_search_models_", wraps=manager.recursive_search_models_) as walk:
            second = manager.get_model_file_list("optim_audit")
        assert walk.call_count == 0
        assert second == first


@pytest.mark.parametrize("where", ["", "sub"])
def test_model_file_list_cache_invalidates_on_new_file(tmp_path, where):
    make_model_tree(tmp_path)
    manager = ModelFileManager()
    with patch.dict(folder_paths.folder_names_and_paths, {"optim_audit": ([str(tmp_path)], {".safetensors"})}):
        assert len(manager.get_model_file_list("optim_audit")) == 2
        target = tmp_path / where
        (target / "new.safetensors").write_bytes(b"x")
        bump_mtime(target)
        assert len(manager.get_model_file_list("optim_audit")) == 3


def test_model_file_list_cache_survives_removed_subfolder(tmp_path):
    make_model_tree(tmp_path)
    manager = ModelFileManager()
    with patch.dict(folder_paths.folder_names_and_paths, {"optim_audit": ([str(tmp_path)], {".safetensors"})}):
        manager.get_model_file_list("optim_audit")
        (tmp_path / "sub" / "b.safetensors").unlink()
        (tmp_path / "sub").rmdir()
        assert [f["name"] for f in manager.get_model_file_list("optim_audit")] == ["a.safetensors"]


def populate_input_dir(path):
    (path / "a.png").write_bytes(b"x")
    (path / "b.mp4").write_bytes(b"x")
    (path / "c.latent").write_bytes(b"x")
    (path / "d.latent2").write_bytes(b"x")
    (path / "e.txt").write_bytes(b"x")
    (path / "folder.png").mkdir()
    (path / "sub.latent").mkdir()


def listdir_reference(path):
    return [f for f in os.listdir(path) if os.path.isfile(os.path.join(path, f))]


def test_input_listing_matches_listdir_reference(tmp_path):
    populate_input_dir(tmp_path)
    with patch("folder_paths.get_input_directory", return_value=str(tmp_path)):
        images = nodes.LoadImage.INPUT_TYPES()["required"]["image"][0]
        latents = nodes.LoadLatent.INPUT_TYPES()["required"]["latent"][0]
        videos = LoadVideo.define_schema().inputs[0].options
    assert images == sorted(folder_paths.filter_files_content_types(listdir_reference(tmp_path), ["image"]))
    assert images == ["a.png"]
    assert latents == sorted(f for f in listdir_reference(tmp_path) if f.endswith(".latent"))
    assert latents == ["c.latent"]
    assert videos == sorted(folder_paths.filter_files_content_types(listdir_reference(tmp_path), ["video"]))
    assert videos == ["b.mp4"]


def test_v3_node_info_matches_asdict_and_is_independent():
    import dataclasses
    from comfy_api.latest._io import _ComfyNodeInternal

    v3 = {k: c for k, c in nodes.NODE_CLASS_MAPPINGS.items() if isinstance(c, type) and issubclass(c, _ComfyNodeInternal)}
    if not v3:
        v3 = {"LoadVideo": LoadVideo}
    assert v3
    for cls in list(v3.values())[:30]:
        schema = cls.GET_SCHEMA()
        expected = dataclasses.asdict(schema.get_v1_info(cls))
        info = cls.GET_NODE_INFO_V1()
        assert info == expected
        assert list(info) == list(expected)
        info["input"].clear()
        assert cls.GET_NODE_INFO_V1() == expected


def make_server(sockets):
    prompt_server = server.PromptServer.__new__(server.PromptServer)
    prompt_server.sockets = sockets
    prompt_server.send_bytes = AsyncMock()
    return prompt_server


@pytest.mark.asyncio
@pytest.mark.parametrize("sockets,sid,encodes", [
    ({}, None, False),
    ({"a": object()}, "b", False),
    ({}, "a", False),
    ({"a": object()}, None, True),
    ({"a": object()}, "a", True),
])
async def test_preview_not_encoded_without_socket(sockets, sid, encodes):
    prompt_server = make_server(sockets)
    for send, extra in ((prompt_server.send_image, ()), (prompt_server.send_image_with_metadata, ({},))):
        prompt_server.send_bytes.reset_mock()
        image = MagicMock(spec=Image.Image)
        image.save.side_effect = lambda buf, **kw: buf.write(b"img")
        await send(("PNG", image, None), *extra, sid=sid)
        assert image.save.called is encodes
        assert prompt_server.send_bytes.called is encodes


@pytest.mark.asyncio
async def test_upload_hashes_upload_once(tmp_path):
    prompt_server = server.PromptServer(asyncio.get_running_loop(), NoAssets(server.args))
    handler = next(r.handler for r in prompt_server.routes if getattr(r, "path", None) == "/upload/image")
    app = web.Application()
    app.router.add_post("/upload/image", handler)
    payload = b"upload-payload"
    for i in range(3):
        name = "img.png" if i == 0 else f"img ({i}).png"
        (tmp_path / name).write_bytes(b"other-%d" % i)
    fed = []

    class Counting:
        def __init__(self, data=b""):
            self.h = hashlib.sha256()
            self.update(data)

        def update(self, data):
            self.h.update(data)
            if data == payload:
                fed.append(data)

        def hexdigest(self):
            return self.h.hexdigest()

    async def post(data):
        form = aiohttp.FormData()
        form.add_field("image", data, filename="img.png", content_type="image/png")
        async with TestServer(app) as ts, aiohttp.ClientSession() as session:
            async with session.post(f"http://127.0.0.1:{ts.port}/upload/image", data=form) as resp:
                return await resp.json()

    with patch.object(node_helpers, "hasher", lambda: Counting), patch("folder_paths.get_input_directory", return_value=str(tmp_path)):
        result = await post(payload)
        assert result["name"] == "img (3).png"
        assert (tmp_path / "img (3).png").read_bytes() == payload
        assert fed.count(payload) == 1
        fed.clear()
        result = await post(payload)
        assert result["name"] == "img (3).png"
        # once for the upload, once for the existing identical file
        assert fed.count(payload) == 2
        assert len(list(tmp_path.iterdir())) == 4
