import io
import json
import os
from unittest.mock import MagicMock, patch

import pytest
from aiohttp import FormData
from aiohttp.test_utils import TestClient, TestServer
from PIL import Image

import folder_paths

windows_only = pytest.mark.skipif(os.name != "nt", reason="drive letters only exist on Windows")


def _png(color=(255, 0, 0, 255)) -> bytes:
    buffer = io.BytesIO()
    Image.new("RGBA", (8, 8), color).save(buffer, format="PNG")
    return buffer.getvalue()


@pytest.fixture
def dirs(tmp_path):
    saved = (folder_paths.get_output_directory(), folder_paths.get_input_directory())
    folder_paths.set_output_directory(str(tmp_path / "output"))
    folder_paths.set_input_directory(str(tmp_path / "input"))
    for name in ("output", "input"):
        (tmp_path / name).mkdir()
    yield tmp_path
    folder_paths.set_output_directory(saved[0])
    folder_paths.set_input_directory(saved[1])


@pytest.fixture
def asset_manager():
    manager = MagicMock()
    manager.register_upload.return_value = None
    return manager


async def _client(asset_manager) -> TestClient:
    from comfy.cli_args import args

    # Importing server initialises the device; these tests never touch a model.
    with patch.object(args, "cpu", True):
        import server
    prompt_server = server.PromptServer(None, asset_manager)
    prompt_server.app.add_routes(prompt_server.routes)
    return TestClient(TestServer(prompt_server.app))


def _form(original_ref, name="mask.png") -> FormData:
    form = FormData()
    form.add_field("image", _png((0, 0, 0, 0)), filename=name)
    if original_ref is not None:
        form.add_field("original_ref", original_ref if isinstance(original_ref, str) else json.dumps(original_ref))
    return form


async def _post_mask(asset_manager, original_ref):
    async with await _client(asset_manager) as client:
        resp = await client.post("/upload/mask", data=_form(original_ref))
        await resp.read()
    return resp


def _secret(tmp_path):
    secret = tmp_path / "elsewhere" / "secret.png"
    secret.parent.mkdir()
    secret.write_bytes(_png())
    return str(secret)


def _no_copy_in_input(dirs, asset_manager):
    assert os.listdir(dirs / "input") == []
    asset_manager.register_upload.assert_not_called()


@pytest.mark.asyncio
async def test_mask_on_an_input_image_is_saved(dirs, asset_manager):
    (dirs / "input" / "base.png").write_bytes(_png())
    resp = await _post_mask(asset_manager, {"filename": "base.png", "type": "input"})

    assert resp.status == 200
    with Image.open(dirs / "input" / "mask.png") as saved:
        assert saved.getpixel((0, 0))[3] == 0, "the mask's alpha is applied"
    assert asset_manager.register_upload.call_args.kwargs["content_written"] is True


@pytest.mark.asyncio
async def test_mask_on_an_image_in_a_subfolder_is_saved(dirs, asset_manager):
    (dirs / "input" / "sub").mkdir()
    (dirs / "input" / "sub" / "base.png").write_bytes(_png())
    resp = await _post_mask(asset_manager, {"filename": "base.png", "type": "input", "subfolder": "sub"})

    assert resp.status == 200
    assert (dirs / "input" / "mask.png").is_file()


@pytest.mark.asyncio
async def test_mask_on_an_annotated_output_image_is_saved(dirs, asset_manager):
    (dirs / "output" / "base.png").write_bytes(_png())
    resp = await _post_mask(asset_manager, {"filename": "base.png [output]"})

    assert resp.status == 200
    assert (dirs / "input" / "mask.png").is_file()


@pytest.mark.asyncio
async def test_mask_refuses_an_absolute_path(dirs, asset_manager):
    resp = await _post_mask(asset_manager, {"filename": _secret(dirs), "type": "input"})

    assert resp.status in (400, 403)
    _no_copy_in_input(dirs, asset_manager)


@windows_only
@pytest.mark.asyncio
async def test_mask_refuses_a_drive_root_path(dirs, asset_manager):
    root_relative = os.path.splitdrive(_secret(dirs))[1]
    assert root_relative.startswith("\\")
    resp = await _post_mask(asset_manager, {"filename": root_relative, "type": "input"})

    assert resp.status in (400, 403)
    _no_copy_in_input(dirs, asset_manager)


@windows_only
@pytest.mark.asyncio
async def test_mask_refuses_a_path_on_another_drive(dirs, asset_manager):
    resp = await _post_mask(asset_manager, {"filename": "Z:\\x.png" if not str(dirs).startswith("Z:") else "Y:\\x.png", "type": "input"})

    assert resp.status in (400, 403)
    _no_copy_in_input(dirs, asset_manager)


@windows_only
@pytest.mark.asyncio
async def test_mask_refuses_a_subfolder_on_another_drive(dirs, asset_manager):
    other = "Z:\\x" if not str(dirs).startswith("Z:") else "Y:\\x"
    resp = await _post_mask(asset_manager, {"filename": "base.png", "type": "input", "subfolder": other})

    assert resp.status == 403
    _no_copy_in_input(dirs, asset_manager)


@pytest.mark.asyncio
async def test_mask_refuses_a_subfolder_outside_the_directory(dirs, asset_manager):
    resp = await _post_mask(asset_manager, {"filename": "base.png", "type": "input", "subfolder": ".."})

    assert resp.status == 403
    _no_copy_in_input(dirs, asset_manager)


@pytest.mark.asyncio
async def test_mask_on_a_missing_original_is_not_found(dirs, asset_manager):
    resp = await _post_mask(asset_manager, {"filename": "gone.png", "type": "input"})

    assert resp.status == 404
    _no_copy_in_input(dirs, asset_manager)


@pytest.mark.asyncio
@pytest.mark.parametrize("original_ref", [None, "not json", "[]", "5", json.dumps({"type": "input"}), json.dumps({"filename": 3})])
async def test_mask_without_a_usable_original_ref_is_a_bad_request(dirs, asset_manager, original_ref):
    resp = await _post_mask(asset_manager, original_ref)

    assert resp.status == 400
    _no_copy_in_input(dirs, asset_manager)
