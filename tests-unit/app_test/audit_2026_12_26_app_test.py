import base64
import io
import json
import os
import stat
import struct
from collections import deque
from urllib.parse import quote

import pytest
from aiohttp import web
from yarl import URL

import folder_paths
from app import logger
from app.model_manager import ModelFileManager
from app.user_manager import UserManager


@pytest.fixture
def user_client(aiohttp_client, tmp_path, monkeypatch):
    monkeypatch.setattr(folder_paths, "user_directory", str(tmp_path))
    app = web.Application()
    routes = web.RouteTableDef()
    UserManager().add_routes(routes)
    app.add_routes(routes)

    async def client():
        return await aiohttp_client(app)

    return client


def userdata_url(*names, query=""):
    """/userdata/<file>[/move/<dest>], each name encoded once, as the frontend does."""
    return URL("/userdata/" + "/move/".join(quote(name, safe="") for name in names) + query, encoded=True)


@pytest.mark.asyncio
@pytest.mark.parametrize("name", ["30%cfg.json", "my%20flow.json", "a%2Fb.json"])
async def test_userdata_names_are_decoded_once(user_client, tmp_path, name):
    client = await user_client()

    assert (await client.post(userdata_url(f"dir%41/{name}"), data=b"{}")).status == 200

    folder = tmp_path / "default" / "dir%41"
    assert [path.name for path in folder.iterdir()] == [name]
    assert (await client.get(userdata_url(f"dir%41/{name}"))).status == 200
    listed = await (await client.get(URL("/v2/userdata?path=" + quote("dir%41"), encoded=True))).json()
    assert [entry["name"] for entry in listed] == [name]
    assert (await client.get(userdata_url("%2e%2e/%2e%2e/x.json"))).status == 404
    assert (await client.get(userdata_url("../../x.json"))).status == 403


@pytest.mark.asyncio
@pytest.mark.skipif(os.name == "nt", reason="no POSIX file modes")
async def test_saved_userdata_gets_the_default_file_mode(user_client, tmp_path):
    client = await user_client()
    folder = tmp_path / "default"
    folder.mkdir()
    (folder / "plain.json").write_text("{}")
    outside = tmp_path / "outside.json"
    outside.write_text("{}")
    (folder / "link.json").symlink_to(outside)

    for name in ("plain.json", "new.json", "link.json"):
        assert (await client.post(userdata_url(name), data=b"[]")).status == 200
        assert (folder / name).read_bytes() == b"[]"
        assert stat.S_IMODE((folder / name).lstat().st_mode) == stat.S_IMODE(outside.stat().st_mode)

    assert outside.read_text() == "{}"  # a save does not write through a link
    assert sorted(os.listdir(folder)) == ["link.json", "new.json", "plain.json"]


@pytest.mark.asyncio
async def test_rename_that_only_changes_the_case(user_client, tmp_path):
    client = await user_client()
    folder = tmp_path / "default"
    folder.mkdir()
    (folder / "flow.json").write_text("flow")
    if not (folder / "Flow.json").exists():  # a case-sensitive file system: a hard link answers the same checks
        os.link(folder / "flow.json", folder / "Flow.json")

    assert (await client.post(userdata_url("flow.json", "Flow.json", query="?overwrite=false"))).status == 200
    assert (folder / "Flow.json").read_text() == "flow"


@pytest.mark.asyncio
async def test_rename_does_not_replace_another_file(user_client, tmp_path):
    client = await user_client()
    folder = tmp_path / "default"
    folder.mkdir()
    (folder / "a.json").write_text("a")
    (folder / "b.json").write_text("b")
    names = [("a.json", "b.json")]
    if not (folder / "A.json").exists():
        (folder / "A.json").write_text("A")
        (folder / "LINK.json").write_text("target")
        (folder / "link.json").symlink_to(folder / "LINK.json")
        names += [("a.json", "A.json"), ("link.json", "LINK.json")]

    for source, dest in names:
        content = (folder / dest).read_text()
        assert (await client.post(userdata_url(source, dest, query="?overwrite=false"))).status == 409
        assert (folder / dest).read_text() == content


def test_model_list_includes_the_extensions_a_type_registered(tmp_path, monkeypatch):
    for name in ("flux.gguf", "flux.safetensors", "notes.txt"):
        (tmp_path / name).write_bytes(b"x")
    # As ComfyUI-GGUF does: a second type on the folder of an existing one.
    monkeypatch.setitem(folder_paths.folder_names_and_paths, "audit_unet", ([str(tmp_path)], folder_paths.supported_pt_extensions))
    monkeypatch.setitem(folder_paths.folder_names_and_paths, "audit_unet_gguf", ([str(tmp_path)], {".gguf"}))
    monkeypatch.setitem(folder_paths.folder_names_and_paths, "audit_any", ([str(tmp_path)], set()))
    manager = ModelFileManager()

    def names(folder_name):
        return [model["name"] for model in manager.get_model_file_list(folder_name)]

    for _ in range(2):  # built, then cached
        assert names("audit_unet") == ["flux.safetensors"]
        assert names("audit_unet_gguf") == ["flux.gguf", "flux.safetensors"]
        assert names("audit_any") == ["flux.safetensors"]


def cover_header(images):
    header = json.dumps({"__metadata__": {"ssmd_cover_images": images}}).encode()
    return struct.pack("<Q", len(header)) + header


@pytest.mark.parametrize("data, covers", [
    (b"", []),
    (b"abc", []),
    (struct.pack("<Q", 4000) + b'{"cut off', []),
    (struct.pack("<Q", 100) + b"\xff" * 100, []),
    (cover_header("not json"), []),
    (cover_header("null"), []),
    (cover_header(json.dumps([base64.b64encode(b"cover").decode(), 1])), [b"cover"]),
], ids=["empty", "short", "cut off", "garbage", "covers not json", "covers null", "one bad cover"])
def test_unreadable_cover_does_not_hide_the_other_previews(tmp_path, data, covers):
    (tmp_path / "model.safetensors").write_bytes(data)
    (tmp_path / "model.png").write_bytes(b"picture")

    picture, *embedded = ModelFileManager().get_model_previews(str(tmp_path / "model.safetensors"))

    assert picture == str(tmp_path / "model.png")
    assert [cover.read() for cover in embedded] == covers


@pytest.mark.parametrize("unbuffered", [False, True])
def test_printed_lines_reach_the_log_callbacks(tmp_path, monkeypatch, unbuffered):
    monkeypatch.setattr(logger, "logs", deque(maxlen=10))
    with open(tmp_path / "out.txt", "wb", buffering=0) as raw:
        original = io.TextIOWrapper(raw, encoding="utf-8", write_through=unbuffered)
        stream = logger.LogInterceptor(original)
        print("before any callback", file=stream)
        received = []
        stream.on_flush(lambda entries: received.append("".join(entry["m"] for entry in entries)))

        print("a node", "prints", file=stream)
        print("no newline yet", end="", file=stream)

        assert received == ["a node prints\n"]
        assert (tmp_path / "out.txt").read_text().endswith("prints\nno newline yet") is unbuffered
        stream.flush()
        assert received[1:] == ["no newline yet"]
        assert stream._logs_since_flush == []


def test_log_callback_that_prints_does_not_recurse(monkeypatch):
    monkeypatch.setattr(logger, "logs", deque(maxlen=10))
    original = io.TextIOWrapper(io.BytesIO(), encoding="utf-8")
    stream = logger.LogInterceptor(original)
    received = []

    def callback(entries):
        print("sending", file=stream)
        received.append("".join(entry["m"] for entry in entries))

    stream.on_flush(callback)
    print("first", file=stream)
    print("second", file=stream)

    assert received == ["first\n", "sending\nsecond\n"]
