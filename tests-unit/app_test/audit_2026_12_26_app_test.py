import os
import stat
from urllib.parse import quote

import pytest
from aiohttp import web
from yarl import URL

import folder_paths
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
