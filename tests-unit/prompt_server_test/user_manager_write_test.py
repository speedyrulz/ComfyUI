import asyncio
import json
import os

import pytest
from aiohttp import web

from app.user_manager import UserManager


@pytest.fixture
def user_manager(tmp_path):
    um = UserManager()
    um.get_request_user_filepath = lambda req, file, **kwargs: os.path.join(
        tmp_path, file
    ) if file else tmp_path
    return um


@pytest.mark.asyncio
async def test_concurrent_post_without_overwrite_creates_file_once(aiohttp_client, user_manager, tmp_path):
    app = web.Application()
    routes = web.RouteTableDef()
    user_manager.add_routes(routes)
    app.add_routes(routes)
    client = await aiohttp_client(app)

    release = asyncio.Event()

    async def body(content):
        yield content
        await release.wait()

    async def post(content):
        return await client.post("/userdata/new.txt?overwrite=false", data=body(content))

    first = asyncio.create_task(post(b"first"))
    second = asyncio.create_task(post(b"second"))
    await asyncio.sleep(0.5)
    release.set()
    statuses = sorted(r.status for r in await asyncio.gather(first, second))

    assert statuses == [200, 409]
    assert (tmp_path / "new.txt").read_bytes() in (b"first", b"second")
    assert os.listdir(tmp_path) == ["new.txt"]


def test_add_user_keeps_users_file_when_write_fails(user_manager, tmp_path, monkeypatch):
    user_manager.get_users_file = lambda: str(tmp_path / "users.json")
    (tmp_path / "users.json").write_text('{"old_id": "old"}')

    def broken_dump(obj, f, *args, **kwargs):
        f.write('{"old_id": "old", "ne')
        raise OSError("disk full")

    monkeypatch.setattr(json, "dump", broken_dump)
    with pytest.raises(OSError):
        user_manager.add_user("new")

    assert json.loads((tmp_path / "users.json").read_text()) == {"old_id": "old"}
    assert os.listdir(tmp_path) == ["users.json"]
