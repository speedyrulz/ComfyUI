import asyncio
import json
import os

import pytest
from aiohttp import web

from app.app_settings import AppSettings

pytestmark = pytest.mark.asyncio


class FakeUserManager:
    def __init__(self, path):
        self.path = path

    def get_request_user_filepath(self, request, file, **kwargs):
        return self.path


class FakeRequest:
    def __init__(self, body, setting_id=None, delay=0.0):
        self.match_info = {"id": setting_id}
        self.body = body
        self.delay = delay

    async def json(self):
        await asyncio.sleep(self.delay)
        return self.body


def get_handlers(settings):
    routes = web.RouteTableDef()
    settings.add_routes(routes)
    return {(r.method, r.path): r.handler for r in routes}


async def test_h2_concurrent_post_setting_keeps_both_updates(tmp_path):
    path = str(tmp_path / "comfy.settings.json")
    handlers = get_handlers(AppSettings(FakeUserManager(path)))
    post_setting = handlers[("POST", "/settings/{id}")]

    await asyncio.gather(post_setting(FakeRequest("1", "Setting.A", 0.05)), post_setting(FakeRequest("2", "Setting.B", 0.05)))

    with open(path) as f:
        assert json.load(f) == {"Setting.A": "1", "Setting.B": "2"}


async def test_h2_concurrent_post_settings_keeps_both_updates(tmp_path):
    path = str(tmp_path / "comfy.settings.json")
    handlers = get_handlers(AppSettings(FakeUserManager(path)))
    post_settings = handlers[("POST", "/settings")]

    await asyncio.gather(post_settings(FakeRequest({"Setting.A": 1}, delay=0.05)), post_settings(FakeRequest({"Setting.B": 2}, delay=0.05)))

    with open(path) as f:
        assert json.load(f) == {"Setting.A": 1, "Setting.B": 2}


def test_h2_save_settings_is_atomic(tmp_path, monkeypatch):
    path = str(tmp_path / "comfy.settings.json")
    with open(path, "w") as f:
        json.dump({"old": 1}, f)
    app_settings = AppSettings(FakeUserManager(path))

    def crash(*args, **kwargs):
        raise OSError("crash before the new file is in place")

    monkeypatch.setattr(os, "replace", crash)
    try:
        app_settings.save_settings(None, {"new": 2})
    except OSError:
        pass

    with open(path) as f:
        assert json.load(f) == {"old": 1}


def test_h2_save_settings_writes_indented_json(tmp_path):
    path = str(tmp_path / "comfy.settings.json")
    AppSettings(FakeUserManager(path)).save_settings(None, {"a": 1})

    with open(path) as f:
        assert f.read() == json.dumps({"a": 1}, indent=4)
    assert os.listdir(tmp_path) == ["comfy.settings.json"]


def test_get_settings_reads_a_utf8_file_with_a_bom(tmp_path):
    path = tmp_path / "comfy.settings.json"
    path.write_bytes(b"\xef\xbb\xbf" + json.dumps({"Setting.Name": "caf\u00e9"}, ensure_ascii=False).encode("utf-8"))

    assert AppSettings(FakeUserManager(str(path))).get_settings(None) == {"Setting.Name": "caf\u00e9"}


async def test_unreadable_settings_are_kept_aside_before_a_post_replaces_them(tmp_path):
    path = tmp_path / "comfy.settings.json"
    original = b'{"Setting.A": 1,\n "Setting.B": 2,}'
    path.write_bytes(original)
    handlers = get_handlers(AppSettings(FakeUserManager(str(path))))

    await handlers[("POST", "/settings")](FakeRequest({"Setting.C": 3}))

    assert json.loads(path.read_text()) == {"Setting.C": 3}
    assert (tmp_path / "comfy.settings.json.corrupt").read_bytes() == original


def test_get_settings_still_answers_with_an_empty_dict_for_an_unreadable_file(tmp_path):
    path = tmp_path / "comfy.settings.json"
    path.write_bytes(b"{nope")

    assert AppSettings(FakeUserManager(str(path))).get_settings(None) == {}
