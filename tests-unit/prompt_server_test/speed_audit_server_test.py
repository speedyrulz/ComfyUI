import asyncio
import json
import threading
from types import SimpleNamespace

import pytest
import torch
from aiohttp import web
from PIL import Image

from comfy.cli_args import args

if not torch.cuda.is_available():
    args.cpu = True

import folder_paths  # noqa: E402
import nodes  # noqa: E402
import server  # noqa: E402
from app.assets.manager import NoAssets  # noqa: E402
from app.model_manager import ModelFileManager  # noqa: E402


@pytest.mark.asyncio
async def test_object_info_reads_legacy_input_types_once(monkeypatch):
    calls = []

    class Counter:
        @classmethod
        def INPUT_TYPES(cls):
            calls.append(1)
            return {"required": {"b": ("INT",), "a": ("FLOAT",)}, "optional": {"c": ("STRING",)}}

        RETURN_TYPES = ("INT",)
        FUNCTION = "run"

    monkeypatch.setitem(nodes.NODE_CLASS_MAPPINGS, "SpeedAuditCounter", Counter)
    prompt_server = server.PromptServer(asyncio.get_running_loop(), NoAssets(server.args))
    handler = next(r.handler for r in prompt_server.routes if getattr(r, "path", None) == "/object_info/{node_class}")

    resp = await handler(SimpleNamespace(match_info={"node_class": "SpeedAuditCounter"}))
    info = json.loads(resp.body)["SpeedAuditCounter"]

    assert len(calls) == 1
    assert info["input_order"] == {"required": ["b", "a"], "optional": ["c"]}
    assert info["input"]["required"]["b"] == ["INT"]


@pytest.mark.asyncio
async def test_model_preview_is_encoded_off_the_event_loop(tmp_path, monkeypatch):
    (tmp_path / "model.ckpt").write_bytes(b"x")
    Image.new("RGB", (16, 8), (255, 0, 0)).save(tmp_path / "model.preview.png")
    monkeypatch.setitem(folder_paths.folder_names_and_paths, "speed_audit", ([str(tmp_path)], {".ckpt"}))
    routes = web.RouteTableDef()
    ModelFileManager().add_routes(routes)
    handler = next(r.handler for r in routes if r.path.startswith("/experiment/models/preview/"))

    loop_ran = threading.Event()
    released = []
    save = Image.Image.save

    def slow_save(self, *args, **kwargs):
        # Only the event loop can set loop_ran; if the save runs on the loop, this times out.
        released.append(loop_ran.wait(2))
        return save(self, *args, **kwargs)

    monkeypatch.setattr(Image.Image, "save", slow_save)

    async def heartbeat():
        await asyncio.sleep(0.01)
        loop_ran.set()

    request = SimpleNamespace(match_info={"folder": "speed_audit", "path_index": "0", "filename": "model.ckpt"})
    resp, _ = await asyncio.gather(handler(request), heartbeat())

    assert released == [True]
    assert resp.status == 200 and resp.content_type == "image/webp"
    assert resp.body[:4] == b"RIFF" and resp.body[8:12] == b"WEBP"
