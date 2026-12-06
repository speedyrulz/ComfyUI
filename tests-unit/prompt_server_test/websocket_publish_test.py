import asyncio
import base64
import os
import socket
from unittest.mock import MagicMock

import aiohttp
import pytest
import pytest_asyncio
import torch
from aiohttp import web
from aiohttp.test_utils import TestServer

from comfy.cli_args import args

if not torch.cuda.is_available():
    args.cpu = True

import nodes  # noqa: E402
import server  # noqa: E402
from app.assets.manager import NoAssets  # noqa: E402


pytestmark = pytest.mark.asyncio


@pytest_asyncio.fixture
async def ws_server():
    prompt_server = server.PromptServer(asyncio.get_running_loop(), NoAssets(server.args))
    handler = next(r.handler for r in prompt_server.routes if getattr(r, "path", None) == "/ws")
    app = web.Application()
    app.router.add_get("/ws", handler)
    test_server = TestServer(app)
    await test_server.start_server()
    yield prompt_server, test_server.port
    await test_server.close()


async def collect(ws, received):
    async for msg in ws:
        if msg.type == aiohttp.WSMsgType.TEXT:
            received.append(msg.json())


async def wait_for(condition, timeout=5.0):
    async def poll():
        while not condition():
            await asyncio.sleep(0.01)

    await asyncio.wait_for(poll(), timeout)


async def test_h4_old_handler_ending_keeps_reconnected_socket(ws_server):
    prompt_server, port = ws_server
    async with aiohttp.ClientSession() as session:
        old = await session.ws_connect(f"http://127.0.0.1:{port}/ws?clientId=abc")
        await wait_for(lambda: "abc" in prompt_server.sockets)
        old_ws = prompt_server.sockets["abc"]
        new = await session.ws_connect(f"http://127.0.0.1:{port}/ws?clientId=abc")
        await wait_for(lambda: prompt_server.sockets.get("abc") is not old_ws)
        new_ws = prompt_server.sockets["abc"]
        received = []
        reader = asyncio.create_task(collect(new, received))

        await old.close()
        await wait_for(lambda: old_ws.closed)
        await asyncio.sleep(0.1)

        assert prompt_server.sockets["abc"] is new_ws
        assert "abc" in prompt_server.sockets_metadata
        await prompt_server.send_json("progress", {"n": 1}, "abc")
        await wait_for(lambda: {"type": "progress", "data": {"n": 1}} in received)
        reader.cancel()
        await new.close()


async def test_h3_unserialisable_message_does_not_end_publish_loop(ws_server):
    prompt_server, port = ws_server
    async with aiohttp.ClientSession() as session:
        client = await session.ws_connect(f"http://127.0.0.1:{port}/ws?clientId=abc")
        received = []
        reader = asyncio.create_task(collect(client, received))
        await wait_for(lambda: "abc" in prompt_server.sockets)
        publish = asyncio.create_task(prompt_server.publish_loop())

        prompt_server.messages.put_nowait(("executed", {"ui": {1, 2}}, None))
        prompt_server.messages.put_nowait(("progress", {"n": 2}, None))

        await wait_for(lambda: {"type": "progress", "data": {"n": 2}} in received)
        assert not publish.done()
        publish.cancel()
        reader.cancel()
        await client.close()


async def test_h1_stalled_client_is_dropped_and_others_keep_receiving(ws_server, monkeypatch):
    monkeypatch.setattr(server, "SOCKET_SEND_TIMEOUT", 2)
    prompt_server, port = ws_server
    payload = "x" * 1000000

    stalled = socket.socket()
    stalled.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4096)
    stalled.connect(("127.0.0.1", port))
    key = base64.b64encode(os.urandom(16)).decode()
    stalled.sendall((f"GET /ws?clientId=stalled HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nUpgrade: websocket\r\n"
                     f"Connection: Upgrade\r\nSec-WebSocket-Key: {key}\r\nSec-WebSocket-Version: 13\r\n\r\n").encode())
    async with aiohttp.ClientSession() as session:
        healthy = await session.ws_connect(f"http://127.0.0.1:{port}/ws?clientId=healthy", max_msg_size=0)
        received = []
        reader = asyncio.create_task(collect(healthy, received))
        await wait_for(lambda: {"stalled", "healthy"} <= set(prompt_server.sockets))
        publish = asyncio.create_task(prompt_server.publish_loop())

        total = 30
        for i in range(total):
            prompt_server.messages.put_nowait(("progress", {"n": i, "pad": payload}, None))

        await wait_for(lambda: sum(m["type"] == "progress" for m in received) == total, timeout=30)
        assert "stalled" not in prompt_server.sockets
        assert "stalled" not in prompt_server.sockets_metadata
        assert "healthy" in prompt_server.sockets
        publish.cancel()
        reader.cancel()
        await healthy.close()
    stalled.close()
    await asyncio.gather(*prompt_server.closing_sockets, return_exceptions=True)


async def test_h9_interrupt_with_prompt_id_uses_atomic_check(ws_server, monkeypatch):
    prompt_server, port = ws_server
    prompt_server.prompt_queue = MagicMock()
    # The targeted prompt finished after it was listed as running, so nothing may be interrupted.
    prompt_server.prompt_queue.get_current_queue.return_value = ([(0, "p1", {}, {}, [])], [])
    prompt_server.prompt_queue.interrupt_if_running.return_value = False
    interrupted = []
    monkeypatch.setattr(nodes, "interrupt_processing", lambda *a: interrupted.append(1))
    handler = next(r.handler for r in prompt_server.routes if getattr(r, "path", None) == "/interrupt")
    request = MagicMock()

    async def body():
        return {"prompt_id": "p1"}

    request.json = body
    response = await handler(request)

    assert response.status == 200
    prompt_server.prompt_queue.interrupt_if_running.assert_called_once_with("p1")
    assert interrupted == []
