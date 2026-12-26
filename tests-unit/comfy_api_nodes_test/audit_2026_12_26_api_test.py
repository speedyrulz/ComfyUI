import asyncio
from types import SimpleNamespace

import pytest
import torch
from aiohttp import web
from aiohttp.test_utils import TestServer

from comfy.cli_args import args

if not torch.cuda.is_available():
    args.cpu = True

import comfy.model_management as mm  # noqa: E402
import execution  # noqa: E402
import nodes  # noqa: E402
from comfy_api.latest import io  # noqa: E402
from comfy_api_nodes.util import client  # noqa: E402
from comfy_api_nodes.util._helpers import sleep_with_interrupt  # noqa: E402
from comfy_api_nodes.util.common_exceptions import ProcessingInterrupted  # noqa: E402
from server import PromptServer  # noqa: E402

NODE = type("Node", (), {"hidden": SimpleNamespace(
    unique_id="1", auth_token_comfy_org=None, api_key_comfy_org="key", comfy_usage_source=None
)})


@pytest.fixture(autouse=True)
def clean_state(monkeypatch):
    monkeypatch.setattr(PromptServer, "instance", SimpleNamespace(send_progress_text=lambda *a, **k: None), raising=False)
    yield
    mm.interrupt_current_processing(False)


def with_server(monkeypatch, handler, call, timeout=8):
    """Answer every request with `handler` while awaiting `call()`."""
    async def run():
        app = web.Application()
        app.router.add_route("*", "/{path:.*}", handler)
        async with TestServer(app, shutdown_timeout=0.1) as server:
            monkeypatch.setattr(args, "comfy_api_base", str(server.make_url("/")))
            return await asyncio.wait_for(call(), timeout)
    return asyncio.run(run())


def test_cancelled_partner_node_ends_the_prompt_as_interrupted(monkeypatch):
    class Waiting(io.ComfyNode):
        @classmethod
        def define_schema(cls):
            return io.Schema(node_id="Waiting", inputs=[], outputs=[], is_output_node=True)

        @classmethod
        async def execute(cls):
            mm.interrupt_current_processing()
            await sleep_with_interrupt(5, cls)

    monkeypatch.setitem(nodes.NODE_CLASS_MAPPINGS, "Waiting", Waiting)
    server = SimpleNamespace(client_id=None, last_node_id=None, send_sync=lambda *a: None)
    executor = execution.PromptExecutor(server, cache_args={"ram": 0, "ram_inactive": 0})
    run = asyncio.run(executor.execute_async({"1": {"class_type": "Waiting", "inputs": {}}}, "p", {}, ["1"]))
    assert not run.success
    assert [event for event, _ in run.status_messages if event.startswith("execution_")][-1] == "execution_interrupted"


def test_cancel_stops_a_hanging_status_poll_and_the_provider_task(monkeypatch):
    requests = []

    async def handler(request):
        requests.append(request.path)
        if request.path == "/status":
            mm.interrupt_current_processing()
            await asyncio.sleep(60)
        return web.json_response({})

    with pytest.raises(ProcessingInterrupted):
        with_server(monkeypatch, handler, lambda: client.poll_op_raw(
            NODE, client.ApiEndpoint("/status"), status_extractor=lambda r: r["status"],
            cancel_endpoint=client.ApiEndpoint("/cancel", "POST"),
        ))
    assert requests == ["/status", "/cancel"]


def test_cancel_stops_the_download_of_a_json_answer(monkeypatch):
    async def handler(request):
        response = web.StreamResponse(headers={"Content-Type": "application/json"})
        await response.prepare(request)
        await response.write(b'{"image": "')
        mm.interrupt_current_processing()
        await asyncio.sleep(60)

    with pytest.raises(ProcessingInterrupted):
        with_server(monkeypatch, handler, lambda: client.sync_op_raw(NODE, client.ApiEndpoint("/image", "POST"), data={}))
