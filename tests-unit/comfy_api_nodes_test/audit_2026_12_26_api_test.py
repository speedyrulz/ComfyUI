import asyncio
from types import SimpleNamespace

import pytest
import torch

from comfy.cli_args import args

if not torch.cuda.is_available():
    args.cpu = True

import comfy.model_management as mm  # noqa: E402
import execution  # noqa: E402
import nodes  # noqa: E402
from comfy_api.latest import io  # noqa: E402
from comfy_api_nodes.util._helpers import sleep_with_interrupt  # noqa: E402
from server import PromptServer  # noqa: E402

@pytest.fixture(autouse=True)
def clean_state(monkeypatch):
    monkeypatch.setattr(PromptServer, "instance", SimpleNamespace(send_progress_text=lambda *a, **k: None), raising=False)
    yield
    mm.interrupt_current_processing(False)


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
