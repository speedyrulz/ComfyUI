import asyncio
import json

import torch

from comfy.cli_args import args

if not torch.cuda.is_available():
    args.cpu = True

import comfy.memory_management  # noqa: E402
import comfy.model_management as mm  # noqa: E402
import server  # noqa: E402
from app.assets.manager import NoAssets  # noqa: E402


def test_system_stats_leaves_the_torch_allocator_alone_while_a_prompt_runs(monkeypatch):
    device = torch.device("cuda", 0)
    allocator_reads = []
    tasks = 0
    driver_free = 700

    def memory_stats(dev):
        allocator_reads.append(tasks)
        return {"active_bytes.all.current": 100, "reserved_bytes.all.current": 150}

    monkeypatch.setattr(mm, "get_torch_device", lambda: device)
    monkeypatch.setattr(mm, "get_all_torch_devices", lambda: [device])
    monkeypatch.setattr(mm, "get_torch_device_name", str)
    monkeypatch.setattr(torch.cuda, "memory_stats", memory_stats)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda dev: (driver_free, 1000))
    monkeypatch.setattr(comfy.memory_management, "aimdo_enabled", True)

    prompt_server = server.PromptServer(None, NoAssets(server.args))
    monkeypatch.setattr(prompt_server.prompt_queue, "get_tasks_remaining", lambda: tasks)
    handler = next(r.handler for r in prompt_server.routes if getattr(r, "path", None) == "/system_stats")

    def vram():
        entry = json.loads(asyncio.run(handler(None)).body)["devices"][0]
        return [entry[k] for k in ("vram_total", "vram_free", "torch_vram_total", "torch_vram_free")]

    assert vram() == [1000, 750, 150, 50]
    idle_reads = len(allocator_reads)

    tasks, driver_free = 1, 200
    assert vram() == [1000, 200, 150, 50]
    assert len(allocator_reads) == idle_reads

    tasks = 0
    assert vram() == [1000, 250, 150, 50]
    assert len(allocator_reads) > idle_reads
