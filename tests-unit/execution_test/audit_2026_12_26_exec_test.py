import functools
import asyncio
import hashlib
import heapq
import io
import json
import signal
import sys
import uuid
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch
from aiohttp import FormData
from aiohttp.test_utils import TestClient, TestServer
from PIL import Image

from comfy.cli_args import args

if not torch.cuda.is_available():
    args.cpu = True

import comfy.model_management  # noqa: E402
import comfy_extras.nodes_loop as nodes_loop  # noqa: E402
import execution  # noqa: E402
import folder_paths  # noqa: E402
import main  # noqa: E402
import node_helpers  # noqa: E402
import nodes  # noqa: E402
import server  # noqa: E402
from comfy_execution import caching, progress  # noqa: E402
from comfy_execution.graph import DynamicPrompt  # noqa: E402
from comfy_execution.jobs import get_job  # noqa: E402


class FakeServer:
    client_id = None
    last_node_id = None
    last_prompt_id = None
    sockets_metadata = {}

    def __init__(self):
        self.sent = []
        self.workflow_metadata = {}

    def send_sync(self, event, data, sid=None):
        self.sent.append((event, data))

    def queue_updated(self):
        pass


@pytest.fixture
def register(monkeypatch):
    """Register a V1 node class built from its run function."""
    def add(name, run, inputs=(), returns=(), output=False, **attributes):
        monkeypatch.setitem(nodes.NODE_CLASS_MAPPINGS, name, type(name, (), {
            "INPUT_TYPES": classmethod(lambda cls: {"required": {x: ("INT",) for x in inputs}}),
            "RETURN_TYPES": returns, "FUNCTION": "run", "OUTPUT_NODE": output, "CATEGORY": "test", "run": run, **attributes,
        }))
    return add


def make_executor():
    return execution.PromptExecutor(FakeServer(), cache_type=False, cache_args={"ram": 0, "ram_inactive": 0})


def node(class_type, **inputs):
    return {"class_type": class_type, "inputs": inputs}


def with_server(use):
    """Run use(client, prompt_server) against a real PromptServer that has no prompt worker."""
    async def run():
        assets = MagicMock(enabled=False)
        assets.register_upload.return_value = None
        prompt_server = server.PromptServer(asyncio.get_running_loop(), assets)
        prompt_server.app.add_routes(prompt_server.routes)
        async with TestClient(TestServer(prompt_server.app)) as client:
            return await use(client, prompt_server)
    return asyncio.run(run())


@pytest.fixture
def input_dir(tmp_path):
    previous = folder_paths.get_input_directory()
    folder_paths.set_input_directory(str(tmp_path))
    yield tmp_path
    folder_paths.set_input_directory(previous)


@pytest.fixture(autouse=True)
def no_gc(monkeypatch):
    monkeypatch.setattr(main.gc, "collect", lambda: 0)  # the idle worker collects, which takes a second with torch loaded


def run_worker(prompts, executor=None, sensitive={}):
    """Run the prompts, as {id: (prompt, outputs)}, through the worker loop of main.py and return the history."""
    executor = executor or make_executor()

    async def run():
        queue = execution.PromptQueue(executor.server)
        for number, (prompt_id, (prompt, outputs)) in enumerate(prompts.items()):
            queue.put((number, prompt_id, prompt, {}, outputs, sensitive))
        worker = asyncio.create_task(main.prompt_worker_loop(queue, executor.server, MagicMock(), executor))
        while queue.get_tasks_remaining() and not worker.done():
            await asyncio.sleep(0.005)
        if worker.done():
            worker.result()
        worker.cancel()
        return queue.get_history()
    return asyncio.run(run())


class BadRepr:
    def __repr__(self):
        raise RuntimeError("cannot format")


async def awaits_cancelled_task(self):
    task = asyncio.create_task(asyncio.sleep(10))
    await asyncio.sleep(0)
    task.cancel()
    await task


async def async_exit(self):
    sys.exit(2)


def fail(self, v):
    raise ValueError("node error")


FAILURES = {
    "input linked to a removed node": ({"1": node("Num", old=["77", 0]), "2": node("Out", v=["1", 0])}, "", "Node 77 not found"),
    "input linked to a missing output of a cached node": ({"0": node("Num"), "1": node("Num", old=["0", 9]), "2": node("Out", v=["1", 0])}, "", "list index out of range"),
    "typo in FUNCTION": ({"1": node("Typo"), "2": node("Out", v=["1", 0])}, "1", "no attribute 'runn'"),
    "fewer outputs than declared by a cached node": ({"5": node("Fewer"), "2": node("Out", v=["5", 1])}, "", "list index out of range"),
    "async node awaits a cancelled task": ({"1": node("Cancelled"), "2": node("Out", v=["1", 0])}, "1", "CancelledError"),
    "sys.exit": ({"1": node("Exit"), "2": node("Out", v=["1", 0])}, "1", "SystemExit(2)"),
    "async sys.exit": ({"1": node("AsyncExit"), "2": node("Out", v=["1", 0])}, "1", "SystemExit(2)"),
    "input with a raising __repr__": ({"1": node("MakeBad"), "2": node("Fail", v=["1", 0])}, "2", "node error"),
}


@pytest.mark.parametrize("prompt, node_id, message", FAILURES.values(), ids=FAILURES.keys())
def test_error_outside_a_node_fails_only_its_prompt(register, prompt, node_id, message):
    register("Num", lambda self: (1,), returns=("INT",))
    register("Out", lambda self, v: {"ui": {"text": [str(v)]}}, ["v"], output=True)
    register("Typo", None, returns=("INT",), FUNCTION="runn")
    register("Fewer", lambda self: (1,), returns=("INT", "INT"))
    register("Cancelled", awaits_cancelled_task, returns=("INT",))
    register("Exit", lambda self: sys.exit(2), returns=("INT",))
    register("AsyncExit", async_exit, returns=("INT",))
    register("MakeBad", lambda self: (BadRepr(),), returns=("INT",))
    register("Fail", fail, ["v"], output=True)
    good = ({"0": node("Num"), "5": node("Fewer"), "8": node("Out", v=["5", 0]), "9": node("Out", v=["0", 0])}, ["8", "9"])

    history = run_worker({"before": good, "bad": (prompt, ["2"]), "after": good})

    assert {prompt_id: item["status"]["status_str"] for prompt_id, item in history.items()} == {"before": "success", "bad": "error", "after": "success"}
    job = get_job("bad", [], [], history)
    assert job["status"] == "failed"
    error = job["execution_error"]
    assert message in error["exception_message"]
    # The frontend parses these as strings and drops the whole job list if one of them is null.
    assert (error["node_id"], error["node_type"]) == (node_id, prompt[node_id]["class_type"] if node_id else "")
    assert error["exception_type"] and all(isinstance(line, str) for line in error["traceback"])


def test_cancel_outside_a_node_is_reported_as_cancelled(register):
    def is_changed(**kwargs):
        raise comfy.model_management.InterruptProcessingException()

    register("Out", lambda self: (), output=True, IS_CHANGED=is_changed)
    executor = make_executor()
    history = run_worker({"a": ({"1": node("Out")}, ["1"])}, executor)
    assert get_job("a", [], [], history)["status"] == "cancelled"
    assert "execution_interrupted" in [event for event, _ in executor.server.sent]


def test_worker_survives_an_executor_that_fails_itself(register):
    class BrokenHandler(progress.ProgressHandler):
        def reset(self):
            raise RuntimeError("reset failed")

    register("AddsHandler", lambda self: progress.add_progress_handler(BrokenHandler("broken")) or (), output=True)
    register("Out", lambda self: (), output=True)
    history = run_worker({"a": ({"1": node("AddsHandler")}, ["1"]), "b": ({"1": node("Out")}, ["1"])})
    assert [history[prompt_id]["status"]["status_str"] for prompt_id in ("a", "b")] == ["error", "success"]


def test_ctrl_c_still_stops_an_executor_on_the_main_thread(register, request):
    # A shell starts background jobs with SIGINT ignored, and Python then installs no handler.
    request.addfinalizer(functools.partial(signal.signal, signal.SIGINT, signal.signal(signal.SIGINT, signal.default_int_handler)))
    register("Interrupts", lambda self: signal.raise_signal(signal.SIGINT) or (1,), returns=("INT",))
    register("Out", lambda self, v: (), ["v"], output=True)
    with pytest.raises(KeyboardInterrupt):
        make_executor().execute({"1": node("Interrupts"), "2": node("Out", v=["1", 0])}, "prompt", {}, ["2"])


def test_queue_runs_equal_numbers_in_the_order_sent():
    queue = execution.PromptQueue(FakeServer())
    # The last two are the same request sent twice, so nothing but the number may be compared.
    for number, prompt_id in ((1, "d"), (1, "a"), (2, "b"), (-1, "z"), (1, "c"), (2, "a"), (2, "a")):
        queue.put((number, prompt_id, {}, {}, [], {}))
    assert queue.delete_queue_item(lambda item: item[1] == "c")
    assert [queue.get()[0][:2] for _ in range(6)] == [(-1, "z"), (1, "d"), (1, "a"), (2, "b"), (2, "a"), (2, "a")]


def test_queue_reordered_by_a_custom_node_still_runs_the_lowest_number_first():
    queue = execution.PromptQueue(FakeServer())
    numbers = [17, 72, 97, 8, 32, 15, 63, 97, 57, 60, 83, 48]
    for number in numbers:
        heapq.heappush(queue.queue, (number, str(uuid.uuid4()), {}, {}, [], {}))
    queue.put((50, "sent", {}, {}, [], {}))
    assert [queue.get()[0][0] for _ in range(13)] == sorted(numbers + [50])


@pytest.mark.parametrize("make_cache", [caching.LRUCache, caching.RAMPressureCache])
def test_expanded_nodes_get_their_cache_key_built_once(register, monkeypatch, make_cache):
    register("Add", lambda self, v: (v,), ["v"], ("INT",))
    built = []
    get_node_signature = caching.CacheKeySetInputSignature.get_node_signature

    async def count(self, dynprompt, node_id):
        built.append(node_id)
        return await get_node_signature(self, dynprompt, node_id)

    monkeypatch.setattr(caching.CacheKeySetInputSignature, "get_node_signature", count)

    async def expand():
        dynprompt = DynamicPrompt({"1": node("Add", v=1)})
        cache = make_cache(caching.CacheKeySetInputSignature)
        await cache.set_prompt(dynprompt, ["1"], execution.IsChangedCache("prompt", dynprompt, cache))
        for i in range(3):
            dynprompt.add_ephemeral_node(f"1.{i}", node("Add", v=["1", 0]), "1", "1")
        subcache = await cache.ensure_subcache_for("1", {"1.0", "1.1", "1.2"})
        subcache.clean_unused()
        await cache.set("1.2", execution.CacheEntry(None, [[5]]))
        assert (await cache.get("1.0")).outputs == [[5]]  # the same node with the same input
        return cache.all_node_ids()

    assert asyncio.run(expand()) == {"1", "1.0", "1.1", "1.2"}
    assert sorted(built) == ["1", "1.0", "1.1", "1.2"]


def test_cancelling_jobs_does_not_copy_the_queued_workflows():
    copies = []

    class Workflow(dict):
        def __deepcopy__(self, memo):
            copies.append(1)
            return self

    async def use(client, prompt_server):
        ids = [str(uuid.uuid4()) for _ in range(4)]
        for number, prompt_id in enumerate(ids):
            prompt_server.prompt_queue.put((number, prompt_id, Workflow(), {}, [], {}))
        response = await client.post("/api/jobs/cancel", json={"job_ids": ids[1:3] + [str(uuid.uuid4())]})
        assert (response.status, await response.json()) == (200, {"cancelled": True})
        assert [item[1] for item in prompt_server.prompt_queue.queue] == [ids[0], ids[3]]

    with_server(use)
    assert copies == []


def test_upload_only_hashes_files_of_the_same_size(input_dir, monkeypatch):
    hashed = []

    class Hasher:
        def __init__(self, data=b""):
            self.hash = hashlib.sha256()
            self.update(data)

        def update(self, data):
            hashed.append(data)
            self.hash.update(data)

        def hexdigest(self):
            return self.hash.hexdigest()

    monkeypatch.setattr(node_helpers, "hasher", lambda: Hasher)
    for name, data in (("image.png", b"longer"), ("image (1).png", b"cccc"), ("image (2).png", b"")):
        (input_dir / name).write_bytes(data)

    async def upload_twice(client, prompt_server):
        names = []
        for _ in range(2):
            form = FormData()
            form.add_field("image", b"dddd", filename="image.png")
            names.append((await (await client.post("/upload/image", data=form)).json())["name"])
        return names

    # The second upload is found to be a duplicate of the first.
    assert with_server(upload_twice) == ["image (3).png", "image (3).png"]
    assert (input_dir / "image (3).png").read_bytes() == b"dddd"
    assert len(list(input_dir.iterdir())) == 4
    assert [data for data in hashed if data] == [b"dddd", b"cccc", b"dddd", b"cccc", b"dddd"]


@pytest.mark.parametrize("max_concurrent, status", [(1, 200), (2, 400)])
def test_prompt_id_already_in_flight_is_refused_when_prompts_overlap(register, monkeypatch, max_concurrent, status):
    register("Out", lambda self: (), output=True)
    monkeypatch.setattr(args, "max_concurrent_workflows", max_concurrent)

    async def use(client, prompt_server):
        queue = prompt_server.prompt_queue

        async def post(prompt_id):
            response = await client.post("/prompt", json={"prompt": {"1": node("Out")}, "prompt_id": prompt_id})
            return response.status, (await response.json()).get("error", {}).get("type")

        first, second = str(uuid.uuid4()), str(uuid.uuid4())
        refused = (status, None if status == 200 else "duplicate_prompt_id")
        assert await post(first) == (200, None)
        assert await post(first) == refused  # still queued
        queue.wipe_queue()
        assert await post(first) == (200, None)
        _, item_id = queue.get()
        assert await post(first) == refused  # running
        assert await post(second) == (200, None)
        queue.wipe_queue()
        queue.task_done(item_id, {}, None)
        assert await post(first) == (200, None)  # finished

    with_server(use)


def test_prompt_that_is_not_in_api_format_is_refused(register):
    register("Out", lambda self: (), output=True)
    saved_workflow = {"last_node_id": 1, "nodes": [{"id": 1, "type": "Out", "inputs": []}], "links": [], "version": 0.4}
    not_api = [saved_workflow, [], "{}", {"1": None}, {"1": node(["Out"])}, {"1": {"class_type": "Out", "inputs": None}}]
    no_type = {"1": {"class_type": None, "inputs": {}, "_meta": {"title": "Gone"}}}

    async def use(client, prompt_server):
        async def post(prompt):
            response = await client.post("/prompt", json={"prompt": prompt})
            return response.status, (await response.json()).get("error", {}).get("type")

        assert [await post(prompt) for prompt in not_api] == [(400, "invalid_prompt")] * len(not_api)
        assert await post(no_type) == (400, "missing_node_type")  # names the node, so it keeps its own error
        assert await post({"1": {"class_type": "Out"}}) == (200, None)

    with_server(use)


@pytest.mark.parametrize("sensitive", [{}, {"auth_token_comfy_org": "TOKEN", "api_key_comfy_org": "KEY"}])
def test_account_key_and_token_stay_out_of_the_history(register, sensitive):
    used = []

    def run(self, v, key=None, token=None):
        used.append((key, token))
        raise RuntimeError("the service is down")

    register("Api", run, output=True, INPUT_TYPES=classmethod(lambda cls: {
        "required": {"v": ("INT",)}, "hidden": {"key": "API_KEY_COMFY_ORG", "token": "AUTH_TOKEN_COMFY_ORG"},
    }))
    executor = make_executor()
    history = run_worker({"a": ({"1": node("Api", v=3)}, ["1"])}, executor, sensitive)
    assert used == [(sensitive.get("api_key_comfy_org"), sensitive.get("auth_token_comfy_org"))]
    error = get_job("a", [], [], history)["execution_error"]
    assert "the service is down" in error["exception_message"]
    assert error["current_inputs"]["v"] == [3]
    for text in (str(history), str(executor.server.sent)):
        assert "TOKEN" not in text and "KEY" not in text


def test_error_with_inf_and_nan_inputs_is_valid_json(register):
    register("Numbers", lambda self: ([1, 2.5, float("inf"), -float("inf"), float("nan")],), returns=("FLOAT",), OUTPUT_IS_LIST=(True,))
    register("Fail", fail, ["v"], output=True, INPUT_IS_LIST=True)
    history = run_worker({"a": ({"1": node("Numbers"), "2": node("Fail", v=["1", 0])}, ["2"])})
    json.dumps(history, allow_nan=False)
    assert get_job("a", [], [], history)["execution_error"]["current_inputs"] == {"v": [1, 2.5, "inf", "-inf", "nan"]}


def test_node_fed_by_an_empty_list_says_so(register):
    register("Empty", lambda self: ([],), returns=("INT",), OUTPUT_IS_LIST=(True,))
    register("Out", lambda self, v, w: (), ["v", "w"], output=True)
    history = run_worker({"a": ({"1": node("Empty"), "2": node("Out", v=5, w=["1", 0])}, ["2"])})
    error = get_job("a", [], [], history)["execution_error"]
    assert error["exception_message"].strip() == "The list linked to 'w' is empty, so this node has nothing to run on."
    assert error["node_id"] == "2"


@pytest.mark.parametrize("linked", [False, True])
@pytest.mark.parametrize("accumulate, expected", [(False, [3]), (True, [0, 1, 2, 3])])
def test_end_loop_accumulate_can_be_linked(register, monkeypatch, linked, accumulate, expected):
    for name, node_class in nodes_loop.NODE_CLASS_MAPPINGS.items():
        monkeypatch.setitem(nodes.NODE_CLASS_MAPPINGS, name, node_class)
    monkeypatch.setattr(nodes_loop, "PromptServer", MagicMock())
    got = []
    register("Switch", lambda self: (accumulate,), returns=("BOOLEAN",))
    register("Out", lambda self, v: got.append(v) or (), ["v"], output=True)
    prompt = {
        "start": node("StartLoop", mode="simple", **{"mode.num_iterations": 4}, cache_iterations=False),
        "switch": node("Switch"),
        "end": node("EndLoop", output_value=["start", 0], accumulate=["switch", 0] if linked else accumulate),
        "out": node("Out", v=["end", 0]),
    }
    assert asyncio.run(execution.validate_prompt("a", prompt, None))[0]
    assert run_worker({"a": (prompt, ["out"])})["a"]["status"]["completed"]
    assert got == expected


@pytest.mark.parametrize("transform", [
    *[lambda latent, r=rotation: nodes.LatentRotate().rotate(latent, r)[0] for rotation in ("none", "90 degrees", "180 degrees", "270 degrees")],
    *[lambda latent, f=flip: nodes.LatentFlip().flip(latent, f)[0] for flip in ("x-axis: vertically", "y-axis: horizontally")],
], ids=["rotate 0", "rotate 90", "rotate 180", "rotate 270", "flip x", "flip y"])
@pytest.mark.parametrize("scale, batch", [(1, ()), (8, (1,)), (8, (2, 1))])
def test_noise_mask_turns_with_the_latent(transform, scale, batch):
    def as_mask(area):
        return area.repeat_interleave(scale, 0).repeat_interleave(scale, 1).expand(*batch, -1, -1)

    area = torch.zeros(16, 24)
    area[2:5, 3:12] = 1
    latent = {"samples": area.expand(2, 4, 16, 24), "noise_mask": as_mask(area), "batch_index": [0, 1]}
    out = transform(latent)
    assert torch.equal(out["noise_mask"], as_mask(out["samples"][0, 0]))
    assert out["batch_index"] == [0, 1]
    assert "noise_mask" not in transform({"samples": latent["samples"]})


def test_16_bit_grayscale_is_not_shown_or_saved_white(input_dir):
    ramp = np.arange(0, 65536, 257, dtype=np.uint16)[None].repeat(16, 0)
    Image.fromarray(ramp).save(input_dir / "depth.png")
    mask = io.BytesIO()
    Image.new("RGBA", (256, 16), (0, 0, 0, 128)).save(mask, "PNG")

    async def use(client, prompt_server):
        images = []
        for query in ({"channel": "rgb"}, {"preview": "jpeg;95"}, {"preview": "webp;95"}):
            response = await client.get("/view", params={"filename": "depth.png", "type": "input", **query})
            images.append(Image.open(io.BytesIO(await response.read())))
        form = FormData()
        form.add_field("image", mask.getvalue(), filename="masked.png")
        form.add_field("original_ref", json.dumps({"filename": "depth.png", "type": "input"}))
        assert (await client.post("/upload/mask", data=form)).status == 200
        return images

    rgb, jpeg, webp = with_server(use)
    masked = Image.open(input_dir / "masked.png")
    for image, tolerance in ((rgb, 0), (masked, 0), (jpeg, 6), (webp, 6)):
        assert np.abs(np.asarray(image.convert("L"))[8].astype(int) - np.arange(256)).max() <= tolerance
    assert masked.getchannel("A").getextrema() == (128, 128)


@pytest.mark.parametrize("step", [1, 257], ids=["8-bit values", "16-bit values"])
def test_32_bit_grayscale_is_scaled_only_when_it_exceeds_8_bits(input_dir, step):
    Image.fromarray(np.arange(256, dtype=np.int32)[None].repeat(16, 0) * step).save(input_dir / "depth.tiff")

    async def use(client, prompt_server):
        response = await client.get("/view", params={"filename": "depth.tiff", "type": "input", "channel": "rgb"})
        return Image.open(io.BytesIO(await response.read()))

    assert np.array_equal(np.asarray(with_server(use).convert("L"))[8], np.arange(256))


@pytest.mark.parametrize("value", [np.float32(0.5), {1, 2}, float("inf"), float("nan")], ids=["numpy", "set", "inf", "nan"])
def test_node_with_a_value_json_cannot_hold_does_not_hide_the_others(register, value):
    register("Good", lambda self: ())
    register("Bad", lambda self: (), INPUT_TYPES=classmethod(lambda cls: {"required": {"v": ("FLOAT", {"default": value})}}))

    async def use(client, prompt_server):
        response = await client.get("/object_info")
        return response.status, await response.text()

    status, text = with_server(use)
    assert status == 200
    infos = json.loads(text, parse_constant=pytest.fail)
    assert "Good" in infos and "EmptyImage" in infos
    assert "Bad" not in infos
