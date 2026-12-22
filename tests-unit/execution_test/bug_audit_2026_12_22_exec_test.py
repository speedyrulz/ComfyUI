import asyncio
import io
import json
import os
from unittest.mock import MagicMock

import pytest
import torch
from aiohttp import FormData
from aiohttp.test_utils import TestClient, TestServer
from PIL import Image

from comfy.cli_args import args

if not torch.cuda.is_available():
    args.cpu = True

import comfy_extras.nodes_loop as nodes_loop  # noqa: E402
import execution  # noqa: E402
import folder_paths  # noqa: E402
import nodes  # noqa: E402
import server  # noqa: E402
from comfy_api.latest import io as v3  # noqa: E402
from comfy_execution.caching import CacheKeySetInputSignature  # noqa: E402
from comfy_execution.graph import DynamicPrompt  # noqa: E402
from comfy_execution.graph_utils import ExecutionBlocker, GraphBuilder  # noqa: E402


class FakeServer:
    client_id = None
    last_node_id = None
    last_prompt_id = None
    sockets_metadata = {}

    def __init__(self):
        self.sent = []

    def send_sync(self, event, data, sid=None):
        self.sent.append((event, data))


@pytest.fixture
def register(monkeypatch):
    """Register a V1 node class built from its run function."""
    def add(name, run, inputs=(), returns=(), output=False):
        monkeypatch.setitem(nodes.NODE_CLASS_MAPPINGS, name, type(name, (), {
            "INPUT_TYPES": classmethod(lambda cls: {"required": {x: ("INT",) for x in inputs}}),
            "RETURN_TYPES": returns, "FUNCTION": "run", "OUTPUT_NODE": output, "CATEGORY": "test", "run": run,
        }))
    return add


def make_executor():
    return execution.PromptExecutor(FakeServer(), cache_type=False, cache_args={"ram": 0, "ram_inactive": 0})


def run_prompt(prompt, outputs, executor=None):
    async def run():
        return await asyncio.wait_for((executor or make_executor()).execute_async(prompt, "prompt", {}, outputs), 20)
    return asyncio.run(run())


def errors(run):
    return [data["exception_message"] for event, data in run.status_messages if event == "execution_error"]


@pytest.mark.parametrize("prefix, name", [("foo/", "foo"), ("sub/bar/", "bar"), ("", "."), ("ok", "ok")])
def test_exec_1_save_counter_with_trailing_slash(tmp_path, prefix, name):
    for expected in (1, 2, 3):
        folder, filename, counter, _, _ = folder_paths.get_save_image_path(prefix, str(tmp_path))
        assert (filename, counter) == (name, expected)
        with open(os.path.join(folder, f"{filename}_{counter:05}_.png"), "w"):
            pass


def test_exec_2_batch_num_does_not_overwrite_the_previous_run(tmp_path):
    save = nodes.SaveImage()
    save.output_dir = str(tmp_path)
    names = [image["filename"] for _ in range(2) for image in save.save_images(torch.zeros(2, 4, 4, 3), "img_%batch_num%")["ui"]["images"]]
    assert names == ["img_0_00001_.png", "img_1_00002_.png", "img_0_00003_.png", "img_1_00004_.png"]
    assert sorted(os.listdir(tmp_path)) == sorted(names)


def test_exec_2_literal_batch_num_and_other_prefixes_still_count(tmp_path):
    # The video, latent and model savers leave the token in the file name.
    for name in ("vid_%batch_num%_00004_.mp4", "vid_00009_.mp4", "vid_x_00008_.mp4", "vid_7_other_00006_.mp4"):
        (tmp_path / name).touch()
    assert folder_paths.get_save_image_path("vid_%batch_num%", str(tmp_path))[2] == 5
    assert folder_paths.get_save_image_path("vid", str(tmp_path))[2] == 10


def test_exec_3_unconnected_node_without_inputs(register):
    ran = []
    register("Out", lambda self: ran.append(1) or (), output=True)
    register("Dangling", lambda self: (1,), returns=("INT",))
    prompt = {"1": {"class_type": "Out", "inputs": {}}, "2": {"class_type": "Dangling"}}
    valid, _, outputs, _ = asyncio.run(execution.validate_prompt("prompt", prompt, None))
    assert valid and outputs == ["1"]
    assert run_prompt(prompt, outputs).success
    assert ran == [1]


@pytest.mark.parametrize("message", [None, "stopped"])
@pytest.mark.parametrize("accumulate, expected", [(True, [0, 2, 3]), (False, [3])])
def test_exec_4_blocked_loop_iteration_does_not_hang(register, monkeypatch, message, accumulate, expected):
    for name, node in nodes_loop.NODE_CLASS_MAPPINGS.items():
        monkeypatch.setitem(nodes.NODE_CLASS_MAPPINGS, name, node)
    monkeypatch.setattr(nodes_loop, "PromptServer", MagicMock())
    got = []
    register("Gate", lambda self, v: (ExecutionBlocker(message) if v == 1 else v,), ["v"], ("INT",))
    register("Capture", lambda self, v: got.append(v) or (), ["v"], output=True)
    prompt = {
        "start": {"class_type": "StartLoop", "inputs": {"mode": "simple", "mode.num_iterations": 4, "cache_iterations": False}},
        "gate": {"class_type": "Gate", "inputs": {"v": ["start", 0]}},
        "end": {"class_type": "EndLoop", "inputs": {"output_value": ["gate", 0], "accumulate": accumulate}},
        "out": {"class_type": "Capture", "inputs": {"v": ["end", 0]}},
    }
    assert asyncio.run(execution.validate_prompt("prompt", prompt, None))[0]
    executor = make_executor()
    assert run_prompt(prompt, ["out"], executor).success
    assert got == expected
    reported = {data["exception_message"] for event, data in executor.server.sent if event == "execution_error"}
    assert reported == ({f"Execution Blocked: {message}"} if message else set())


@pytest.mark.parametrize("is_async", [False, True])
@pytest.mark.parametrize("make_result, reported", [
    (lambda: ExecutionBlocker(None), []),
    (lambda: ExecutionBlocker("stop"), ["Execution Blocked: stop"]),
    (lambda: v3.NodeOutput(block_execution="stop"), ["Execution Blocked: stop"]),
])
def test_exec_5_v3_node_blocks_downstream_nodes(register, monkeypatch, is_async, make_result, reported):
    class Blocking(v3.ComfyNode):
        @classmethod
        def define_schema(cls):
            return v3.Schema(node_id="Blocking", category="test", inputs=[], outputs=[v3.Int.Output(), v3.Int.Output()])

        if is_async:
            @classmethod
            async def execute(cls):
                return make_result()
        else:
            @classmethod
            def execute(cls):
                return make_result()

    ran = []
    monkeypatch.setitem(nodes.NODE_CLASS_MAPPINGS, "Blocking", Blocking)
    register("Sink", lambda self, v: ran.append(v) or (), ["v"], output=True)
    register("Free", lambda self: ran.append("free") or (), output=True)
    executor = make_executor()
    run = run_prompt({
        "1": {"class_type": "Blocking", "inputs": {}},
        "2": {"class_type": "Sink", "inputs": {"v": ["1", 1]}},
        "3": {"class_type": "Free", "inputs": {}},
    }, ["2", "3"], executor)
    assert run.success, errors(run)
    assert ran == ["free"]
    assert [data["exception_message"] for event, data in executor.server.sent if event == "execution_error"] == reported


def test_exec_6_failed_prompt_cancels_its_async_nodes(register):
    log = []

    async def slow(self):
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            log.append("cancelled")
            raise

    async def bad(self):
        await asyncio.sleep(0.01)
        raise RuntimeError("boom")

    register("Slow", slow, output=True)
    register("Bad", bad, output=True)

    async def run():
        result = await make_executor().execute_async(
            {"1": {"class_type": "Slow", "inputs": {}}, "2": {"class_type": "Bad", "inputs": {}}}, "prompt", {}, ["1", "2"])
        return result, list(log)  # before asyncio.run cancels what is left

    result, log_at_end = asyncio.run(run())
    assert [error.strip() for error in errors(result)] == ["boom"]
    assert log_at_end == ["cancelled"]


def test_exec_7_model_list_survives_a_removed_folder(tmp_path, monkeypatch):
    kept, drive = tmp_path / "kept", tmp_path / "drive"
    for folder in (kept, drive):
        folder.mkdir()
        (folder / f"{folder.name}.safetensors").touch()
    monkeypatch.setitem(folder_paths.folder_names_and_paths, "exec7", ([str(kept), str(drive)], {".safetensors"}))
    monkeypatch.setattr(folder_paths, "filename_list_cache", {})
    assert folder_paths.get_filename_list("exec7") == ["drive.safetensors", "kept.safetensors"]
    drive.rename(tmp_path / "unplugged")
    assert folder_paths.get_filename_list("exec7") == ["kept.safetensors"]
    (tmp_path / "unplugged").rename(drive)
    assert folder_paths.get_filename_list("exec7") == ["drive.safetensors", "kept.safetensors"]


def ordered_ancestry(links, node_id):
    prompt = {name: {"class_type": "X", "inputs": {"value": 1, **{key: [source, 0] for key, source in inputs.items()}}} for name, inputs in links.items()}
    dynprompt = DynamicPrompt(prompt)
    return CacheKeySetInputSignature(dynprompt, [], None).get_ordered_ancestry(dynprompt, node_id)


def test_exec_8_ancestry_of_a_long_chain():
    count = 5000
    ancestors, order = ordered_ancestry({"0": {}, **{str(i): {"x": str(i - 1)} for i in range(1, count)}}, str(count - 1))
    assert ancestors == [str(i) for i in range(count - 2, -1, -1)]
    assert order == {node_id: i for i, node_id in enumerate(ancestors)}


def test_exec_8_ancestry_order_is_depth_first_by_input_name():
    # "d" is reached through "b" before the direct link of "root" to it, "gone" is not in the prompt.
    ancestors, order = ordered_ancestry({"root": {"z": "d", "a": "b", "m": "c"}, "b": {"y": "e", "x": "d"}, "c": {"x": "e", "y": "gone"}, "d": {"x": "f"}, "e": {}, "f": {}}, "root")
    assert ancestors == ["b", "d", "f", "e", "c", "gone"]
    assert order == {node_id: i for i, node_id in enumerate(ancestors)}


@pytest.fixture
def input_dir(tmp_path):
    previous = folder_paths.get_input_directory()
    folder_paths.set_input_directory(str(tmp_path))
    yield tmp_path
    folder_paths.set_input_directory(previous)


def request_image(method, path, **kwargs):
    async def request():
        assets = MagicMock()
        assets.register_upload.return_value = None
        prompt_server = server.PromptServer(None, assets)
        prompt_server.app.add_routes(prompt_server.routes)
        async with TestClient(TestServer(prompt_server.app)) as client:
            response = await client.request(method, path, **kwargs)
            assert response.status == 200
            return await response.read()
    return asyncio.run(request())


def save_phone_photo(path):
    # Stored 32x16 with red left and blue right, shown upright as 16x32 with red on top.
    photo = Image.new("RGB", (32, 16), (255, 0, 0))
    photo.paste((0, 0, 255), (16, 0, 32, 16))
    exif = Image.Exif()
    exif[0x0112] = 6
    photo.save(path, exif=exif, quality=95)


def assert_upright(image):
    assert image.size == (16, 32)
    assert image.getexif().get(0x0112, 1) == 1
    top, bottom = (image.convert("RGB").getpixel((8, y)) for y in (4, 28))
    assert top[0] > 200 and top[2] < 60
    assert bottom[2] > 200 and bottom[0] < 60


@pytest.mark.parametrize("query", [{"channel": "rgb"}, {"preview": "webp;90"}, {"preview": "jpeg;90"}, {"preview": "webp;90", "channel": "rgb"}])
def test_exec_9_view_applies_exif_orientation(input_dir, query):
    save_phone_photo(input_dir / "phone.jpg")
    data = request_image("GET", "/view", params={"filename": "phone.jpg", "type": "input", **query})
    assert_upright(Image.open(io.BytesIO(data)))


def test_exec_9_view_alpha_has_the_upright_size(input_dir):
    save_phone_photo(input_dir / "phone.jpg")
    alpha = Image.open(io.BytesIO(request_image("GET", "/view", params={"filename": "phone.jpg", "type": "input", "channel": "a"})))
    assert alpha.size == (16, 32)
    assert alpha.getchannel("A").getextrema() == (255, 255)


def test_exec_9_upload_mask_applies_exif_orientation(input_dir):
    save_phone_photo(input_dir / "phone.jpg")
    mask = io.BytesIO()
    Image.new("RGBA", (16, 32), (0, 0, 0, 128)).save(mask, "PNG")
    form = FormData()
    form.add_field("image", mask.getvalue(), filename="masked.png")
    form.add_field("type", "input")
    form.add_field("original_ref", json.dumps({"filename": "phone.jpg", "type": "input"}))
    request_image("POST", "/upload/mask", data=form)
    with Image.open(input_dir / "masked.png") as masked:
        assert_upright(masked)
        assert masked.getchannel("A").getextrema() == (128, 128)


def test_exec_11_resumed_prompt_keeps_its_preview_method(register, monkeypatch):
    monkeypatch.setattr(args, "preview_method", args.preview_method)
    seen = []

    async def run():
        started, release = asyncio.Event(), asyncio.Event()

        async def wait(self):
            started.set()
            await release.wait()
            return (1,)

        register("Wait", wait, returns=("INT",))
        register("Sample", lambda self, v: seen.append(("A", args.preview_method.value)) or (), ["v"], output=True)
        register("Quick", lambda self: seen.append(("B", args.preview_method.value)) or (), output=True)
        executor = make_executor()
        first = asyncio.create_task(executor.execute_async(
            {"1": {"class_type": "Wait", "inputs": {}}, "2": {"class_type": "Sample", "inputs": {"v": ["1", 0]}}}, "A", {"preview_method": "taesd"}, ["2"]))
        await started.wait()
        await executor.wait_for_start()
        await executor.execute_async({"1": {"class_type": "Quick", "inputs": {}}}, "B", {"preview_method": "none"}, ["1"])
        release.set()
        assert (await first).success

    asyncio.run(run())
    assert seen == [("B", "none"), ("A", "taesd")]


def test_exec_12_expansion_without_a_result_runs_the_subgraph(register, monkeypatch):
    def leaf_graph():
        graph = GraphBuilder()
        graph.node("Leaf")
        return graph.finalize()

    class ExpandV3(v3.ComfyNode):
        @classmethod
        def define_schema(cls):
            return v3.Schema(node_id="ExpandV3", category="test", inputs=[], outputs=[], is_output_node=True, enable_expand=True)

        @classmethod
        def execute(cls):
            return v3.NodeOutput(expand=leaf_graph())

    ran = []
    monkeypatch.setitem(nodes.NODE_CLASS_MAPPINGS, "ExpandV3", ExpandV3)
    register("ExpandV1", lambda self: {"expand": leaf_graph()}, output=True)
    register("Leaf", lambda self: ran.append(1) or (), output=True)
    for class_type in ("ExpandV3", "ExpandV1"):
        run = run_prompt({"1": {"class_type": class_type, "inputs": {}}}, ["1"])
        assert run.success, errors(run)
    assert ran == [1, 1]


@pytest.mark.parametrize("name", ["la", "palette", "rgba", "opaque"])
def test_exec_13_view_alpha_matches_load_image(input_dir, name):
    if name == "palette":
        image, options = Image.new("P", (64, 64), 0), {"transparency": 0}
        image.putpalette([10, 20, 30, 40, 50, 60])
        image.paste(1, (0, 0, 32, 64))
    else:
        mode, color = {"la": ("LA", (200, 0)), "rgba": ("RGBA", (1, 2, 3, 0)), "opaque": ("RGB", (1, 2, 3))}[name]
        image, options = Image.new(mode, (64, 64), color), {}
        if name != "opaque":
            image.paste(color[:-1] + (255,), (0, 0, 32, 64))
    image.save(input_dir / "image.png", **options)
    data = request_image("GET", "/view", params={"filename": "image.png", "type": "input", "channel": "a"})
    alpha = Image.open(io.BytesIO(data)).getchannel("A")
    right = 255 if name == "opaque" else 0
    assert (alpha.getpixel((8, 8)), alpha.getpixel((56, 8))) == (255, right)
    if name != "opaque":
        mask = nodes.LoadImage().load_image("image.png")[1]
        assert (mask[0, 8, 8].item(), mask[0, 8, 56].item()) == pytest.approx((0, 1), abs=0.01)
