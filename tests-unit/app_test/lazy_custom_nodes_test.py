"""--lazy-custom-nodes: record a pack at its first import, defer it on later starts and import it when first used."""
import asyncio
import json
import logging
import os
import sys
import textwrap
import threading
from unittest.mock import MagicMock

import pytest
import pytest_asyncio
import torch
from aiohttp.test_utils import TestClient, TestServer

from comfy.cli_args import args

if not torch.cuda.is_available():
    args.cpu = True

import comfy.model_patcher
import comfy.samplers
import execution
import folder_paths
import nodes
import server
from app import governance, lazy_custom_nodes

PACK = """
import os
with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "{up}imports.log"), "a") as f:
    f.write("{name}\\n")
"""

NODE = """
class {node}:
    @classmethod
    def INPUT_TYPES(s):
        return {{"required": {{"value": ("INT", {{"default": 1}})}}}}
    RETURN_TYPES = ("INT",)
    FUNCTION = "run"
    CATEGORY = "test"
    OUTPUT_NODE = True

    def run(self, value):
        return (value,)

NODE_CLASS_MAPPINGS = {{"{node}": {node}}}
"""

V3_NODE = """
import asyncio
from typing_extensions import override
from comfy_api.latest import ComfyExtension, io

class Node(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(node_id="{node}", display_name="Third", category="test", is_output_node=True,
                         inputs=[io.Int.Input("value")], outputs=[io.Int.Output()])

    @classmethod
    def execute(cls, value):
        return io.NodeOutput(value)

class Extension(ComfyExtension):
    @override
    async def on_load(self):
        await asyncio.sleep(0.05)

    @override
    async def get_node_list(self):
        return [Node]

async def comfy_entrypoint():
    return Extension()
"""

# Things packs commonly do at import that are not patches
ORDINARY_IMPORT = """
import comfy.model_management
import comfy_extras.nodes_mask
import folder_paths
import nodes
from comfy_api.latest import ComfyAPI, ComfyAPISync

ComfyAPI(), ComfyAPISync()
folder_paths.add_model_folder_path("lazy_test_models", os.path.join(os.path.dirname(__file__), "models"))
folder_paths.get_filename_list("checkpoints")
comfy.model_management.get_torch_device()
comfy.model_management.lora_compute_dtype(comfy.model_management.get_torch_device())
nodes.NODE_CLASS_MAPPINGS["KSampler"].INPUT_TYPES()
"""


class ComfyUI:
    """A custom_nodes folder that can be started like ComfyUI starts it, any number of times."""
    def __init__(self, root):
        self.root = root
        self.custom_nodes = root / "custom_nodes"
        self.custom_nodes.mkdir()
        self.cache = root / "user" / "__lazy_custom_nodes" / "cache.json"
        self.registries = (nodes.NODE_CLASS_MAPPINGS, nodes.NODE_DISPLAY_NAME_MAPPINGS, nodes.EXTENSION_WEB_DIRS,
                           nodes.LOADED_MODULE_DIRS, folder_paths.folder_names_and_paths)
        self.baseline = [dict(registry) for registry in self.registries]
        self.server = None
        self.client = None

    def add(self, name, code="", node=None, **files):
        pack = self.custom_nodes / name
        pack.mkdir(exist_ok=True)
        node_code = NODE.format(node=node) if node else ""
        (pack / "__init__.py").write_text(PACK.format(up="../../", name=name) + textwrap.dedent(code) + node_code)
        for filename, content in files.items():
            (pack / filename.replace("__", ".")).write_text(content)
        return pack

    def imports(self):
        log = self.root / "imports.log"
        imported = log.read_text().split() if log.exists() else []
        log.write_text("")
        return sorted(imported)

    def reset(self):
        nodes.NODE_CLASS_MAPPINGS = self.registries[0]
        for registry, baseline in zip(self.registries, self.baseline):
            registry.clear()
            registry.update(baseline)
        for name, module in list(sys.modules.items()):
            file = getattr(module, "__file__", None)
            if isinstance(file, str) and file.startswith(str(self.custom_nodes)):
                del sys.modules[name]
        lazy_custom_nodes._lazy = None

    async def start(self, lazy=True):
        await self.stop()
        self.reset()
        self.server = server.PromptServer(asyncio.get_running_loop(), MagicMock(enabled=False))
        if lazy:
            lazy_custom_nodes.enable(self.server)
        await nodes.init_external_custom_nodes()
        self.server.add_routes()
        self.client = TestClient(TestServer(self.server.app))
        await self.client.start_server()

    async def stop(self):
        if self.client is not None:
            await self.client.close()
            self.client = None

    async def object_info(self):
        response = await self.client.get("/api/object_info")
        assert response.status == 200
        return await response.json()

    async def deferred(self):
        response = await self.client.get("/api/lazy_custom_nodes")
        assert response.status == 200
        return await response.json()

    async def load(self, *node_types):
        response = await self.client.post("/api/lazy_custom_nodes/load", json={"node_types": list(node_types)})
        assert response.status == 200
        return await response.json()

    async def record_and_restart(self):
        await self.start()
        await self.object_info()
        self.imports()
        await self.start()

    def record(self, name):
        return json.loads(self.cache.read_text())["packs"].get(str(self.custom_nodes / name))


@pytest_asyncio.fixture
async def comfy_ui(tmp_path, monkeypatch):
    comfy_ui = ComfyUI(tmp_path)
    monkeypatch.setitem(folder_paths.folder_names_and_paths, "custom_nodes", ([str(comfy_ui.custom_nodes)], set()))
    comfy_ui.baseline[-1] = dict(folder_paths.folder_names_and_paths)
    monkeypatch.setattr(folder_paths, "user_directory", str(tmp_path / "user"))
    monkeypatch.setattr(lazy_custom_nodes, "SLOW_SECONDS", 0)
    monkeypatch.setattr(lazy_custom_nodes, "_lazy", None)
    monkeypatch.setattr(args, "always_load_custom_nodes", [])
    monkeypatch.setattr(sys, "path", list(sys.path))
    monkeypatch.setattr(server.PromptServer, "instance", getattr(server.PromptServer, "instance", None), raising=False)
    monkeypatch.setattr(nodes, "load_custom_node", nodes.load_custom_node)
    monkeypatch.setattr(governance, "_disabled_nodes", frozenset())
    monkeypatch.setattr(governance, "_original_load_custom_node", None)
    yield comfy_ui
    await comfy_ui.stop()
    registries = [dict(registry) for registry in comfy_ui.baseline]
    comfy_ui.reset()
    assert [dict(registry) for registry in comfy_ui.registries] == registries


@pytest.mark.asyncio
async def test_flag_off_imports_every_start_and_writes_nothing(comfy_ui):
    comfy_ui.add("first", node="FirstNode")
    for _ in range(2):
        await comfy_ui.start(lazy=False)
        info = await comfy_ui.object_info()
        assert comfy_ui.imports() == ["first"] and "FirstNode" in info
    assert not comfy_ui.cache.exists()
    assert (await comfy_ui.client.get("/api/lazy_custom_nodes")).status == 404
    assert "lazy_custom_nodes" not in nodes.EXTENSION_WEB_DIRS
    await lazy_custom_nodes.ensure_loaded(["FirstNode"])
    assert comfy_ui.imports() == []


@pytest.mark.asyncio
async def test_record_then_defer_then_load_on_demand(comfy_ui, caplog):
    comfy_ui.add("first", ORDINARY_IMPORT + 'WEB_DIRECTORY = "web"\n', node="FirstNode")
    (comfy_ui.custom_nodes / "first" / "web").mkdir()
    comfy_ui.add("third", V3_NODE.format(node="ThirdNode"))

    await comfy_ui.start()
    assert comfy_ui.imports() == ["first", "third"]
    assert comfy_ui.record("first")["startup_reason"] is None
    assert comfy_ui.record("third")["startup_reason"] is None
    assert await comfy_ui.deferred() == {}

    # no infos yet, so nothing can be shown for a deferred pack
    await comfy_ui.start()
    assert comfy_ui.imports() == ["first", "third"]
    recorded = await comfy_ui.object_info()

    caplog.set_level(logging.INFO)
    await comfy_ui.start()
    assert comfy_ui.imports() == []
    assert "Custom node packs that load when first used" in caplog.text
    assert not {"FirstNode", "ThirdNode"} & set(nodes.NODE_CLASS_MAPPINGS.keys())
    assert await comfy_ui.deferred() == {"FirstNode": "first", "ThirdNode": "third"}
    assert "first" in nodes.EXTENSION_WEB_DIRS and "third" in nodes.LOADED_MODULE_DIRS
    assert "lazy_test_models" in folder_paths.folder_names_and_paths
    info = await comfy_ui.object_info()
    assert info["FirstNode"] == recorded["FirstNode"] and info["ThirdNode"] == recorded["ThirdNode"]

    assert await comfy_ui.load("FirstNode", "KSampler", "NoSuchNode") == {"loaded": ["first"], "failed": []}
    assert comfy_ui.imports() == ["first"]
    assert "FirstNode" in nodes.NODE_CLASS_MAPPINGS
    assert await comfy_ui.deferred() == {"ThirdNode": "third"}

    response = await comfy_ui.client.get("/api/object_info/ThirdNode")
    assert (await response.json())["ThirdNode"] == recorded["ThirdNode"]
    assert comfy_ui.imports() == ["third"]
    assert await comfy_ui.load("FirstNode", "ThirdNode") == {"loaded": ["first", "third"], "failed": []}
    assert comfy_ui.imports() == []
    assert await comfy_ui.object_info() == info


@pytest.mark.asyncio
async def test_changed_pack_is_imported_and_recorded_again(comfy_ui):
    pack = comfy_ui.add("first", node="FirstNode")
    gone = comfy_ui.add("gone", node="GoneNode")
    await comfy_ui.record_and_restart()
    assert comfy_ui.imports() == []

    # a virtualenv and files that are not code don't count
    (pack / "env").mkdir()
    (pack / "env" / "pyvenv.cfg").write_text("")
    (pack / "env" / "lib.py").write_text("")
    (pack / "readme.md").write_text("")
    for file in gone.iterdir():
        file.rename(comfy_ui.root / file.name)
    gone.rmdir()
    await comfy_ui.start()
    assert comfy_ui.imports() == []
    assert comfy_ui.record("gone") is None

    (pack / "helper.py").write_text("x = 1")
    await comfy_ui.start()
    assert comfy_ui.imports() == ["first"]
    assert "infos" not in comfy_ui.record("first")


@pytest.mark.asyncio
@pytest.mark.parametrize("code, reason", [
    ("import comfy.samplers\ncomfy.samplers.SAMPLER_NAMES.append('lazy_test')", "patches comfy.samplers."),
    ("import comfy.model_patcher\noriginal = comfy.model_patcher.ModelPatcher.patch_model\n"
     "comfy.model_patcher.ModelPatcher.patch_model = lambda *a, **k: original(*a, **k)", "patches comfy.model_patcher.ModelPatcher.patch_model"),
    ("import comfy.model_patcher\ncomfy.model_patcher.ModelPatcher.lazy_test = lambda self: 1", "patches comfy.model_patcher.ModelPatcher.lazy_test"),
    ("import torch.nn.functional\nsilu = torch.nn.functional.silu\ntorch.nn.functional.silu = lambda x: silu(x)", "patches torch.nn.functional.silu"),
    ("import folder_paths\nfolder_paths.add_model_folder_path('checkpoints', '/lazy_test')", "changes the model folder checkpoints"),
    ("from server import PromptServer\nPromptServer.instance.add_on_prompt_handler(lambda data: data)", "adds prompt handlers"),
    ("from server import PromptServer\nfrom comfy_api.latest import io\n"
     "PromptServer.instance.node_replace_manager.register(io.NodeReplace(new_node_id='KSampler', old_node_id='Old'))", "registers node replacements"),
    ("from server import PromptServer\nasync def startup(app): pass\nPromptServer.instance.app.on_startup.append(startup)", "adds app middlewares or signals"),
    ("from server import PromptServer\nasync def get(request): pass\nPromptServer.instance.app.router.add_get('/lazy_test', get)", "adds routes to app.router"),
    ("from server import PromptServer\nPromptServer.instance.routes.static('/lazy_test', os.path.dirname(__file__))", "adds static or custom routes"),
    ("from server import PromptServer\nsend = PromptServer.instance.send_sync\n"
     "PromptServer.instance.send_sync = lambda *a: send(*a)", "rebinds PromptServer.send_sync"),
    ("import nodes\nnodes.NODE_CLASS_MAPPINGS['VAEDecode'] = object", "replaces the node VAEDecode"),
    ("", "has prestartup_script.py"),
])
async def test_pack_that_has_to_run_at_startup_is_never_deferred(comfy_ui, monkeypatch, code, reason):
    monkeypatch.setattr(comfy.model_patcher.ModelPatcher, "patch_model", comfy.model_patcher.ModelPatcher.patch_model)
    monkeypatch.setattr(torch.nn.functional, "silu", torch.nn.functional.silu)
    checkpoints, extensions = folder_paths.folder_names_and_paths["checkpoints"]
    comfy_ui.baseline[-1]["checkpoints"] = (list(checkpoints), extensions)
    monkeypatch.setitem(folder_paths.folder_names_and_paths, "checkpoints", comfy_ui.baseline[-1]["checkpoints"])
    samplers = list(comfy.samplers.SAMPLER_NAMES)

    files = {"prestartup_script__py": ""} if "prestartup" in reason else {}
    comfy_ui.add("patcher", code + "\n", node="PatcherNode", **files)
    try:
        await comfy_ui.record_and_restart()
        assert comfy_ui.record("patcher")["startup_reason"].startswith(reason)
        assert comfy_ui.imports() == ["patcher"]
        assert await comfy_ui.deferred() == {}
    finally:
        comfy.samplers.SAMPLER_NAMES[:] = samplers
        if "lazy_test" in vars(comfy.model_patcher.ModelPatcher):
            del comfy.model_patcher.ModelPatcher.lazy_test


ROUTES = """
import os
from aiohttp import web
from server import PromptServer

routes = PromptServer.instance.routes
flag = lambda name: os.path.exists(os.path.join(os.path.dirname(__file__), name))

async def item(request):
    return web.json_response({"item": request.match_info["item"]})

if not flag("no_item"):
    routes.get("/lazy_test/{item}")(item)

@routes.view("/lazy_test_view")
class View(web.View):
    async def post(self):
        return web.json_response(await self.request.json())

if flag("extra"):
    routes.get("/lazy_test_extra")(item)
"""


@pytest.mark.asyncio
async def test_routes_load_the_pack_and_forward_to_it(comfy_ui):
    comfy_ui.add("routed", ROUTES, node="RoutedNode")
    await comfy_ui.record_and_restart()
    assert comfy_ui.imports() == []

    response = await comfy_ui.client.get("/api/lazy_test/abc")
    assert await response.json() == {"item": "abc"}
    assert comfy_ui.imports() == ["routed"]
    response = await comfy_ui.client.get("/lazy_test/def")
    assert await response.json() == {"item": "def"}

    await comfy_ui.start()
    response = await comfy_ui.client.post("/api/lazy_test_view", json={"a": 1})
    assert await response.json() == {"a": 1}
    assert comfy_ui.imports() == ["routed"]


@pytest.mark.asyncio
async def test_routes_that_differ_from_the_record(comfy_ui, caplog):
    pack = comfy_ui.add("routed", ROUTES, node="RoutedNode")
    await comfy_ui.record_and_restart()
    (pack / "no_item").write_text("")
    assert (await comfy_ui.client.get("/api/lazy_test/abc")).status == 404
    assert "Restart ComfyUI to use all the routes of the custom node pack routed" in caplog.text
    assert comfy_ui.record("routed")["startup_reason"] == "registers different routes after startup"

    (pack / "helper.py").write_text("")
    await comfy_ui.record_and_restart()
    caplog.clear()
    (pack / "extra").write_text("")
    await comfy_ui.load("RoutedNode")
    assert "Restart ComfyUI to use all the routes of the custom node pack routed" in caplog.text


@pytest.mark.asyncio
async def test_concurrent_requests_load_a_pack_once(comfy_ui):
    comfy_ui.add("third", V3_NODE.format(node="ThirdNode"))
    await comfy_ui.record_and_restart()

    results = await asyncio.gather(comfy_ui.load("ThirdNode"), comfy_ui.load("ThirdNode"))

    assert results == [{"loaded": ["third"], "failed": []}] * 2
    assert comfy_ui.imports() == ["third"]


@pytest.mark.asyncio
async def test_load_from_another_threads_loop_imports_on_the_server_loop(comfy_ui):
    comfy_ui.add("first", "import asyncio, threading\nimported_on = (threading.current_thread(), asyncio.get_running_loop())\n", node="FirstNode")
    await comfy_ui.record_and_restart()

    await asyncio.get_running_loop().run_in_executor(None, asyncio.run, lazy_custom_nodes.ensure_loaded(["FirstNode"]))

    module = sys.modules[nodes.NODE_CLASS_MAPPINGS["FirstNode"].__module__]
    assert module.imported_on == (threading.current_thread(), asyncio.get_running_loop())


@pytest.mark.asyncio
async def test_prompt_and_subgraph_expansion_load_deferred_packs(comfy_ui):
    comfy_ui.add("first", node="FirstNode")
    comfy_ui.add("third", V3_NODE.format(node="ThirdNode"))
    expander = """
from comfy_execution.graph_utils import GraphBuilder

class Expand:
    @classmethod
    def INPUT_TYPES(s):
        return {"required": {}}
    RETURN_TYPES = ("INT",)
    FUNCTION = "run"
    OUTPUT_NODE = True

    def run(self):
        graph = GraphBuilder()
        node = graph.node("ThirdNode", value=3)
        return {"result": (node.out(0),), "expand": graph.finalize()}

NODE_CLASS_MAPPINGS = {"Expand": Expand}
"""
    comfy_ui.add("expander", expander)
    args.always_load_custom_nodes = ["expander"]
    await comfy_ui.record_and_restart()
    assert comfy_ui.imports() == ["expander"]

    response = await comfy_ui.client.post("/api/prompt", json={"prompt": {"1": {"class_type": "FirstNode", "inputs": {"value": 2}}}})
    assert response.status == 200, await response.text()
    assert comfy_ui.imports() == ["first"]

    executor = execution.PromptExecutor(comfy_ui.server, cache_type=execution.CacheType.CLASSIC, cache_args={"ram": 0, "ram_inactive": 0})
    prompt = {"1": {"class_type": "Expand", "inputs": {}}}
    run = await asyncio.get_running_loop().run_in_executor(None, executor.execute, prompt, "lazy-test", {}, ["1"])

    assert run.success, run.status_messages
    assert comfy_ui.imports() == ["third"]


@pytest.mark.asyncio
async def test_prompt_loads_the_replacement_of_an_old_node(comfy_ui):
    comfy_ui.add("first", node="FirstNode")
    await comfy_ui.record_and_restart()
    comfy_ui.server.node_replace_manager._replacements["OldNode"] = [MagicMock(new_node_id="FirstNode")]

    # entries that are not nodes are left to validation
    await lazy_custom_nodes.ensure_prompt_loaded({"1": {"class_type": "OldNode"}, "2": {}, "3": 5, "4": {"class_type": []}},
                                                 comfy_ui.server.node_replace_manager)

    assert comfy_ui.imports() == ["first"]


@pytest.mark.asyncio
async def test_load_request_needs_a_list_of_node_types(comfy_ui):
    await comfy_ui.start()
    for body in ({"node_types": "FirstNode"}, {"node_types": [1]}, {}, []):
        assert (await comfy_ui.client.post("/api/lazy_custom_nodes/load", json=body)).status == 400


@pytest.mark.asyncio
async def test_pack_that_fails_to_load_late_loads_at_startup_from_then_on(comfy_ui):
    code = "if os.path.exists(os.path.join(os.path.dirname(__file__), 'broken')):\n    raise RuntimeError('broken')\n"
    pack = comfy_ui.add("first", code, node="FirstNode")
    await comfy_ui.record_and_restart()
    (pack / "broken").write_text("")

    assert await comfy_ui.load("FirstNode") == {"loaded": [], "failed": ["first"]}
    assert await comfy_ui.deferred() == {}
    assert "FirstNode" not in await comfy_ui.object_info()
    assert comfy_ui.record("first")["startup_reason"] == "failed to load after startup"
    comfy_ui.imports()

    (pack / "broken").unlink()
    for _ in range(2):
        await comfy_ui.start()
        await comfy_ui.object_info()
        assert comfy_ui.imports() == ["first"]
    assert "FirstNode" in nodes.NODE_CLASS_MAPPINGS


@pytest.mark.asyncio
async def test_disabled_nodes_are_removed_from_deferred_packs(comfy_ui, caplog):
    comfy_ui.add("first", node="FirstNode")
    await comfy_ui.record_and_restart()
    caplog.set_level(logging.INFO)

    governance.apply_disabled_nodes({"FirstNode"})

    assert "were not registered" not in caplog.text
    assert "Pruned 1 disabled node." in caplog.text
    assert await comfy_ui.deferred() == {}
    assert "FirstNode" not in await comfy_ui.object_info()
    assert await comfy_ui.load("FirstNode") == {"loaded": [], "failed": []}
    assert comfy_ui.imports() == []


@pytest.mark.asyncio
@pytest.mark.parametrize("order, imported", [
    (["first", "second"], ["second"]),
    # "Shared" of "second" is replaced before its info is recorded, so "second" is never deferred
    (["second", "first"], ["first", "second"]),
])
async def test_a_shared_node_name_stays_with_one_pack(comfy_ui, monkeypatch, order, imported):
    listdir = os.listdir
    monkeypatch.setattr(os, "listdir", lambda path=".": sorted(listdir(path), key=order.index) if path == os.path.realpath(comfy_ui.custom_nodes) else listdir(path))
    comfy_ui.add("first", NODE.format(node="Shared").replace("NODE_CLASS_MAPPINGS = ", "shared = "),
                 node="FirstNode")
    code = (comfy_ui.custom_nodes / "first" / "__init__.py")
    code.write_text(code.read_text() + 'NODE_CLASS_MAPPINGS["Shared"] = shared["Shared"]\n')
    await comfy_ui.record_and_restart()

    comfy_ui.add("second", NODE.format(node="Shared").replace("NODE_CLASS_MAPPINGS = ", "shared = "), node="SecondNode")
    code = (comfy_ui.custom_nodes / "second" / "__init__.py")
    code.write_text(code.read_text() + 'NODE_CLASS_MAPPINGS["Shared"] = shared["Shared"]\n')
    await comfy_ui.record_and_restart()

    # the pack that comes later provides the shared node and loads at startup
    assert comfy_ui.imports() == imported
    assert nodes.NODE_CLASS_MAPPINGS["Shared"].RELATIVE_PYTHON_MODULE == f"custom_nodes.{order[1]}"
    await comfy_ui.load("FirstNode", "SecondNode")
    assert {"FirstNode", "SecondNode"} <= set(nodes.NODE_CLASS_MAPPINGS.keys())
    assert nodes.NODE_CLASS_MAPPINGS["Shared"].RELATIVE_PYTHON_MODULE == f"custom_nodes.{order[1]}"


@pytest.mark.asyncio
@pytest.mark.parametrize("content", ["{not json", "[]", '{"format": 0, "packs": {}}'])
async def test_unusable_cache_is_ignored(comfy_ui, content):
    comfy_ui.add("first", node="FirstNode")
    await comfy_ui.record_and_restart()
    comfy_ui.cache.write_text(content)

    await comfy_ui.start()

    assert comfy_ui.imports() == ["first"]
    assert comfy_ui.record("first")["names"] == ["FirstNode"]


@pytest.mark.asyncio
async def test_fast_and_always_loaded_packs_are_not_deferred(comfy_ui, monkeypatch):
    comfy_ui.add("fast", node="FastNode")
    comfy_ui.add("slow", "import time\ntime.sleep(0.6)\n", node="SlowNode")
    comfy_ui.add("kept", "import time\ntime.sleep(0.6)\n", node="KeptNode")
    monkeypatch.setattr(lazy_custom_nodes, "SLOW_SECONDS", 0.5)
    args.always_load_custom_nodes = ["kept"]

    await comfy_ui.record_and_restart()

    assert comfy_ui.imports() == ["fast", "kept"]
    assert await comfy_ui.deferred() == {"SlowNode": "slow"}


@pytest.mark.asyncio
async def test_single_file_pack(comfy_ui):
    file = comfy_ui.custom_nodes / "single.py"
    file.write_text(PACK.format(up="../", name="single") + NODE.format(node="SingleNode"))

    await comfy_ui.record_and_restart()
    assert comfy_ui.imports() == []
    assert await comfy_ui.load("SingleNode") == {"loaded": ["single.py"], "failed": []}

    args.always_load_custom_nodes = ["single"]
    await comfy_ui.start()
    assert comfy_ui.imports() == ["single", "single"]


@pytest.mark.asyncio
@pytest.mark.parametrize("lookup", ["nodes.NODE_CLASS_MAPPINGS['BaseNode']", "nodes.NODE_CLASS_MAPPINGS.get('BaseNode')"])
async def test_a_pack_can_use_a_deferred_packs_nodes(comfy_ui, monkeypatch, lookup):
    listdir = lazy_custom_nodes.os.listdir
    monkeypatch.setattr(nodes.os, "listdir", lambda path: sorted(listdir(path)))
    comfy_ui.add("a_base", ROUTES, node="BaseNode")
    comfy_ui.add("b_user", f"import nodes\nassert 'BaseNode' in nodes.NODE_CLASS_MAPPINGS\nbase = {lookup}\nbase.FUNCTION\n", node="UserNode")
    args.always_load_custom_nodes = ["b_user"]

    await comfy_ui.record_and_restart()

    # looked up at startup, by an import, and the pack's routes still work
    assert comfy_ui.imports() == ["a_base", "b_user"]
    assert await (await comfy_ui.client.get("/api/lazy_test/abc")).json() == {"item": "abc"}
    assert comfy_ui.record("b_user")["names"] == ["UserNode"]

    # looked up while a node runs, on the prompt worker's thread
    args.always_load_custom_nodes = []
    await comfy_ui.start()
    assert comfy_ui.imports() == []
    found = await asyncio.get_running_loop().run_in_executor(None, lambda: nodes.NODE_CLASS_MAPPINGS["BaseNode"])
    assert found.FUNCTION == "run" and comfy_ui.imports() == ["a_base"]


@pytest.mark.asyncio
async def test_a_pack_that_needs_a_deferred_packs_module_gets_a_second_try(comfy_ui, monkeypatch):
    listdir = lazy_custom_nodes.os.listdir
    monkeypatch.setattr(nodes.os, "listdir", lambda path: sorted(listdir(path)))
    comfy_ui.add("a_base", "import sys\nsys.lazy_test_base = 1\n", node="BaseNode")
    comfy_ui.add("b_user", "import sys\nsys.lazy_test_base\n", node="UserNode")
    args.always_load_custom_nodes = ["b_user"]
    await comfy_ui.start()
    await comfy_ui.object_info()
    try:
        for expected in (["a_base", "b_user", "b_user"], ["a_base", "b_user"]):
            del sys.lazy_test_base
            comfy_ui.imports()
            await comfy_ui.start()
            assert comfy_ui.imports() == expected
            assert "UserNode" in await comfy_ui.object_info()
        assert comfy_ui.record("a_base")["startup_reason"] == "is needed by b_user"
    finally:
        del sys.lazy_test_base


@pytest.mark.asyncio
async def test_unusual_registrations_do_not_break_startup(comfy_ui):
    comfy_ui.add("paths", "import folder_paths, pathlib\nfolder_paths.add_model_folder_path('lazy_test_path', pathlib.Path(__file__).parent)\n", node="PathNode")
    comfy_ui.add("odd", "import folder_paths\nfolder_paths.folder_names_and_paths['lazy_test_odd'] = (['x'],)\n", node="OddNode")
    comfy_ui.add("direct", "import nodes\nclass Direct:\n    RETURN_TYPES = ()\n    INPUT_TYPES = classmethod(lambda s: {'required': {}})\n"
                 "nodes.NODE_CLASS_MAPPINGS['Direct'] = Direct\n", node="OtherNode")
    await comfy_ui.record_and_restart()
    assert comfy_ui.imports() == ["odd"]
    info = await comfy_ui.object_info()
    assert {"PathNode", "OddNode", "Direct", "OtherNode"} <= info.keys()
    assert (await comfy_ui.load("Direct"))["loaded"] == ["direct"]


@pytest.mark.asyncio
async def test_unwritable_cache_is_not_fatal(comfy_ui, caplog):
    comfy_ui.add("first", node="FirstNode")
    comfy_ui.cache.parent.parent.mkdir()
    comfy_ui.cache.parent.write_text("a file, so the folder cannot be created")
    await comfy_ui.start()
    assert "FirstNode" in await comfy_ui.object_info()
    assert "Could not save the lazy custom nodes cache" in caplog.text


@pytest.mark.asyncio
async def test_new_dependency_or_reenabled_node_is_recorded_again(comfy_ui, monkeypatch):
    pack = comfy_ui.add("first", node="FirstNode")
    await comfy_ui.record_and_restart()
    assert comfy_ui.imports() == []
    site = comfy_ui.root / "site"
    (site / "new_package-1.0.dist-info").mkdir(parents=True)
    sys.path.append(str(site))
    await comfy_ui.start()
    assert comfy_ui.imports() == ["first"]

    config = comfy_ui.root / "disabled.yaml"
    config.write_text("disabled_nodes: [Second]")
    monkeypatch.setattr(args, "disabled_nodes_config", str(config))
    code = (pack / "__init__.py").read_text() + "NODE_CLASS_MAPPINGS['Second'] = type('Second', (FirstNode,), {})\n"
    (pack / "__init__.py").write_text(code)
    await comfy_ui.start()
    governance.apply_disabled_nodes({"Second"})
    await comfy_ui.object_info()
    comfy_ui.imports()
    await comfy_ui.start()
    assert comfy_ui.imports() == []
    monkeypatch.setattr(args, "disabled_nodes_config", None)
    monkeypatch.setattr(governance, "_disabled_nodes", frozenset())
    await comfy_ui.start()
    assert comfy_ui.imports() == ["first"] and "Second" in await comfy_ui.object_info()


@pytest.mark.asyncio
async def test_nested_class_patch_and_background_thread_are_detected(comfy_ui, monkeypatch):
    import comfy.ops
    monkeypatch.setattr(comfy.ops.manual_cast.Linear, "forward_comfy_cast_weights", comfy.ops.manual_cast.Linear.forward_comfy_cast_weights)
    monkeypatch.setattr(sys, "lazy_test_stop", threading.Event(), raising=False)
    comfy_ui.add("nested", "import comfy.ops\nold = comfy.ops.manual_cast.Linear.forward_comfy_cast_weights\n"
                 "comfy.ops.manual_cast.Linear.forward_comfy_cast_weights = lambda *a: old(*a)\n", node="NestedNode")
    comfy_ui.add("monitor", "import sys, threading\nthreading.Thread(target=sys.lazy_test_stop.wait, daemon=True).start()\n", node="MonitorNode")
    await comfy_ui.start()
    sys.lazy_test_stop.set()
    assert comfy_ui.record("nested")["startup_reason"].startswith("patches comfy.ops.")
    assert comfy_ui.record("monitor")["startup_reason"] == "starts background work"


def sorted_listdir(monkeypatch):
    listdir = lazy_custom_nodes.os.listdir
    monkeypatch.setattr(nodes.os, "listdir", lambda path: sorted(listdir(path)))


@pytest.mark.asyncio
async def test_broken_pack_gets_only_one_second_try(comfy_ui, monkeypatch):
    sorted_listdir(monkeypatch)
    comfy_ui.add("a_slow", node="SlowNode")
    comfy_ui.add("b_broken", ROUTES + "import does_not_exist\n")
    await comfy_ui.record_and_restart()
    # it failed on the first start, when nothing was deferred, so no deferred pack can be the cause
    comfy_ui.imports()
    for _ in range(2):
        await comfy_ui.start()
        assert comfy_ui.imports() == ["b_broken"]
    # installed while another pack is deferred
    comfy_ui.add("c_broken", ROUTES.replace("lazy_test", "lazy_c") + "import does_not_exist\n")
    await comfy_ui.start()
    assert comfy_ui.imports() == ["a_slow", "b_broken", "c_broken", "c_broken"]
    assert (await comfy_ui.client.get("/api/lazy_c/abc")).status == 200
    await comfy_ui.start()
    assert comfy_ui.imports() == ["b_broken", "c_broken"]


@pytest.mark.asyncio
async def test_pack_with_fewer_nodes_than_recorded_is_recorded_again(comfy_ui, monkeypatch):
    sorted_listdir(monkeypatch)
    monkeypatch.setenv("LAZY_TEST_OPTIONAL", "1")
    comfy_ui.add("a_slow", node="SlowNode")
    pack = comfy_ui.add("b_optional", node="AlwaysNode")
    (pack / "__init__.py").write_text((pack / "__init__.py").read_text() +
                                      "if 'LAZY_TEST_OPTIONAL' in os.environ:\n    NODE_CLASS_MAPPINGS['Optional'] = AlwaysNode\n")
    args.always_load_custom_nodes = ["b_optional"]
    await comfy_ui.record_and_restart()
    comfy_ui.imports()
    monkeypatch.delenv("LAZY_TEST_OPTIONAL")
    await comfy_ui.start()
    assert "Optional" not in await comfy_ui.object_info()
    comfy_ui.imports()
    for _ in range(2):
        await comfy_ui.start()
        assert comfy_ui.imports() == ["b_optional"]
    assert comfy_ui.record("b_optional")["names"] == ["AlwaysNode"]


@pytest.mark.asyncio
async def test_input_types_can_look_up_a_deferred_node(comfy_ui):
    comfy_ui.add("slow", node="SlowNode")
    comfy_ui.add("user", node="UserNode")
    init = comfy_ui.custom_nodes / "user" / "__init__.py"
    init.write_text("import nodes\n" + init.read_text().replace("        return {", "        nodes.NODE_CLASS_MAPPINGS['SlowNode']\n        return {"))
    args.always_load_custom_nodes = ["user"]
    await comfy_ui.record_and_restart()
    assert comfy_ui.imports() == ["user"]
    assert {"SlowNode", "UserNode"} <= (await comfy_ui.object_info()).keys()
    assert comfy_ui.imports() == ["slow"]


@pytest.mark.asyncio
async def test_requests_and_lookups_wait_for_a_load_under_way(comfy_ui):
    comfy_ui.add("third", ROUTES + V3_NODE.format(node="ThirdNode").replace("sleep(0.05)", "sleep(0.5)"))
    await comfy_ui.record_and_restart()
    load = asyncio.create_task(comfy_ui.load("ThirdNode"))
    await asyncio.sleep(0.2)
    assert lazy_custom_nodes._lazy.loading

    assert "ThirdNode" in await comfy_ui.object_info()
    lookup = asyncio.get_running_loop().run_in_executor(None, lambda: nodes.NODE_CLASS_MAPPINGS["ThirdNode"])
    response = await comfy_ui.client.get("/api/lazy_test/abc")

    assert response.status == 200
    assert (await lookup).GET_SCHEMA().node_id == "ThirdNode"
    assert await load == {"loaded": ["third"], "failed": []}
    assert comfy_ui.imports() == ["third"]
