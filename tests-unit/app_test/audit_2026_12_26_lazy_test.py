import sys
import threading
from types import SimpleNamespace

import pytest
import torch

from comfy.cli_args import args

if not torch.cuda.is_available():
    args.cpu = True

import folder_paths
import main
import nodes
from app import governance

from . import lazy_custom_nodes_test
from .lazy_custom_nodes_test import NODE, sorted_listdir

comfy_ui = lazy_custom_nodes_test.comfy_ui


@pytest.mark.asyncio
async def test_second_try_registers_the_routes_of_submodules_again(comfy_ui, monkeypatch):
    sorted_listdir(monkeypatch)
    monkeypatch.setattr(sys, "lazy_test_base", 1, raising=False)
    comfy_ui.add("a_base", "import sys\nsys.lazy_test_base = 1\n", node="BaseNode")
    await comfy_ui.record_and_restart()
    del sys.lazy_test_base
    comfy_ui.add("b_user", "from . import api\nfrom .user_node import NODE_CLASS_MAPPINGS\n",
                 api__py="from aiohttp import web\nfrom server import PromptServer\n"
                         "@PromptServer.instance.routes.get('/lazy_test_sub')\nasync def get(request):\n    return web.Response()\n"
                         "PromptServer.instance.add_on_prompt_handler(lambda data: data)\n",
                 user_node__py="import sys\nsys.lazy_test_base\n" + NODE.format(node="UserNode"))

    await comfy_ui.start()

    assert comfy_ui.imports() == ["a_base", "b_user", "b_user"]
    assert (await comfy_ui.client.get("/api/lazy_test_sub")).status == 200
    assert len(comfy_ui.server.on_prompt_handlers) == 1
    assert comfy_ui.record("b_user")["startup_reason"] == "adds prompt handlers"


@pytest.mark.asyncio
async def test_late_import_keeps_what_other_packs_added_to_its_model_folder(comfy_ui, monkeypatch):
    sorted_listdir(monkeypatch)
    comfy_ui.add("a_creates", "import folder_paths\nfolder_paths.folder_names_and_paths['lazy_test_kind'] = (['/a'], {'.a'})\n", node="CreatesNode")
    comfy_ui.add("b_adds", "import folder_paths\nfolder_paths.add_model_folder_path('lazy_test_kind', '/b')\n"
                 "folder_paths.add_model_folder_path('lazy_test_kind', '/default', is_default=True)\n"
                 "folder_paths.folder_names_and_paths['lazy_test_kind'][1].add('.b')\n", node="AddsNode")
    await comfy_ui.record_and_restart()
    assert await comfy_ui.deferred() == {"CreatesNode": "a_creates"}
    eager = (["/default", "/a", "/b"], {".a", ".b"})
    assert folder_paths.folder_names_and_paths["lazy_test_kind"] == eager

    assert await comfy_ui.load("CreatesNode") == {"loaded": ["a_creates"], "failed": []}

    assert folder_paths.folder_names_and_paths["lazy_test_kind"] == eager


@pytest.mark.asyncio
async def test_dangling_link_does_not_make_deferred_packs_load(comfy_ui, monkeypatch):
    sorted_listdir(monkeypatch)
    comfy_ui.add("a_slow", node="SlowNode")
    try:
        (comfy_ui.custom_nodes / "b_link").symlink_to(comfy_ui.root / "moved_away", target_is_directory=True)
    except OSError:
        pytest.skip("symlinks need extra rights here")
    await comfy_ui.record_and_restart()
    assert comfy_ui.imports() == []
    assert comfy_ui.record("b_link")["startup_reason"] == "failed to import"


@pytest.mark.asyncio
async def test_pack_with_a_disabled_node_stays_deferred_after_use(comfy_ui, monkeypatch):
    config = comfy_ui.root / "disabled.yaml"
    config.write_text("disabled_nodes: [Unwanted]")
    monkeypatch.setattr(args, "disabled_nodes_config", str(config))
    comfy_ui.add("first", NODE.format(node="Unwanted") + "unwanted = NODE_CLASS_MAPPINGS\n", node="FirstNode")
    init = comfy_ui.custom_nodes / "first" / "__init__.py"
    init.write_text(init.read_text() + "NODE_CLASS_MAPPINGS.update(unwanted)\n")
    for expected in ({}, {"FirstNode": "first"}, {"FirstNode": "first"}):
        await comfy_ui.start()
        governance.apply_disabled_nodes({"Unwanted"})
        assert await comfy_ui.deferred() == expected
        await comfy_ui.load("FirstNode")
        info = await comfy_ui.object_info()
        assert "FirstNode" in info and "Unwanted" not in info


@pytest.mark.asyncio
async def test_pack_that_writes_a_file_at_import_stays_deferred_after_use(comfy_ui):
    code = "folder = os.path.dirname(__file__)\nwith open(os.path.join(folder, f'{len(os.listdir(folder))}.json'), 'w'):\n    pass\n"
    pack = comfy_ui.add("first", code, node="FirstNode")
    await comfy_ui.record_and_restart()
    for _ in range(2):
        assert await comfy_ui.deferred() == {"FirstNode": "first"}
        await comfy_ui.load("FirstNode")
        await comfy_ui.start()
    assert await comfy_ui.deferred() == {"FirstNode": "first"}

    # updated while ComfyUI runs: what the record says of it is out of date
    (pack / "helper.py").write_text("")
    await comfy_ui.load("FirstNode")
    await comfy_ui.start()
    assert await comfy_ui.deferred() == {}


@pytest.mark.asyncio
async def test_threads_of_other_packs_do_not_count_as_background_work(comfy_ui, monkeypatch):
    sorted_listdir(monkeypatch)
    test = SimpleNamespace(start_more=threading.Event(), started_more=threading.Event(), end=threading.Event(), stop=threading.Event())
    monkeypatch.setattr(sys, "lazy_test", test, raising=False)
    comfy_ui.add("a_busy", "import sys, threading\ntest = sys.lazy_test\ndef work():\n    test.start_more.wait()\n"
                 "    threading.Thread(target=test.stop.wait, daemon=True).start()\n    test.started_more.set()\n    test.end.wait()\n"
                 "test.worker = threading.Thread(target=work, daemon=True)\ntest.worker.start()\n", node="BusyNode")
    comfy_ui.add("b_harmless", "import sys\nsys.lazy_test.start_more.set()\nassert sys.lazy_test.started_more.wait(20)\n", node="HarmlessNode")
    comfy_ui.add("c_watcher", "import sys, threading\nthreading.Thread(target=sys.lazy_test.stop.wait, daemon=True).start()\n"
                 "sys.lazy_test.end.set()\nsys.lazy_test.worker.join(20)\n", node="WatcherNode")
    start = threading.Thread.start
    await comfy_ui.start()
    test.stop.set()

    assert {name: comfy_ui.record(name)["startup_reason"] for name in ("a_busy", "b_harmless", "c_watcher")} == {
        "a_busy": "starts background work", "b_harmless": None, "c_watcher": "starts background work"}
    assert threading.Thread.start is start


@pytest.mark.asyncio
@pytest.mark.parametrize("code", [0, 1])
async def test_file_that_exits_at_import_does_not_end_comfyui(comfy_ui, caplog, code):
    comfy_ui.add("good", node="GoodNode")
    script = comfy_ui.custom_nodes / "script.py"
    script.write_text(f"import sys\nsys.exit({code})\n")
    await comfy_ui.start(lazy=False)
    assert "GoodNode" in nodes.NODE_CLASS_MAPPINGS
    assert f"Cannot import {script} module" in caplog.text


@pytest.mark.asyncio
async def test_prestartup_script_that_exits_is_named(comfy_ui, caplog):
    pack = comfy_ui.add("restarts", prestartup_script__py="import sys\nsys.exit(0)\n")
    with pytest.raises(SystemExit):
        main.execute_prestartup_script()
    assert str(pack / "prestartup_script.py") in caplog.text


@pytest.mark.asyncio
async def test_prestartup_script_can_define_a_dataclass_with_postponed_annotations(comfy_ui, caplog):
    comfy_ui.add("settings", prestartup_script__py="from __future__ import annotations\nfrom dataclasses import dataclass\n"
                 "@dataclass\nclass Settings:\n    threads: int = 4\nraise ValueError(f'threads: {Settings().threads}')\n")
    main.execute_prestartup_script()
    assert "prestartup_script.py / threads: 4" in caplog.text
    assert "Traceback" in caplog.text


@pytest.mark.asyncio
async def test_error_in_comfy_entrypoint_is_logged_with_its_place(comfy_ui, caplog):
    comfy_ui.add("v3", "from .helpers import nodes\ndef comfy_entrypoint():\n    return nodes()\n", helpers__py="def nodes():\n    return {}['nodes']\n")
    await comfy_ui.start(lazy=False)
    assert "helpers.py\", line 2" in caplog.text


@pytest.mark.asyncio
async def test_web_folder_of_a_pyproject_without_a_name(comfy_ui, caplog):
    for name, project in (("noname", ""), ("badtype", "[project]\nversion = 1.0\n")):
        pack = comfy_ui.add(name, node=name, pyproject__toml=project + '[tool.comfy]\nweb = "js"\n')
        (pack / "js").mkdir()
        (pack / "js" / "x.js").write_text("")
    await comfy_ui.start(lazy=False)

    extensions = await (await comfy_ui.client.get("/api/extensions")).json()
    core = next(path for path in extensions if path.startswith("/extensions/core/"))
    assert "/extensions/noname/x.js" in extensions
    for path in ("/extensions/noname/x.js", core):
        assert (await comfy_ui.client.get(path)).status == 200
    assert f"Unable to parse the pyproject.toml of {comfy_ui.custom_nodes / 'badtype'}: 1 validation error" in caplog.text
