import asyncio
import os
import subprocess
import sys
import threading
import urllib.parse
from types import SimpleNamespace

import pytest
import torch
from aiohttp import web

from comfy.cli_args import args

if not torch.cuda.is_available():
    args.cpu = True

import folder_paths
import main
import nodes
from app import governance
from app.custom_node_manager import CustomNodeManager
from utils.extra_config import load_extra_path_config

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
    (comfy_ui.custom_nodes / "b_link").symlink_to(comfy_ui.root / "moved_away", target_is_directory=True)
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


async def raw_request(comfy_ui, path, method="GET", **headers):
    """Status, headers and body for a path that is sent as it is: clients resolve .. themselves."""
    reader, writer = await asyncio.open_connection("127.0.0.1", comfy_ui.client.port)
    lines = [f"{method} {path} HTTP/1.1", "Host: 127.0.0.1", "Connection: close", *(f"{name.replace('_', '-')}: {value}" for name, value in headers.items())]
    writer.write("\r\n".join([*lines, "", ""]).encode())
    head, _, body = (await reader.read()).partition(b"\r\n\r\n")
    writer.close()
    status, *lines = head.decode().split("\r\n")
    return int(status.split()[1]), {k.lower(): v for k, v in (line.split(": ", 1) for line in lines if not line.startswith("Date"))}, body


TRAVERSALS = ["../{0}", "%2e%2e/{0}", "..%2f{0}", "%2e%2e%2f{0}", "..%5c{0}", "sub/../../{0}", "..%252f{0}", "%2Fetc/passwd", "/etc/passwd",
              "//localhost/share/{0}", "C:/{0}", "C:%5c{0}", "%5c%5clocalhost%5c{0}", "link.txt", "sub", "", "nothing.js"]


@pytest.mark.asyncio
async def test_web_files_of_packs_with_names_that_need_escaping(comfy_ui):
    names = ["plain", "my pack", "Foo (1)", "Foo[dev]", "für", "包", "a#b", "a%20b", "a%2Fb", "a{b}", "a+b&c;d"]
    (comfy_ui.root / "secret.txt").write_text("secret")
    for i, name in enumerate(names):
        pack = comfy_ui.add(f"pack{i}", 'WEB_DIRECTORY = "js"\n', node=f"Node{i}").rename(comfy_ui.custom_nodes / name)
        (pack / "js" / "sub").mkdir(parents=True)
        (pack / "js" / "sub" / "x y.js").write_text("0123456789")
        (pack / "js" / "link.txt").symlink_to(comfy_ui.root / "secret.txt")
    (comfy_ui.custom_nodes / "single.py").write_text('WEB_DIRECTORY = "plain/js"\nNODE_CLASS_MAPPINGS = {}\n')
    names.append("single")
    await comfy_ui.start(lazy=False)

    listed = [path for path in await (await comfy_ui.client.get("/api/extensions")).json() if path.endswith("/x y.js")]
    assert sorted(listed) == sorted(f"/extensions/{urllib.parse.quote(name)}/sub/x y.js" for name in names)
    refused = {}
    for name in names:
        path = f"/extensions/{urllib.parse.quote(name)}/sub/x%20y.js"
        status, headers, body = await raw_request(comfy_ui, path)
        assert (status, body, headers["cache-control"]) == (200, b"0123456789", "no-store")
        assert await raw_request(comfy_ui, path, method="HEAD") == (200, headers, b"")
        assert (await raw_request(comfy_ui, path, Range="bytes=2-4"))[::2] == (206, b"234")
        assert (await raw_request(comfy_ui, path, If_None_Match=headers["etag"]))[0] == 304
        assert (await raw_request(comfy_ui, path, method="POST"))[0] == 405
        refused[name] = [(await raw_request(comfy_ui, f"/extensions/{urllib.parse.quote(name)}/{path.format('__init__.py')}"))[0] for path in TRAVERSALS]
    assert set(refused["plain"]) == {403, 404}
    assert all(statuses == refused["plain"] for statuses in refused.values())


@pytest.mark.asyncio
async def test_every_listed_workflow_template_is_served(comfy_ui):
    (comfy_ui.root / "secret.txt").write_text("secret")
    packs = {"plain": ["example_workflows"], "two": ["example_workflows", "examples"], "my {pack}": ["workflows"],
             "off.disabled": ["example"], "broken": ["workflow"]}
    for name, folders in packs.items():
        pack = comfy_ui.add(name, "import does_not_exist\n" if name == "broken" else "")
        for folder in folders:
            (pack / folder / "sub").mkdir(parents=True)
            (pack / folder / f"in {folder}.json").write_text("0123456789")
            (pack / folder / f"in {folder}.jpg").write_text("0123456789")
            (pack / folder / "link.txt").symlink_to(comfy_ui.root / "secret.txt")
    comfy_ui.add("file", example="a file, not a folder")
    await comfy_ui.start(lazy=False)

    listed = await (await comfy_ui.client.get("/api/workflow_templates")).json()
    assert listed == {"plain": ["in example_workflows"], "two": ["in example_workflows", "in examples"], "my {pack}": ["in workflows"]}
    refused = {}
    for name, templates in listed.items():
        prefix = f"/api/workflow_templates/{urllib.parse.quote(name)}/"
        for path in (prefix + urllib.parse.quote(template) for template in templates):
            status, headers, body = await raw_request(comfy_ui, path + ".json")
            assert (status, body, "cache-control" in headers) == (200, b"0123456789", False)
            assert await raw_request(comfy_ui, path + ".json", method="HEAD") == (200, headers, b"")
            assert (await raw_request(comfy_ui, path + ".json", Range="bytes=2-4"))[::2] == (206, b"234")
            assert (await raw_request(comfy_ui, path + ".json", If_None_Match=headers["etag"]))[0] == 304
            assert (await raw_request(comfy_ui, path + ".json", method="POST"))[0] == 405
            assert (await raw_request(comfy_ui, path + ".jpg"))[1]["cache-control"] == "public, max-age=86400"
        refused[name] = [(await raw_request(comfy_ui, prefix + path.format("__init__.py")))[0] for path in TRAVERSALS]
    assert {status for statuses in refused.values() for status in statuses} == {403, 404}


def test_undecodable_folder_name_does_not_stop_the_start(tmp_path):
    (tmp_path / "workflows").mkdir()
    CustomNodeManager().add_routes(web.RouteTableDef(), web.Application(), [("caf\udce9", str(tmp_path))])


@pytest.mark.parametrize("base_path", ["models", None])
def test_extra_model_paths_can_be_empty_or_a_list(tmp_path, monkeypatch, base_path):
    monkeypatch.setattr(folder_paths, "folder_names_and_paths", {})
    config = tmp_path / "extra_model_paths.yaml"
    config.write_text(f"comfyui:\n  base_path: {base_path or ''}\n  checkpoints:\n  loras:\n    - one\n    -\n    - two\n  vae: |\n    three\n    four\n")
    load_extra_path_config(str(config))
    root = tmp_path / (base_path or "")
    assert {name: paths for name, (paths, _) in folder_paths.folder_names_and_paths.items()} == {
        "loras": [str(root / "one"), str(root / "two")], "vae": [str(root / "three"), str(root / "four")]}


@pytest.mark.parametrize("flags, block, expected", [
    ([], "", "True [] False"),
    (["--enable-assets"], "", "True [] True"),
    ([], "sys.modules['alembic'] = None", "False ['alembic'] False"),
    (["--enable-assets"], "sys.modules['alembic'] = None", "False ['alembic'] False"),
])
def test_alembic_is_imported_only_with_assets_on_and_still_required(flags, block, expected):
    code = f"""import sys
import comfy.options
comfy.options.enable_args_parsing()
{block}
from app.database.db import dependencies_available, missing_dependencies
loaded = "alembic.command" in sys.modules
print("result:", dependencies_available(), missing_dependencies(), loaded)"""
    root = os.path.dirname(os.path.abspath(main.__file__))
    result = subprocess.run([sys.executable, "-c", code, "--cpu", *flags], cwd=root, capture_output=True, text=True)
    assert f"result: {expected}" in result.stdout, result.stderr
