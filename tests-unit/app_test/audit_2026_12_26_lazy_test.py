import sys

import pytest

import folder_paths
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
