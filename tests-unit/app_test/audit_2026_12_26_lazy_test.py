import sys

import pytest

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
