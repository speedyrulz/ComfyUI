import asyncio
import importlib.util
import json
from pathlib import Path

import aiohttp
import pytest
import torch
from aiohttp import web
from aiohttp.test_utils import TestServer

from comfy.cli_args import args

if not torch.cuda.is_available():
    args.cpu = True

from comfy_extras import nodes_audio
from comfy_extras.nodes_math import MathExpressionNode


BLUEPRINTS = Path(__file__).parents[2] / "blueprints"


def _subgraph(blueprint, name):
    definitions = json.loads((BLUEPRINTS / blueprint).read_text(encoding="utf-8"))["definitions"]["subgraphs"]
    graph = next(s for s in definitions if s["name"] == name)
    return graph, {n["id"]: n for n in graph["nodes"]}, {link["id"]: link for link in graph["links"]}


def _node_input(node, name):
    return next(i for i in node["inputs"] if i["name"] == name)


def _mislinked_inputs(graph, links):
    """Links from the subgraph's inputs that the input they start at does not list."""
    return [i for i, link in links.items() if link["origin_id"] == -10 and i not in graph["inputs"][link["origin_slot"]]["linkIds"]]


def test_gapa1_depth_to_video_audio_vae_uses_the_checkpoint():
    graph, nodes_by_id, links = _subgraph("Depth to Video (ltx 2.0).json", "Depth to Video (LTX 2.0)")
    loader = next(n for n in nodes_by_id.values() if n["type"] == "LTXVAudioVAELoader")
    link = links[_node_input(loader, "ckpt_name")["link"]]
    assert graph["inputs"][link["origin_slot"]]["name"] == "ckpt_name"
    assert _mislinked_inputs(graph, links) == []


def test_gapa2_pose_to_video_conditions_the_first_frame_for_every_seed():
    graph, nodes_by_id, links = _subgraph("Pose to Video (LTX 2.0).json", "Pose to Video (LTX 2.0)")
    inplace = [n for n in nodes_by_id.values() if n["type"] == "LTXVImgToVideoInplace"]
    assert [(_node_input(n, "bypass")["link"], n["widgets_values"][1]) for n in inplace] == [(None, False)] * 2
    assert _mislinked_inputs(graph, links) == []


@pytest.mark.parametrize("start, duration, fps", [(0, 5, 24.0), (12, 2, 24.0), (1, 1, 8.0)])
def test_gapa3_void_inpaint_start_is_a_frame_index(start, duration, fps):
    graph, nodes_by_id, links = _subgraph("Video Inpaint (VOID).json", "Video Inpaint (VOID)")

    def value(link_id):
        link = links[link_id]
        if link["origin_id"] == -10:
            return {"start_frame_index": start, "duration_seconds": duration}[graph["inputs"][link["origin_slot"]]["name"]]
        node = nodes_by_id[link["origin_id"]]
        if node["type"] == "PrimitiveInt":
            return value(node["inputs"][0]["link"])
        if node["type"] == "GetVideoComponents":
            return [None, None, fps][link["origin_slot"]]
        assert node["type"] == "ComfyMathExpression"
        values = {i["label"]: value(i["link"]) for i in node["inputs"] if i["name"].startswith("values.") and i["link"] is not None}
        return MathExpressionNode.execute(node["widgets_values"][0], values).args[link["origin_slot"]]

    def inputs(node_type, *names):
        node = next(n for n in nodes_by_id.values() if n["type"] == node_type)
        return [value(_node_input(node, name)["link"]) for name in names]

    assert inputs("ImageFromBatch", "batch_index", "length") == [start, int(duration * fps)]
    assert inputs("TrimAudioDuration", "start_index", "duration") == [start / fps, duration]


def test_gapa4_merge_videos_plays_the_second_audio_after_the_first():
    graph, nodes_by_id, links = _subgraph("Merge Videos.json", "Merge Videos")
    labels = [i.get("label") for i in graph["inputs"]]
    clips = {"base_video": torch.full((1, 2, 2000), 0.1), "second_video": torch.full((1, 2, 1000), 0.4)}
    join = next(n for n in nodes_by_id.values() if n["type"].startswith("Audio"))

    def audio(name):
        components = nodes_by_id[links[_node_input(join, name)["link"]]["origin_id"]]
        clip = labels[links[_node_input(components, "video")["link"]]["origin_slot"]]
        return {"waveform": clips[clip], "sample_rate": 1000}

    out = getattr(nodes_audio, join["type"]).execute(audio("audio1"), audio("audio2"), *join["widgets_values"]).args[0]
    assert torch.equal(out["waveform"], torch.cat([clips["base_video"], clips["second_video"]], dim=2))


def test_gapa6_multigpu_benchmark_stops_when_the_server_goes_away():
    path = Path(__file__).parents[2] / "script_examples" / "multigpu_benchmark.py"
    spec = importlib.util.spec_from_file_location("multigpu_benchmark", path)
    benchmark = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(benchmark)

    async def run():
        queued = asyncio.Event()

        async def ws(request):
            socket = web.WebSocketResponse()
            await socket.prepare(request)
            await queued.wait()
            await socket.close()
            return socket

        async def prompt(request):
            queued.set()
            return web.json_response({"prompt_id": "p"})

        async def system_stats(request):
            return web.json_response({"devices": []})

        app = web.Application()
        app.add_routes([web.get("/ws", ws), web.post("/prompt", prompt), web.get("/system_stats", system_stats)])
        async with TestServer(app) as test_server, aiohttp.ClientSession() as session:
            server = benchmark.Server(session, f"{test_server.host}:{test_server.port}")
            await server.connect()

            # caught inside the task: a SystemExit that leaves one stops the event loop
            async def lost():
                with pytest.raises(SystemExit, match="server connection lost"):
                    await server.run({"1": {"class_type": "X", "inputs": {}}})

            await asyncio.wait_for(lost(), 10)

    asyncio.run(run())
