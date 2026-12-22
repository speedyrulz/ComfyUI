import json
from pathlib import Path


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
