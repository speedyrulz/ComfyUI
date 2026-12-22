import torch

from comfy.cli_args import args

if not torch.cuda.is_available():
    args.cpu = True

import nodes
from app.node_replace_manager import NodeReplaceManager
from comfy_api.latest import IO


def test_replacing_two_linked_nodes_remaps_the_link(monkeypatch):
    monkeypatch.setitem(nodes.NODE_CLASS_MAPPINGS, "AuditNewSource", object)
    monkeypatch.setitem(nodes.NODE_CLASS_MAPPINGS, "AuditNewTarget", object)
    manager = NodeReplaceManager()
    manager.register(IO.NodeReplace("AuditNewSource", "AuditOldSource", input_mapping=[], output_mapping=[
        {"new_idx": 1, "old_idx": 0}, {"new_idx": 2, "old_idx": 1},
    ]))
    manager.register(IO.NodeReplace("AuditNewTarget", "AuditOldTarget", input_mapping=[
        {"new_id": "new_in", "old_id": "old_in"},
    ], output_mapping=[]))

    # the processing order comes from a set, so one pair of ids can pass by luck
    prompt = {}
    for i in range(30):
        prompt[f"source{i}"] = {"class_type": "AuditOldSource", "inputs": {}}
        prompt[f"target{i}"] = {"class_type": "AuditOldTarget", "inputs": {"old_in": [f"source{i}", 0]}}
    manager.apply_replacements(prompt)

    for i in range(30):
        assert prompt[f"target{i}"] == {"class_type": "AuditNewTarget", "inputs": {"new_in": [f"source{i}", 1]}, "_meta": {}}
