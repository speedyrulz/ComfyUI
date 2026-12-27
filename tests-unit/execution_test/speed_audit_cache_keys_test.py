import asyncio
import itertools

import pytest
import torch

from comfy.cli_args import args

if not torch.cuda.is_available():
    args.cpu = True

import nodes  # noqa: E402
from comfy_execution.cache_provider import _serialize_cache_key  # noqa: E402
from comfy_execution.caching import CacheKeySetInputSignature, to_hashable  # noqa: E402
from comfy_execution.graph import DynamicPrompt  # noqa: E402
from comfy_execution.graph_utils import is_link  # noqa: E402


class AddInt:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"a": ("INT",), "b": ("INT",)}}

    RETURN_TYPES = ("INT",)
    FUNCTION = "run"


class NotChanged:
    async def get(self, node_id):
        return False


def reference_key(prompt, node_id):
    """The input signature with every part, links included, built through to_hashable."""
    ancestors, order = [], {}

    def walk(nid):
        inputs = prompt[nid]["inputs"]
        for key in sorted(inputs):
            if is_link(inputs[key]) and inputs[key][0] not in order:
                ancestors.append(inputs[key][0])
                order[inputs[key][0]] = len(ancestors) - 1
                walk(inputs[key][0])

    def immediate(nid):
        node = prompt[nid]
        parts = [node["class_type"], False]
        for key in sorted(node["inputs"]):
            value = node["inputs"][key]
            parts.append((key, ("ANCESTOR", order[value[0]], value[1])) if is_link(value) else (key, value))
        return to_hashable(parts)

    walk(node_id)
    return frozenset(zip(itertools.count(), [immediate(node_id)] + [immediate(a) for a in ancestors]))


def chain(n):
    prompt = {"0": {"class_type": "SpeedAuditAddInt", "inputs": {"a": 1, "b": 1}}}
    for i in range(1, n):
        prompt[str(i)] = {"class_type": "SpeedAuditAddInt", "inputs": {"a": [str(i - 1), 0], "b": 1}}
    return prompt


def diamond(n):
    prompt = {
        "0": {"class_type": "SpeedAuditAddInt", "inputs": {"a": 1, "b": {"x": [1, 2.5], "y": None}}},
        "1": {"class_type": "SpeedAuditAddInt", "inputs": {"a": ["0", 0.0], "b": "text"}},
    }
    for i in range(2, n):
        prompt[str(i)] = {"class_type": "SpeedAuditAddInt", "inputs": {"a": [str(i - 1), 0], "b": [str(i - 2), 1]}}
    return prompt


def odd_links():
    # links with a bool output index and a non-string input key, as built programmatically
    return {
        "0": {"class_type": "SpeedAuditAddInt", "inputs": {"a": 1, "b": 2}},
        "1": {"class_type": "SpeedAuditAddInt", "inputs": {"a": ["0", True], "b": ["0", 0]}},
        "2": {"class_type": "SpeedAuditAddInt", "inputs": {("a", 0): ["1", 0], ("b", 1): ["0", 0]}},
    }


def equal_links():
    # output indices that are equal but serialize differently, on links that are otherwise the same
    return {
        "0": {"class_type": "SpeedAuditAddInt", "inputs": {"a": 1, "b": 2}},
        **{str(i): {"class_type": "SpeedAuditAddInt", "inputs": {"a": ["0", output], "b": 1}} for i, output in enumerate((0, 0.0, False), 1)},
    }


@pytest.mark.parametrize("prompt", [chain(40), diamond(30), odd_links(), equal_links()], ids=["chain", "diamond", "odd-links", "equal-links"])
def test_input_signature_keys_match_to_hashable_form(monkeypatch, prompt):
    monkeypatch.setitem(nodes.NODE_CLASS_MAPPINGS, "SpeedAuditAddInt", AddInt)
    key_set = CacheKeySetInputSignature(DynamicPrompt(prompt), prompt.keys(), NotChanged())
    asyncio.run(key_set.add_keys(list(prompt.keys())))

    for node_id in prompt:
        expected = reference_key(prompt, node_id)
        assert key_set.get_data_key(node_id) == expected
        # External cache providers hash the key, so its serialized form must not change either.
        assert _serialize_cache_key(key_set.get_data_key(node_id)) == _serialize_cache_key(expected)
