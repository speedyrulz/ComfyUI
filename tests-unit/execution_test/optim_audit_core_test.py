import asyncio
import itertools
import zlib

import pytest
import torch

from comfy.cli_args import args as cli_args

if not torch.cuda.is_available():
    cli_args.cpu = True

import nodes  # noqa: E402
import comfy.lora  # noqa: E402
import comfy.utils  # noqa: E402
from comfy_execution import caching  # noqa: E402
from comfy_execution.caching import CacheKeySetInputSignature, to_hashable, include_unique_id_in_input  # noqa: E402
from comfy_execution.graph_utils import is_link  # noqa: E402


class PlainNode:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {}}


class NotIdempotentNode(PlainNode):
    NOT_IDEMPOTENT = True


class UniqueIdNode:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {}, "hidden": {"uid": "UNIQUE_ID"}}


class FakePrompt:
    def __init__(self, nodes_):
        self.nodes = nodes_

    def has_node(self, node_id):
        return node_id in self.nodes

    def get_node(self, node_id):
        return self.nodes[node_id]


class FakeIsChanged:
    async def get(self, node_id):
        return "changed" if node_id == "3" else None


class ReferenceSignature(CacheKeySetInputSignature):
    async def get_node_signature(self, dynprompt, node_id):
        signature = []
        ancestors, order_mapping = self.get_ordered_ancestry(dynprompt, node_id)
        signature.append(await self.get_immediate_node_signature(dynprompt, node_id, order_mapping))
        for ancestor_id in ancestors:
            signature.append(await self.get_immediate_node_signature(dynprompt, ancestor_id, order_mapping))
        return to_hashable(signature)

    async def get_immediate_node_signature(self, dynprompt, node_id, ancestor_order_mapping):
        if not dynprompt.has_node(node_id):
            return [float("NaN")]
        node = dynprompt.get_node(node_id)
        class_type = node["class_type"]
        class_def = nodes.NODE_CLASS_MAPPINGS[class_type]
        signature = [class_type, await self.is_changed_cache.get(node_id)]
        if self.include_node_id_in_input() or (hasattr(class_def, "NOT_IDEMPOTENT") and class_def.NOT_IDEMPOTENT) or include_unique_id_in_input(class_type):
            signature.append(node_id)
        inputs = node["inputs"]
        for key in sorted(inputs.keys()):
            if is_link(inputs[key]):
                (ancestor_id, ancestor_socket) = inputs[key]
                signature.append((key, ("ANCESTOR", ancestor_order_mapping[ancestor_id], ancestor_socket)))
            else:
                signature.append((key, inputs[key]))
        return signature


@pytest.fixture
def node_classes(monkeypatch):
    monkeypatch.setitem(nodes.NODE_CLASS_MAPPINGS, "AuditPlain", PlainNode)
    monkeypatch.setitem(nodes.NODE_CLASS_MAPPINGS, "AuditNotIdempotent", NotIdempotentNode)
    monkeypatch.setitem(nodes.NODE_CLASS_MAPPINGS, "AuditUniqueId", UniqueIdNode)
    for name in ("AuditPlain", "AuditNotIdempotent", "AuditUniqueId"):
        monkeypatch.delitem(caching.NODE_CLASS_CONTAINS_UNIQUE_ID, name, raising=False)
    yield
    for name in ("AuditPlain", "AuditNotIdempotent", "AuditUniqueId"):
        caching.NODE_CLASS_CONTAINS_UNIQUE_ID.pop(name, None)


def _prompt():
    return {
        "1": {"class_type": "AuditPlain", "inputs": {"a": 1, "b": "x", "d": {"k": [1, 2, {"z": 3}]}, "l": [1.5, "s", None]}},
        "2": {"class_type": "AuditPlain", "inputs": {"in": ["1", 0], "w": 4}},
        "3": {"class_type": "AuditNotIdempotent", "inputs": {"in": ["2", 1], "in2": ["1", 0]}},
        "4": {"class_type": "AuditUniqueId", "inputs": {"x": ["3", 0], "y": ["2", 0]}},
        "5": {"class_type": "AuditPlain", "inputs": {"in": ["4", 0], "missing": ["99", 0], "v": 7}},
        "6": {"class_type": "AuditPlain", "inputs": {"in": ["5", 0], "in2": ["1", 2], "in3": ["3", 0]}},
    }


@pytest.mark.parametrize("subclass_node_id", [False, True])
def test_signature_keys_match_reference(node_classes, subclass_node_id):
    prompt = FakePrompt(_prompt())
    ids = list(prompt.nodes)

    class New(CacheKeySetInputSignature):
        def include_node_id_in_input(self):
            return subclass_node_id

    class Old(ReferenceSignature):
        def include_node_id_in_input(self):
            return subclass_node_id

    async def build(cls):
        keys = cls(prompt, ids, FakeIsChanged())
        await keys.add_keys(ids)
        return keys

    new = asyncio.run(build(New))
    old = asyncio.run(build(Old))
    for node_id in ids:
        if node_id == "5" or node_id == "6":
            # keys of these nodes contain a missing ancestor, a fresh NaN each time
            assert new.get_data_key(node_id) != old.get_data_key(node_id)
            continue
        assert new.get_data_key(node_id) == old.get_data_key(node_id)
        assert hash(new.get_data_key(node_id)) == hash(old.get_data_key(node_id))
    assert new.keys.keys() == old.keys.keys()
    assert new.subcache_keys == old.subcache_keys


def test_signature_missing_ancestor_is_never_equal(node_classes):
    prompt = FakePrompt(_prompt())

    async def build():
        keys = CacheKeySetInputSignature(prompt, ["5"], FakeIsChanged())
        await keys.add_keys(["5"])
        return keys

    assert asyncio.run(build()).get_data_key("5") != asyncio.run(build()).get_data_key("5")


class ObjectIsChanged:
    async def get(self, node_id):
        return object() if node_id == "1" else None


def test_signature_unhashable_ancestor_keeps_siblings_apart(node_classes):
    # Two identical siblings of an ancestor whose IS_CHANGED value cannot be hashed:
    # the old algorithm never let their keys compare equal, so neither may the memoized one.
    prompt = FakePrompt({
        "1": {"class_type": "AuditPlain", "inputs": {"a": 1}},
        "2": {"class_type": "AuditPlain", "inputs": {"in": ["1", 0]}},
        "3": {"class_type": "AuditPlain", "inputs": {"in": ["1", 0]}},
    })
    ids = list(prompt.nodes)
    is_changed = ObjectIsChanged()

    async def build(cls):
        keys = cls(prompt, ids, is_changed)
        await keys.add_keys(ids)
        return keys

    old = asyncio.run(build(ReferenceSignature))
    new = asyncio.run(build(CacheKeySetInputSignature))
    assert old.get_data_key("2") != old.get_data_key("3")
    assert new.get_data_key("2") != new.get_data_key("3")


def _old_string_to_seed(data):
    crc = 0xFFFFFFFF
    for byte in data:
        if isinstance(byte, str):
            byte = ord(byte)
        crc ^= byte
        for _ in range(8):
            if crc & 1:
                crc = (crc >> 1) ^ 0xEDB88320
            else:
                crc >>= 1
    return crc ^ 0xFFFFFFFF


@pytest.mark.parametrize("data", ["", "diffusion_model.input_blocks.0.0.weight", "caf\u00e9", "\u4e2d\u6587 key", b"", b"\x00\xff abc"])
def test_string_to_seed_matches_old(data):
    assert comfy.utils.string_to_seed(data) == _old_string_to_seed(data)


def test_string_to_seed_ascii_matches_crc32():
    assert comfy.utils.string_to_seed("abc") == zlib.crc32(b"abc")


def _old_tiled_scale_2d(samples, tile, overlap):
    s = samples
    out = torch.zeros_like(s)
    out_div = torch.zeros([1, 1] + list(s.shape[2:]))
    positions = [range(0, s.shape[d + 2] - overlap[d], tile[d] - overlap[d]) if s.shape[d + 2] > tile[d] else [0] for d in range(2)]
    for it in itertools.product(*positions):
        s_in = s
        upscaled = []
        for d in range(2):
            pos = max(0, min(s.shape[d + 2] - overlap[d], it[d]))
            l = min(tile[d], s.shape[d + 2] - pos)
            s_in = s_in.narrow(d + 2, pos, l)
            upscaled.append(pos)
        ps = s_in
        mask = torch.ones([1, 1] + list(ps.shape[2:]))
        for d in range(2, 4):
            feather = overlap[d - 2]
            if feather >= mask.shape[d]:
                continue
            for t in range(feather):
                a = (t + 1) / feather
                mask.narrow(d, t, 1).mul_(a)
                mask.narrow(d, mask.shape[d] - 1 - t, 1).mul_(a)
        o = out
        o_d = out_div
        for d in range(2):
            o = o.narrow(d + 2, upscaled[d], ps.shape[d + 2])
            o_d = o_d.narrow(d + 2, upscaled[d], ps.shape[d + 2])
        o.add_(ps * mask)
        o_d.add_(mask)
    return out.div_(out_div)


@pytest.mark.parametrize("shape,tile,overlap", [((40, 40), (16, 16), (4, 4)), ((30, 50), (20, 20), (8, 8)), ((24, 33), (8, 16), (6, 12)), ((50, 50), (12, 12), (8, 8))])
def test_tiled_scale_matches_old_mask_loop(shape, tile, overlap):
    torch.manual_seed(0)
    samples = torch.rand([1, 3] + list(shape))
    new = comfy.utils.tiled_scale_multidim(samples, lambda x: x, tile=tile, overlap=overlap, upscale_amount=1, out_channels=3, output_device="cpu")
    # exact unless tiles are smaller than 2*feather, where the two ramps overlap and the product order differs by 1 ulp
    assert torch.allclose(new, _old_tiled_scale_2d(samples, tile, overlap), rtol=0, atol=1e-6)


def test_lora_key_map_default_not_shared():
    class Tiny(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.lin = torch.nn.Linear(2, 2)

    class Clip(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.lin = torch.nn.Linear(2, 2)

    a = comfy.lora.model_lora_keys_clip(Clip())
    b = comfy.lora.model_lora_keys_clip(Clip())
    assert a is not b
    a["extra"] = "x"
    assert "extra" not in comfy.lora.model_lora_keys_clip(Clip())
