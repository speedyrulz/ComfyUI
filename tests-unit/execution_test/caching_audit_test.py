import asyncio
from types import SimpleNamespace

import pytest
import torch

from comfy.cli_args import args as cli_args

if not torch.cuda.is_available():
    cli_args.cpu = True

from comfy_execution import caching  # noqa: E402


class FakePrompt:
    def __init__(self, node_ids):
        self.nodes = {node_id: {"class_type": "Node"} for node_id in node_ids}

    def has_node(self, node_id):
        return node_id in self.nodes

    def get_node(self, node_id):
        return self.nodes[node_id]

    def get_parent_node_id(self, node_id):
        return None


def _entry():
    return SimpleNamespace(outputs=[[torch.zeros(4)]], ui=None)


async def _run_prompt(cache, node_ids, cached_ids):
    await cache.set_prompt(FakePrompt(node_ids), node_ids, None)
    cache.clean_unused()
    for node_id in node_ids:
        if await cache.get(node_id) is None and node_id in cached_ids:
            await cache.set(node_id, _entry())


def _caches():
    return [caching.LRUCache(caching.CacheKeySetID, max_size=100), caching.RAMPressureCache(caching.CacheKeySetID)]


@pytest.mark.parametrize("cache", _caches(), ids=["lru", "ram"])
def test_e2_bookkeeping_does_not_grow_for_uncached_nodes(cache):
    async def run():
        for i in range(50):
            await _run_prompt(cache, ["out", f"orphan{i}", f"failed{i}"], {"out"})
    asyncio.run(run())
    assert len(cache.cache) == 1
    assert set(cache.used_generation) <= set(cache.cache) | {("orphan49", "Node"), ("failed49", "Node")}
    if isinstance(cache, caching.RAMPressureCache):
        assert set(cache.timestamps) <= set(cache.cache) | {("orphan49", "Node"), ("failed49", "Node")}


def test_e2_lru_eviction_after_pruning():
    cache = caching.LRUCache(caching.CacheKeySetID, max_size=2)

    async def run():
        for i in range(5):
            await _run_prompt(cache, [f"n{i}", f"orphan{i}"], {f"n{i}"})
        await cache.set_prompt(FakePrompt(["n4"]), ["n4"], None)
        cache.clean_unused()
    asyncio.run(run())
    assert set(cache.cache) == {("n3", "Node"), ("n4", "Node")}
    assert set(cache.used_generation) == set(cache.cache)


def test_e2_ram_release_after_pruning(monkeypatch):
    cache = caching.RAMPressureCache(caching.CacheKeySetID)

    async def run():
        for i in range(4):
            await _run_prompt(cache, [f"n{i}", f"orphan{i}"], {f"n{i}"})
    asyncio.run(run())
    monkeypatch.setattr(caching, "virtual_memory_available", lambda: 0)
    assert cache.ram_release(1) > 0
    assert set(cache.cache) == {("n3", "Node")}
    assert cache.ram_release(1, free_active=True) > 0
    assert cache.cache == {}


@pytest.mark.parametrize("cache", _caches(), ids=["lru", "ram"])
def test_e2_node_cached_after_its_marks_were_pruned(cache, monkeypatch):
    async def run():
        await _run_prompt(cache, ["late", "other"], {"other"})
        await _run_prompt(cache, ["other"], set())
        await _run_prompt(cache, ["late"], {"late"})
    asyncio.run(run())
    key = ("late", "Node")
    assert key in cache.cache
    assert cache.used_generation[key] == cache.generation
    if isinstance(cache, caching.RAMPressureCache):
        monkeypatch.setattr(caching, "virtual_memory_available", lambda: 0)
        cache.ram_release(1, free_active=True)
        assert cache.cache == {}
    else:
        cache.max_size = 1
        cache.clean_unused()
        assert set(cache.cache) == {key}
