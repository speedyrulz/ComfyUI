import asyncio
import base64
import gc
import json
import os
import struct
import subprocess
import sys
import uuid
from io import BytesIO
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch
from aiohttp.test_utils import TestClient, TestServer
from PIL import Image

from comfy.cli_args import args

if not torch.cuda.is_available():
    args.cpu = True

import comfy.hooks  # noqa: E402
import comfy.model_management  # noqa: E402
import comfy.model_patcher  # noqa: E402
import comfy.ops  # noqa: E402
import comfy.sd  # noqa: E402
import comfy.utils  # noqa: E402
import execution  # noqa: E402
import folder_paths  # noqa: E402
import main  # noqa: E402
import nodes  # noqa: E402
import server  # noqa: E402
from app.assets.manager import NoAssets  # noqa: E402
from comfy_api.latest import io, ui  # noqa: E402
from comfy.text_encoders import bpe_tokenizer, gemma4, gpt_oss, muse_glimmer  # noqa: E402
from comfy_extras import nodes_attention_multiply  # noqa: E402
from comfy_extras.nodes_model_merging import VAESave  # noqa: E402
from comfy_execution.graph import DynamicPrompt  # noqa: E402
from comfy_execution.graph_utils import ExecutionBlocker  # noqa: E402
from comfy_execution.progress import ProgressRegistry, WebUIProgressHandler  # noqa: E402

CPU = torch.device("cpu")


def run(prompt):
    """Validate and run a prompt; returns the validation errors, the run and the events."""
    async def go():
        prompt_id = str(uuid.uuid4())
        valid, _, outputs, errors = await execution.validate_prompt(prompt_id, prompt, None)
        if not valid:
            return errors, None, []
        events = []
        fake_server = SimpleNamespace(client_id=None, last_node_id=None, sockets_metadata={},
                                      send_sync=lambda event, data, sid=None: events.append((event, data)), queue_updated=lambda: None)
        executor = execution.PromptExecutor(fake_server, cache_type=execution.CacheType.NONE, cache_args={"ram": 0, "ram_inactive": 0})
        return errors, await executor.execute_async(prompt, prompt_id, execute_outputs=outputs), events
    return asyncio.run(go())


@pytest.fixture
def register(monkeypatch):
    def add(name, inputs, execute, **schema):
        node = type(name, (io.ComfyNode,), {
            "define_schema": classmethod(lambda cls: io.Schema(node_id=name, inputs=inputs, **{"outputs": [], **schema})),
            "execute": classmethod(execute),
        })
        monkeypatch.setitem(nodes.NODE_CLASS_MAPPINGS, name, node)
    return add


def format_input(**kwargs):
    codec = io.DynamicCombo.Input("codec", options=[io.DynamicCombo.Option("h264", []), io.DynamicCombo.Option("av1", [])])
    return io.DynamicCombo.Input("format", options=[io.DynamicCombo.Option("mp4", [codec]), io.DynamicCombo.Option("gif", [])], **kwargs)


@pytest.mark.parametrize("inputs,error", [
    ({"format": "avi"}, ("invalid_dynamic_input", "format: 'avi' not in ['mp4', 'gif']")),
    ({}, ("required_input_missing", "format")),
    ({"format": "mp4", "format.codec": "vp9"}, ("invalid_dynamic_input", "format.codec: 'vp9' not in ['h264', 'av1']")),
])
def test_bad_dynamic_combo_choice_is_rejected_before_running(register, inputs, error):
    register("Save", [format_input()], lambda cls, format: io.NodeOutput(), is_output_node=True)
    errors, result, _ = run({"1": {"class_type": "Save", "inputs": inputs}})
    assert result is None
    assert [(e["type"], e["details"]) for e in errors["1"]["errors"]] == [error]


@pytest.mark.parametrize("inputs,expected", [
    ({}, None),
    ({"format": None}, None),
    ({"format": "mp4"}, {"format": "mp4"}),
])
@pytest.mark.parametrize("optional", [False, True])
def test_prompts_may_omit_a_dynamic_combo_with_a_default(register, optional, inputs, expected):
    received = []
    register("Save", [format_input(optional=optional)], lambda cls, format=None: received.append(format), is_output_node=True)
    errors, result, _ = run({"1": {"class_type": "Save", "inputs": inputs}})
    assert errors == {} and result.success
    assert received == [expected]


def test_prompt_with_a_list_widget_can_be_queued_again(register):
    received = []
    register("Boxes", [io.BoundingBoxes.Input("boxes")], lambda cls, boxes: received.append(boxes), is_output_node=True)
    boxes = [{"x": 0, "y": 0, "width": 8, "height": 8}] * 3
    prompt = {"1": {"class_type": "Boxes", "inputs": {"boxes": {"__value__": boxes}}}}
    for _ in range(2):
        errors, result, _ = run(prompt)
        assert errors == {} and result.success
    assert received == [boxes, boxes]
    assert prompt["1"]["inputs"] == {"boxes": {"__value__": boxes}}


@pytest.mark.parametrize("sizes", [(3, 1), (1, 3)])
def test_ui_values_of_a_mapped_node_keep_keys_that_some_results_lack(register, sizes):
    register("Source", [], lambda cls: io.NodeOutput(list(sizes)), outputs=[io.Int.Output(is_output_list=True)])
    register("Save", [io.Int.Input("n")], lambda cls, n: io.NodeOutput(
        ui=ui.SavedImages([ui.SavedResult(f"{n}.png", "", io.FolderType.output)], is_animated=n > 1)), is_output_node=True)
    _, result, _ = run({"1": {"class_type": "Source"}, "2": {"class_type": "Save", "inputs": {"n": ["1", 0]}}})
    assert result.success, result.status_messages
    output = result.history_result["outputs"]["2"]
    assert [image["filename"] for image in output["images"]] == [f"{n}.png" for n in sizes]
    assert output["animated"] == [True]


@pytest.mark.parametrize("is_async", [False, True])
def test_v3_node_can_return_a_silent_blocker_in_a_dict(register, is_async):
    def gate(cls):
        return {"result": ExecutionBlocker(None), "ui": {"state": ["blocked"]}}

    async def async_gate(cls):
        return gate(cls)

    received = []
    register("Gate", [], async_gate if is_async else gate, outputs=[io.Int.Output(), io.Int.Output()])
    register("Save", [io.Int.Input("n")], lambda cls, n: received.append(n), is_output_node=True)
    _, result, _ = run({"1": {"class_type": "Gate"}, "2": {"class_type": "Save", "inputs": {"n": ["1", 1]}}})
    assert result.success, result.status_messages
    assert received == []
    assert result.history_result["outputs"]["1"] == {"state": ["blocked"]}


def test_nodes_load_with_the_core_modules_out_of_the_collector(monkeypatch):
    class Loaded(Exception):
        pass

    seen = []

    async def init_extra_nodes(**kwargs):
        seen.append((gc.get_freeze_count(), gc.get_threshold()))
        raise Loaded

    monkeypatch.setattr(main.server, "PromptServer", MagicMock())
    monkeypatch.setattr(main.nodes, "init_extra_nodes", init_extra_nodes)
    monkeypatch.setattr(main, "default_asset_manager", MagicMock())
    monkeypatch.setattr(main.hook_breaker_ac10a0, "save_functions", lambda: None)
    monkeypatch.setattr(main.feature_flags, "set_server_feature", lambda *args: None)
    monkeypatch.setattr(args, "disable_assets", True)
    monkeypatch.setattr(args, "enable_manager", False)
    monkeypatch.setattr(args, "lazy_custom_nodes", False)
    monkeypatch.setattr(args, "temp_directory", None)
    threshold = gc.get_threshold()
    loop = asyncio.new_event_loop()
    try:
        gc.set_threshold(100_000, 20, 1_000)
        with pytest.raises(Loaded):
            main.start_comfyui(loop)
        assert seen[0][0] > 100_000
        assert seen[0][1] == main.gc_threshold == threshold
    finally:
        gc.set_threshold(*threshold)
        gc.unfreeze()
        loop.close()


def test_scipy_signal_and_stats_load_on_first_use():
    code = """
import sys
sys.argv = ["x", "--cpu"]
import comfy.options
comfy.options.enable_args_parsing()
import comfy.audio, comfy.samplers, comfy_extras.nodes_sam3d_body as body, comfy_extras.nodes_wandancer, numpy, torch
loaded = {'scipy.signal', 'scipy.stats'} & set(sys.modules)
sampling = type("Sampling", (), {"sigmas": torch.arange(1000.0)})
assert comfy.samplers.beta_scheduler(sampling, 4).tolist() == [999.0, 823.0, 500.0, 176.0, 0.0]
assert numpy.allclose(body._smoothing_kernel("savgol", 5), [-3 / 35, 12 / 35, 17 / 35, 12 / 35, -3 / 35])
assert not loaded, loaded
"""
    subprocess.run([sys.executable, "-c", code], check=True, cwd=os.path.dirname(main.__file__))


def test_tekken_vocabulary_keeps_special_tokens_apart():
    def encode(token):
        return base64.b64encode(token).decode()

    tokens = [b"a", b"b", b" ", b"\xc3", b"\xa9", b"ab", b" ab", b"\xc3\xa9", b"[BYTES]"]
    tokenizer = bpe_tokenizer.from_tekken_json(json.dumps({
        "config": {"default_vocab_size": 100, "default_num_special_tokens": 3},
        "vocab": [{"rank": i, "token_bytes": encode(token)} for i, token in enumerate(tokens)],
        "special_tokens": [{"rank": 0, "token_str": "<s>"}, {"rank": 1, "token_str": "ab"}, {"rank": 2, "token_bytes": encode(b"[BYTES]")}],
    }))
    assert tokenizer.get_vocab() == {
        "<s>": 0, "ab": 8, "[BYTES]": 11, "a": 3, "b": 4, "\u0120": 5, "\u00c3": 6, "\u00a9": 7, "\u0120ab": 9, "\u00c3\u00a9": 10,
    }
    assert tokenizer("<s>b ab\u00e9[BYTES]")["input_ids"] == [0, 4, 5, 8, 10, 11]


@pytest.mark.parametrize("tokenizer_class", [gemma4._Gemma4Tokenizer, gpt_oss._GptOssRawTokenizer, muse_glimmer._MuseTokenizer])
def test_embedded_tokenizer_is_read_without_a_python_list(monkeypatch, tokenizer_class):
    data = json.dumps({
        "version": "1.0", "added_tokens": [], "normalizer": None, "pre_tokenizer": None, "post_processor": None, "decoder": None,
        "model": {"type": "BPE", "vocab": {"a": 0, "\u732b": 1}, "merges": []},
    }, ensure_ascii=False).encode()
    monkeypatch.setattr(torch.Tensor, "tolist", None)
    tokenizer = tokenizer_class.from_pretrained(torch.frombuffer(bytearray(data), dtype=torch.uint8))
    assert tokenizer("a\u732b")["input_ids"] == [0, 1]


def test_waiting_progress_states_are_sent_once_with_the_newest_state():
    async def go():
        prompt_server = server.PromptServer(asyncio.get_running_loop(), NoAssets(args))
        prompt_server.workflow_metadata = {"p1": {"workflow_id": "w"}}
        sent = []

        async def send(event, data, sid=None):
            sent.append((event, data, sid))

        prompt_server.send = send
        registries = {}
        for prompt_id in ("p1", "p2"):
            registry = registries[prompt_id] = ProgressRegistry(prompt_id, DynamicPrompt({"1": {}, "2": {}}), "client")
            handler = WebUIProgressHandler(prompt_server)
            handler.set_registry(registry)
            registry.register_handler(handler)

        publish = asyncio.create_task(prompt_server.publish_loop())
        registries["p1"].start_progress("1")
        registries["p2"].start_progress("1")
        registries["p1"].update_progress("1", 3, 20)
        prompt_server.send_sync("executing", {"node": "2", "prompt_id": "p1"}, "client")
        registries["p1"].finish_progress("1")
        registries["p1"].start_progress("2")
        await asyncio.sleep(0.05)
        first, sent[:] = sent[:], []
        registries["p1"].update_progress("2", 1, 2)
        await asyncio.sleep(0.05)
        publish.cancel()
        return first, sent

    def state(prompt_id, node_id, value, maximum, name):
        return {"value": value, "max": maximum, "state": name, "node_id": node_id, "prompt_id": prompt_id,
                "display_node_id": node_id, "parent_node_id": None, "real_node_id": node_id}

    first, second = asyncio.run(go())
    done = state("p1", "1", 20, 20, "finished")
    assert first == [
        ("progress_state", {"workflow_id": "w", "prompt_id": "p1", "nodes": {"1": done, "2": state("p1", "2", 0, 1, "running")}}, "client"),
        ("progress_state", {"prompt_id": "p2", "nodes": {"1": state("p2", "1", 0, 1, "running")}}, "client"),
        ("executing", {"workflow_id": "w", "node": "2", "prompt_id": "p1"}, "client"),
    ]
    assert second == [("progress_state", {"workflow_id": "w", "prompt_id": "p1", "nodes": {"1": done, "2": state("p1", "2", 1, 2, "running")}}, "client")]


def get(path):
    """The response of the real server app to a GET request."""
    async def go():
        prompt_server = server.PromptServer(asyncio.get_running_loop(), NoAssets(args))
        prompt_server.app.add_routes(prompt_server.routes)
        async with TestClient(TestServer(prompt_server.app)) as client:
            response = await client.get(path)
            return response.status, await response.read()
    return asyncio.run(go())


@pytest.mark.parametrize("mode", ["RGB", "RGBA"])
def test_view_rgb_channel_is_encoded_fast_and_lossless(tmp_path, monkeypatch, mode):
    monkeypatch.setattr(folder_paths, "get_directory_by_type", lambda name: str(tmp_path))
    image = Image.effect_noise((64, 48), 40).convert(mode)
    image.save(tmp_path / "photo.png")
    levels = []
    save = Image.Image.save
    monkeypatch.setattr(Image.Image, "save", lambda self, *args, **kwargs: (levels.append(kwargs.get("compress_level")), save(self, *args, **kwargs)))
    status, body = get("/view?filename=photo.png&type=input&channel=rgb")
    assert status == 200 and levels == [1]
    assert Image.open(BytesIO(body)).tobytes() == image.convert("RGB").tobytes()


@pytest.mark.parametrize("content,expected", [
    (b"", (404, b"")),
    (struct.pack("<Q", 50) + b'{"__metadata__": {"a"', (404, b"")),
    (struct.pack("<Q", 28) + b'{"__metadata__": {"a": "b"}}', (200, b'{"a": "b"}')),
])
def test_view_metadata_of_a_broken_file_is_not_found(tmp_path, monkeypatch, content, expected):
    (tmp_path / "x.safetensors").write_bytes(content)
    monkeypatch.setitem(folder_paths.folder_names_and_paths, "loras", ([str(tmp_path)], {".safetensors"}))
    assert get("/view_metadata/loras?filename=x.safetensors") == expected


def test_hook_that_patches_every_weight_works_again_from_the_cache():
    patcher = comfy.model_patcher.ModelPatcher(torch.nn.Linear(4, 4, bias=False), CPU, CPU)
    before = patcher.model.weight.detach().clone()
    hook = comfy.hooks.WeightHook()
    hook.need_weight_init = False
    group = comfy.hooks.HookGroup()
    group.add(hook)
    patcher.add_hook_patches(hook, {"weight": ("diff", (torch.ones(4, 4),))})
    patcher.register_all_hook_patches(group, comfy.hooks.create_target_dict(comfy.hooks.EnumWeightTarget.Model))
    for _ in range(3):
        patcher.patch_hooks(group)
        torch.testing.assert_close(patcher.model.weight.detach(), before + 1)
        patcher.patch_hooks(None)
        torch.testing.assert_close(patcher.model.weight.detach(), before)


@pytest.mark.parametrize("dynamic", [False, True])
def test_saving_does_not_patch_loaded_weights_twice(monkeypatch, dynamic):
    """The loader patches small layers (dynamic VRAM) and layers with a resizing LoRA in place."""
    cls = comfy.model_patcher.ModelPatcher
    if dynamic:
        cls = comfy.model_patcher.ModelPatcherDynamic
        monkeypatch.setattr(cls, "__new__", staticmethod(lambda cls, *args, **kwargs: object.__new__(cls)))
        monkeypatch.setattr(cls, "__del__", lambda self: None)
        monkeypatch.setattr(comfy.model_patcher.comfy_aimdo.host_buffer, "HostBuffer", MagicMock())
    model = torch.nn.Module()
    for name in ("small", "resized"):
        layer = comfy.ops.disable_weight_init.Linear(4, 4, bias=False)
        layer.weight = torch.nn.Parameter(torch.ones(4, 4), requires_grad=False)
        setattr(model, name, layer)
    patcher = cls(model, CPU, CPU)
    patcher.add_patches({
        "small.weight": ("diff", (torch.full((4, 4), 2.0),)),
        "resized.weight": ("diff", (torch.full((4, 6), 2.0), {"pad_weight": True})),
    })
    if dynamic:
        patcher.partially_load(CPU)
    else:
        patcher.partially_load(CPU, 1)
    saved = {k: v.to("cpu") for k, v in patcher.model_state_dict_for_saving().items()}
    assert torch.equal(saved["small.weight"], torch.full((4, 4), 3.0))
    assert torch.equal(saved["resized.weight"], torch.nn.functional.pad(torch.ones(4, 4), (0, 2)) + 2)


def test_save_vae_keeps_the_metadata_the_vae_was_detected_with(monkeypatch, tmp_path):
    monkeypatch.setattr(folder_paths, "get_output_directory", lambda: str(tmp_path))
    config = {"params": {"embed_dim": 4, "ddconfig": {"double_z": True, "z_channels": 4, "resolution": 8, "in_channels": 3, "out_ch": 3, "ch": 32,
                                                      "ch_mult": [1], "num_res_blocks": 1, "attn_resolutions": [], "dropout": 0.0}}}

    def save(metadata):
        vae = comfy.sd.VAE(sd={}, config=config, dtype=torch.float32, metadata=metadata)
        VAESave().save(vae.clone(), str(len(list(tmp_path.iterdir()))), prompt={"new": 1})
        return comfy.utils.load_torch_file(str(max(tmp_path.iterdir())), return_metadata=True)[1]

    assert save({"config": "{}", "prompt": "old", "tae_latent_channels": 128}) == {"config": "{}", "prompt": '{"new": 1}'}
    assert save(None) == {"prompt": '{"new": 1}'}


@pytest.mark.parametrize("node,names,strengths", [
    (nodes_attention_multiply.UNetSelfAttentionMultiply, ("attn1.to_q", "attn1.to_k", "attn1.to_v", "attn1.to_out.0"), (2.0, 3.0, 4.0, 5.0)),
    (nodes_attention_multiply.CLIPAttentionMultiply, ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.out_proj"), (2.0, 3.0, 4.0, 5.0)),
    (nodes_attention_multiply.UNetTemporalAttentionMultiply,
     ("attn1.to_out.0", "a.time_stack.attn1.to_out.0", "attn2.to_out.0", "a.time_stack.attn2.to_out.0"), (2.0, 3.0, 4.0, 5.0)),
])
def test_attention_multiply_adds_the_patches_of_a_strength_at_once(monkeypatch, node, names, strengths):
    model = torch.nn.Module()
    for name in (*names, "attn1.norm", "other.0"):
        for block in ("x", "y"):
            parent = model
            *path, last = [block, *name.split(".")]
            for part in path:
                if not hasattr(parent, part):
                    parent.add_module(part, torch.nn.Module())
                parent = getattr(parent, part)
            parent.add_module(last, torch.nn.Linear(2, 2))
    patcher = comfy.model_patcher.ModelPatcher(model, CPU, CPU)
    calls = []
    add_patches = comfy.model_patcher.ModelPatcher.add_patches
    monkeypatch.setattr(comfy.model_patcher.ModelPatcher, "add_patches", lambda *args: (calls.append(1), add_patches(*args))[1])
    if node is nodes_attention_multiply.CLIPAttentionMultiply:
        clip = SimpleNamespace(patcher=patcher, clone=lambda: clip, add_patches=patcher.add_patches)
        node.execute(clip, *strengths)
    else:
        patcher = node.execute(patcher, *strengths)[0]
    assert {key: [patch[:3] for patch in patches] for key, patches in patcher.patches.items()} == {
        f"{block}.{name}.{kind}": [(0.0, (None,), strength)]
        for name, strength in zip(names, strengths) for block in ("x", "y") for kind in ("weight", "bias")
    }
    assert len(calls) == 4
