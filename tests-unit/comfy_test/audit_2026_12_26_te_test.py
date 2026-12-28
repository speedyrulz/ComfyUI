import ctypes
import os
import sys
from types import SimpleNamespace

import comfy_aimdo.host_buffer
import pytest
import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace

from comfy.cli_args import args as cli_args

if not torch.cuda.is_available():
    cli_args.cpu = True

import comfy.memory_management  # noqa: E402
import comfy.model_management  # noqa: E402
import comfy.model_patcher  # noqa: E402
import comfy.model_state  # noqa: E402
import comfy.ops  # noqa: E402
import comfy.sd  # noqa: E402
import comfy.sd1_clip  # noqa: E402
import comfy.sdxl_clip  # noqa: E402
import comfy.text_encoders.flux as flux  # noqa: E402
import comfy.text_encoders.gemma4 as gemma4  # noqa: E402
import comfy.text_encoders.llama as llama  # noqa: E402
import comfy.text_encoders.lt as lt  # noqa: E402
import comfy.text_encoders.qwen35 as qwen35  # noqa: E402
import comfy.text_encoders.qwen3vl as qwen3vl  # noqa: E402
from comfy.text_encoders.sam3_clip import SAM3TokenizerWrapper  # noqa: E402
from comfy.text_encoders.z_image import ZImageTokenizer  # noqa: E402
from comfy_extras.nodes_textgen import TextGenerateV2  # noqa: E402

GREEDY = dict(do_sample=False, temperature=1.0, top_k=0, top_p=1.0, min_p=0.0, repetition_penalty=1.0, seed=0)


def _randomize(model, scale=0.3):
    torch.manual_seed(0)
    model.requires_grad_(False)
    for name, p in model.named_parameters():
        p.data = torch.randn_like(p) * (0.05 if "norm" in name else scale)
    return model


def _ids(tokens):
    return [t[0] for t in next(iter(tokens.values()))[0]]


def _qwen35(monkeypatch, layers=4):
    monkeypatch.setitem(qwen35.QWEN35_MODELS, "tiny", dict(vision=dict(hidden_size=32, num_heads=2, intermediate_size=64, depth=1)))
    model_class = type("Tiny", (qwen35.Qwen35,), {"model_type": "tiny"})
    config = dict(vocab_size=97, hidden_size=64, intermediate_size=128, num_hidden_layers=layers, layer_types=qwen35._qwen35_layer_types(layers),
                  num_attention_heads=2, num_key_value_heads=1, head_dim=64, linear_num_key_heads=2, linear_num_value_heads=2,
                  linear_key_head_dim=16, linear_value_head_dim=16, mtp=True, lm_head=True, stop_tokens=[])
    return _randomize(model_class(config, torch.float32, "cpu", comfy.ops.manual_cast))


def _qwen35_turn(model, embeds, length, mtp, state):
    comfy.model_management.register_ephemeral_model(state)
    position_ids = None
    if "pending" in state.metadata:
        embeds = model.model.embed_tokens(torch.tensor([state.metadata["pending"]]))
        position_ids = torch.tensor([[state.metadata["position"]]])
    ids = model.generate(embeds.clone(), do_sample=False, max_length=length, mtp=mtp, model_state=state, position_ids=position_ids)
    return ids, state.copy()


@pytest.mark.parametrize("modes", [(False, True, False), (True, False, "3"), ("tree2s2", False, False)])
def test_saved_chat_continues_when_the_mtp_mode_changes(monkeypatch, modes):
    monkeypatch.setattr(comfy.model_management, "EPHEMERAL_MODELS", [])
    model = _qwen35(monkeypatch)
    embeds = torch.randn(1, 5, 64)
    expected, _ = _qwen35_turn(model, embeds, 21, False, comfy.model_state.ModelState())
    ids, state = [], comfy.model_state.ModelState()
    for mtp in modes:
        turn, state = _qwen35_turn(model, embeds, 7, mtp, state)
        ids += turn
    assert ids == expected


def test_saved_chat_of_a_model_with_other_layers_is_refused(monkeypatch):
    monkeypatch.setattr(comfy.model_management, "EPHEMERAL_MODELS", [])
    small, large = _qwen35(monkeypatch), _qwen35(monkeypatch, layers=8)
    for first, second in ((small, large), (large, small)):
        _, state = _qwen35_turn(first, torch.randn(1, 5, 64), 3, False, comfy.model_state.ModelState())
        with pytest.raises(ValueError, match="layer caches"):
            _qwen35_turn(second, None, 3, False, state)


@pytest.mark.skipif(os.name != "nt" and sys.platform != "linux", reason="anonymous files require Linux or Windows")
def test_dynamic_vram_state_tolerates_an_optional_tensor(monkeypatch):
    # dynamic VRAM keeps the state in a file; aimdo's file writes and the patcher that streams it to the GPU are replaced here
    def write_host_to_file(file, offset, size, pointer):
        file.seek(offset)
        file.write(ctypes.string_at(pointer, size))
    cpu = torch.device("cpu")
    monkeypatch.setattr(comfy_aimdo.host_buffer, "write_host_to_file", write_host_to_file)
    monkeypatch.setattr(comfy.memory_management, "aimdo_enabled", True)
    monkeypatch.setattr(comfy.model_management, "is_device_cpu", lambda device: False)
    monkeypatch.setattr(comfy.model_management, "load_models_gpu", lambda models, **kwargs: None)
    monkeypatch.setattr(comfy.model_patcher, "ModelPatcherDynamic", lambda model, *devices, **kwargs: comfy.model_patcher.ModelPatcher(model, *devices))

    def cache_model(names):
        model = torch.nn.Module()
        for name in names:
            model.register_buffer(name, torch.empty(2, 3, device="meta"))
        return model
    saved = {"body": torch.arange(6.0).reshape(2, 3)}
    draft = {"draft": torch.ones(2, 3)}
    for tensors, names in (({**saved, **draft}, ["body"]), (saved, ["body", "draft"])):
        model = comfy.model_state.ModelState(dict(tensors)).load(cache_model(names), cpu)
        for name, value in model.state_dict().items():
            restored = torch.empty(2, 3)
            assert comfy.memory_management.read_tensor_file_slice_into(value, restored)
            assert torch.equal(restored, tensors.get(name, torch.zeros(2, 3)))


class _WordTokenizer:
    """Stands in for the Gemma 3 sentencepiece model: <bos>, then one token per word."""
    @classmethod
    def from_pretrained(cls, model, **kwargs):
        return cls()

    def __call__(self, text):
        return {"input_ids": [2] + [10 + len(word) for word in text.split()]}

    def get_vocab(self):
        return {}


def _gemma4_json():
    tokenizer = Tokenizer(WordLevel({"<pad>": 0, "<eos>": 1, "<bos>": 2, "<unk>": 3}, unk_token="<unk>"))
    tokenizer.pre_tokenizer = Whitespace()
    return torch.frombuffer(bytearray(tokenizer.to_str().encode()), dtype=torch.uint8)


@pytest.mark.parametrize("encoder", ["gemma3", "gemma4"])
def test_ltx_text_generation_does_not_pad_the_prompt(monkeypatch, encoder):
    if encoder == "gemma3":
        monkeypatch.setattr(lt, "SPieceTokenizer", _WordTokenizer)
        tokenizer = lt.LTXAVGemmaTokenizer()
    else:
        tokenizer = lt.ltxav_gemma4_tokenizer(gemma4.Gemma4_12B.tokenizer)(tokenizer_data={"tokenizer_json": _gemma4_json()})
    generation = _ids(tokenizer.tokenize_with_weights("a red cat", skip_template=False, min_length=1))
    assert generation[0] == 2 and 0 not in generation
    conditioning = _ids(tokenizer.tokenize_with_weights("a red cat"))
    assert len(conditioning) == 1024 and conditioning[-4] == 2 and conditioning.count(0) == 1020


def test_flux3_pads_conditioning_but_not_text_generation():
    tokenizer, plain = flux.Flux3Tokenizer(), qwen3vl.tokenizer("qwen3vl_4b")()
    expected = _ids(plain.tokenize_with_weights("a red cat"))
    assert _ids(tokenizer.tokenize_with_weights("a red cat", min_length=1)) == expected
    assert _ids(tokenizer.tokenize_with_weights("a red cat")) == expected + [151643] * (80 - len(expected))


def test_flux3_text_generation_places_images_like_qwen3vl(monkeypatch):
    monkeypatch.setitem(qwen3vl.QWEN3VL_VISION, "qwen3vl_4b", dict(hidden_size=32, intermediate_size=64, depth=3, deepstack_visual_indexes=[0, 1, 2]))
    monkeypatch.setitem(qwen3vl.QWEN3VL_VISION_COMMON, "num_heads", 2)
    config = dict(vocab_size=64, hidden_size=64, intermediate_size=96, num_hidden_layers=3, num_attention_heads=4, num_key_value_heads=2)
    options = {"model_name": "tiny", "tiny_model_config": config}
    model = _randomize(flux.Flux3Qwen3VLModel(dtype=torch.float32, model_options=options))
    reference = qwen3vl.Qwen3VLClipModel(dtype=torch.float32, model_options=options, model_type="qwen3vl_4b")
    reference.load_state_dict(model.state_dict())
    image = {"type": "image", "data": torch.rand(1, 64, 96, 3)}
    tokens = [[(t, 1.0) for t in (5, 6, image, 7, 8)]]
    outputs = []
    for clip in (model, reference):
        clip.set_clip_options({"execution_device": torch.device("cpu")})
        outputs.append(clip.generate(tokens, max_length=8, **GREEDY))
    assert outputs[0] == outputs[1]


@pytest.mark.parametrize("tokenizer_class", [ZImageTokenizer, flux.KleinTokenizer])
def test_skip_template_sends_the_prompt_as_written(tokenizer_class):
    tokenizer = tokenizer_class()
    prompt = "<|im_start|>system\nAnswer {briefly}.<|im_end|>\n<|im_start|>user\nCapital of France?<|im_end|>\n<|im_start|>assistant\n"
    ids = _ids(tokenizer.tokenize_with_weights(prompt, min_length=1, skip_template=True, thinking=False, system_prompt=""))
    assert tokenizer.decode(ids, skip_special_tokens=False) == prompt
    ids = _ids(tokenizer.tokenize_with_weights("hi", min_length=1))
    assert tokenizer.decode(ids, skip_special_tokens=False) == tokenizer.llama_template.format("hi")


def test_text_encoders_without_a_language_model_head_say_so():
    tokens = [[(1, 1.0)]]
    small = dict(vocab_size=8, hidden_size=16, intermediate_size=16, num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1)
    sdxl = SimpleNamespace(cond_stage_model=comfy.sdxl_clip.SDXLClipModel(device="meta"))
    clip_l = comfy.sd1_clip.SDClipModel(device="meta")
    qwen25_vl = llama.Qwen25_7BVLI(small, torch.float32, "meta", comfy.ops.manual_cast)
    for generate in (lambda: comfy.sd.CLIP.generate(sdxl, {"l": tokens, "g": tokens}), lambda: clip_l.generate(tokens, max_length=1, **GREEDY),
                     lambda: qwen25_vl.generate(torch.zeros(1, 1, 16), max_length=1)):
        with pytest.raises(ValueError, match="cannot generate text"):
            generate()


@pytest.mark.parametrize("metadata", [{}, {"length": 4}])
@pytest.mark.parametrize("keeps_state", [False, True])
def test_generate_text_warns_when_the_model_state_is_ignored(monkeypatch, caplog, keeps_state, metadata):
    def generate(tokens, state, **kwargs):
        if keeps_state:
            state.metadata["length"] = state.metadata.get("length", 0) + 1
        return [7]
    monkeypatch.setattr(comfy.model_management, "EPHEMERAL_MODELS", [])
    clip = SimpleNamespace(tokenize=lambda prompt, **kwargs: {"text": [[(1, 1.0)]]}, generate=generate, decode=lambda ids: "answer")
    TextGenerateV2.execute(clip, "hi", 8, {"sampling_mode": "off"}, model_state=comfy.model_state.ModelState(metadata=metadata))
    assert ("model_state is ignored" in caplog.text) == (not keeps_state)
    caplog.clear()
    TextGenerateV2.execute(clip, "hi", 8, {"sampling_mode": "off"})
    assert not caplog.records


def test_sam3_single_prompt_drops_the_detection_suffix():
    tokenizer = SAM3TokenizerWrapper()
    expected = tokenizer.tokenize_with_weights("person")
    assert _ids(expected)[:3] == [49406, 2533, 49407]
    for prompt in ("person:1", "(person:1.2)", "person: 1, "):
        assert tokenizer.tokenize_with_weights(prompt) == expected
    assert _ids(tokenizer.tokenize_with_weights("person:2")) == _ids(expected)
    # without a suffix the conditioning stays as it was
    for prompt, ids in (("(person)", [263, 2533, 264]), ("person,", [2533, 267])):
        assert _ids(tokenizer.tokenize_with_weights(prompt))[:len(ids) + 2] == [49406, *ids, 49407]
