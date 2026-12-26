
import pytest
import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace

from comfy.cli_args import args as cli_args

if not torch.cuda.is_available():
    cli_args.cpu = True

import comfy.model_management  # noqa: E402
import comfy.model_state  # noqa: E402
import comfy.ops  # noqa: E402
import comfy.text_encoders.gemma4 as gemma4  # noqa: E402
import comfy.text_encoders.lt as lt  # noqa: E402
import comfy.text_encoders.qwen35 as qwen35  # noqa: E402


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
