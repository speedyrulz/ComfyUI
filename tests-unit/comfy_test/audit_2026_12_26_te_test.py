
import pytest
import torch

from comfy.cli_args import args as cli_args

if not torch.cuda.is_available():
    cli_args.cpu = True

import comfy.model_management  # noqa: E402
import comfy.model_state  # noqa: E402
import comfy.ops  # noqa: E402
import comfy.text_encoders.qwen35 as qwen35  # noqa: E402


def _randomize(model, scale=0.3):
    torch.manual_seed(0)
    model.requires_grad_(False)
    for name, p in model.named_parameters():
        p.data = torch.randn_like(p) * (0.05 if "norm" in name else scale)
    return model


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
