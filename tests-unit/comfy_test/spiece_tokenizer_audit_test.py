import io
import random

import pytest
import sentencepiece
import torch

from comfy.cli_args import args as cli_args

if not torch.cuda.is_available():
    cli_args.cpu = True

from comfy.text_encoders.lumina2 import Gemma3_4BTokenizer  # noqa: E402
from comfy.text_encoders.spiece_tokenizer import SPieceTokenizer  # noqa: E402

END_OF_TURN = 106
TEXT = "<start_of_turn>user\nhello world<end_of_turn>\n"


def _build_model():
    words = "the a cat dog runs fast system you are helpful assistant user model hello world red blue".split()
    rng = random.Random(0)
    corpus = [" ".join(rng.choices(words, k=8)) for _ in range(3000)]
    model = io.BytesIO()
    sentencepiece.SentencePieceTrainer.train(
        sentence_iterator=iter(corpus), model_writer=model, vocab_size=400, model_type="bpe",
        pad_id=0, unk_id=3, bos_id=2, eos_id=1, user_defined_symbols=["<start_of_turn>"],
        hard_vocab_limit=False, add_dummy_prefix=False, remove_extra_whitespaces=False,
        normalization_rule_name="identity")
    return model.getvalue()


@pytest.fixture(scope="module")
def model_bytes():
    return _build_model()


@pytest.fixture(scope="module")
def processor(model_bytes):
    return sentencepiece.SentencePieceProcessor(model_proto=model_bytes)


def _body(processor):
    enc = lambda s: processor.encode(s, add_bos=False, add_eos=False)  # noqa: E731
    return enc("<start_of_turn>user\nhello world") + [END_OF_TURN] + enc("\n")


def _wrapper(model_bytes, add_bos, add_eos):
    return SPieceTokenizer(model_bytes, add_bos=add_bos, add_eos=add_eos, special_tokens={"<end_of_turn>": END_OF_TURN})


def test_special_token_branch_adds_bos(model_bytes, processor):
    ids = _wrapper(model_bytes, True, False)(TEXT)["input_ids"]
    assert ids == [processor.bos_id()] + _body(processor)


def test_special_token_branch_adds_bos_and_eos(model_bytes, processor):
    ids = _wrapper(model_bytes, True, True)(TEXT)["input_ids"]
    assert ids == [processor.bos_id()] + _body(processor) + [processor.eos_id()]


def test_special_token_branch_without_framing(model_bytes, processor):
    ids = _wrapper(model_bytes, False, False)(TEXT)["input_ids"]
    assert ids == _body(processor)


def test_plain_string_uses_encode(model_bytes, processor):
    ids = _wrapper(model_bytes, True, False)("hello world")["input_ids"]
    assert ids == processor.encode("hello world", add_bos=True, add_eos=False)


def test_gemma3_tokenizer_keeps_first_token(model_bytes, processor):
    tokenizer = Gemma3_4BTokenizer(tokenizer_data={"spiece_model": model_bytes})
    ids = [t[0] for t in tokenizer.tokenize_with_weights(TEXT)[0]]
    assert ids == [processor.bos_id()] + _body(processor)
