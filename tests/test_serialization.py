"""Unit tests for algorithm-aware tokenizer serialization."""

from __future__ import annotations

import json

import pytest

from nextoken.algorithms import (
    BPETokenizer,
    ByteLevelBPETokenizer,
    CharacterTokenizer,
    UnigramTokenizer,
    WordPieceTokenizer,
    WordTokenizer,
)
from nextoken.serialization import load_tokenizer, save_tokenizer

CORPUS = [
    "Hello world! Hello NexToken.",
    "Multilingual café, Ωmega, 日本語, 🚀.",
    "Line 1\nLine 2\tindented  spaced.",
] * 5


@pytest.mark.parametrize(
    "algorithm",
    ["character", "word", "bpe", "byte_bpe", "wordpiece", "unigram"],
)
def test_save_and_load_round_trip(tmp_path, algorithm: str) -> None:
    if algorithm == "character":
        tok = CharacterTokenizer().train(CORPUS)
    elif algorithm == "word":
        tok = WordTokenizer().train(CORPUS)
    elif algorithm == "bpe":
        tok = BPETokenizer(vocab_size=200, min_pair_frequency=2).train(CORPUS)
    elif algorithm == "byte_bpe":
        tok = ByteLevelBPETokenizer(vocab_size=320, min_pair_frequency=2).train(CORPUS)
    elif algorithm == "wordpiece":
        tok = WordPieceTokenizer(vocab_size=200, min_pair_frequency=2).train(CORPUS)
    else:
        tok = UnigramTokenizer(vocab_size=200, seed_vocab_size=400).train(CORPUS)

    model_dir = tmp_path / f"model_{algorithm}"
    save_tokenizer(tok, model_dir, extra_metadata={"experiment": "unit_test"})

    assert (model_dir / "tokenizer.json").exists()
    assert (model_dir / "vocabulary.json").exists()
    assert (model_dir / "config.json").exists()
    assert (model_dir / "metadata.json").exists()

    if algorithm in {"bpe", "byte_bpe"}:
        assert (model_dir / "merges.txt").exists()
    else:
        assert not (model_dir / "merges.txt").exists()
    if algorithm == "unigram":
        assert (model_dir / "unigram_scores.json").exists()
    else:
        assert not (model_dir / "unigram_scores.json").exists()

    loaded = load_tokenizer(model_dir)
    assert loaded.algorithm_name == tok.algorithm_name
    assert loaded.vocab == tok.vocab
    assert loaded.is_trained is True

    for sample in CORPUS[:3]:
        assert loaded.encode(sample) == tok.encode(sample)
        assert loaded.decode(loaded.encode(sample)) == sample

    meta = json.loads((model_dir / "metadata.json").read_text(encoding="utf-8"))
    assert meta["extra"] == {"experiment": "unit_test"}


def test_load_missing_manifest_raises(tmp_path) -> None:
    with pytest.raises(FileNotFoundError):
        load_tokenizer(tmp_path / "nonexistent")
