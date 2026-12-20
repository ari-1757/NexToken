"""Unit tests for nextoken.vocabulary."""

from __future__ import annotations

import pytest

from nextoken.vocabulary import (
    DEFAULT_BOS,
    DEFAULT_EOS,
    DEFAULT_MASK,
    DEFAULT_PAD,
    DEFAULT_UNK,
    SpecialTokens,
    Vocabulary,
    VocabularyBuilder,
    compute_vocabulary_stats,
)


def test_special_tokens_registered_first() -> None:
    vocab = Vocabulary()
    assert vocab.tokens == [DEFAULT_UNK, DEFAULT_PAD, DEFAULT_BOS, DEFAULT_EOS, DEFAULT_MASK]
    assert vocab.unk_id == 0
    assert vocab.pad_id == 1
    assert vocab.bos_id == 2
    assert vocab.eos_id == 3
    assert vocab.mask_id == 4
    assert len(vocab) == 5


def test_add_lookup_and_unknown_fallback() -> None:
    vocab = Vocabulary()
    idx_hello = vocab.add_token("hello", frequency=10)
    idx_hello_again = vocab.add_token("hello", frequency=12)
    assert idx_hello == idx_hello_again == 5
    assert vocab.frequency("hello") == 12
    assert vocab.id_to_token(idx_hello) == "hello"
    assert vocab.token_to_id("never_seen") == vocab.unk_id
    assert "hello" in vocab
    assert not vocab.has_token("never_seen")

    with pytest.raises(IndexError):
        vocab.id_to_token(999)


def test_vocabulary_builder_orders_and_limits() -> None:
    builder = VocabularyBuilder(max_size=7, min_frequency=2)
    vocab = builder.build_from_counts({"b": 5, "a": 5, "c": 1, "d": 3, DEFAULT_UNK: 999})
    # 5 specials + 2 remaining slots -> highest freq with lex tie-break ("a", "b")
    assert len(vocab) == 7
    assert vocab.tokens[5:] == ["a", "b"]
    assert not vocab.has_token("c")
    assert not vocab.has_token("d")


def test_vocabulary_persistence_round_trip(tmp_path) -> None:
    custom = SpecialTokens(unk="<unk>", pad="<pad>", bos="<s>", eos="</s>", mask="<mask>")
    vocab = Vocabulary(special_tokens=custom)
    vocab.add_token("café", frequency=4)
    vocab.add_token(" 🚀", frequency=2)

    path = tmp_path / "vocab.json"
    vocab.save(path)
    loaded = Vocabulary.load(path)
    assert loaded == vocab
    assert loaded.frequencies == {"café": 4, " 🚀": 2}


def test_vocabulary_stats() -> None:
    empty_stats = compute_vocabulary_stats(Vocabulary())
    assert empty_stats.size == 5
    assert empty_stats.regular_count == 0

    vocab = Vocabulary(["a", "abc", "abcde"])
    stats = compute_vocabulary_stats(vocab)
    assert stats.size == 8
    assert stats.special_count == 5
    assert stats.regular_count == 3
    assert stats.token_len_min == 1
    assert stats.token_len_max == 5
    assert stats.token_len_median == 3.0
