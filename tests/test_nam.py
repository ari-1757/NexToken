"""Unit tests for NexToken Adaptive Merge (NAM)."""

from __future__ import annotations

import pytest

from nextoken.algorithms import ByteLevelBPETokenizer, NAMTokenizer
from nextoken.serialization import load_tokenizer, save_tokenizer

CORPUS = [
    "Tokenization converts raw text into compact subword sequences.",
    "Adaptive merging balances frequency, dispersion, cohesion, and penalties.",
    "Code: def foo_bar(x=123): return x + 456  # test!",
    "Unicode: café naïve Ωmega 日本語 한국어 🚀✨.",
    "RepeatedSpamWord12345RepeatedSpamWord12345 " * 5,
] * 8


def test_nam_freq_only_matches_byte_bpe_exact() -> None:
    byte_bpe = ByteLevelBPETokenizer(vocab_size=360, min_pair_frequency=2).train(CORPUS)
    nam_freq = NAMTokenizer(
        vocab_size=360,
        min_pair_frequency=2,
        alpha=1.0,
        beta=0.0,
        gamma=0.0,
        delta=0.0,
        freq_scale="linear",
    ).train(CORPUS)

    assert nam_freq.merges == byte_bpe.merges
    for text in CORPUS[:4]:
        assert nam_freq.encode(text) == byte_bpe.encode(text)
        assert nam_freq.decode(nam_freq.encode(text)) == text


def test_nam_zero_unk_and_round_trip_on_unseen_unicode() -> None:
    tok = NAMTokenizer(vocab_size=360, min_pair_frequency=2).train(
        ["Simple ASCII training corpus for testing."] * 15
    )
    unseen = [
        "Emoji: 🚀🔥✨",
        "CJK/Arabic/Hindi: 日本語 العربية हिन्दी",
        "Symbols: ∀x∈ℝ, €120, ₹999\t\n\x00",
    ]
    for text in unseen:
        ids = tok.encode(text)
        assert tok.vocab.unk_id not in ids
        assert tok.decode(ids) == text


def test_nam_multifactor_changes_merges_and_saves_round_trip(tmp_path) -> None:
    base = ByteLevelBPETokenizer(vocab_size=340, min_pair_frequency=2).train(CORPUS)
    nam = NAMTokenizer(
        vocab_size=340,
        min_pair_frequency=2,
        alpha=0.45,
        beta=0.25,
        gamma=0.20,
        delta=0.10,
        max_merged_bytes=10,
    ).train(CORPUS)

    assert nam.is_trained
    assert nam.merges != base.merges
    assert "mean_merge_score" in nam.training_metadata

    model_dir = tmp_path / "nam_model"
    save_tokenizer(nam, model_dir)
    loaded = load_tokenizer(model_dir)
    assert isinstance(loaded, NAMTokenizer)
    assert loaded.alpha == pytest.approx(0.45)
    assert loaded.beta == pytest.approx(0.25)
    assert loaded.gamma == pytest.approx(0.20)
    assert loaded.delta == pytest.approx(0.10)
    assert loaded.max_merged_bytes == 10
    assert loaded.encode(CORPUS[0]) == nam.encode(CORPUS[0])
    assert loaded.decode(loaded.encode(CORPUS[0])) == CORPUS[0]


def test_nam_invalid_params_raise() -> None:
    with pytest.raises(ValueError, match="candidate_pool_size"):
        NAMTokenizer(candidate_pool_size=0)
    with pytest.raises(ValueError, match="max_merged_bytes"):
        NAMTokenizer(max_merged_bytes=1)
    with pytest.raises(ValueError, match="freq_scale"):
        NAMTokenizer(freq_scale="exp")
