"""Unit tests for WordPiece and Unigram subword tokenizers."""

from __future__ import annotations

import pytest

from nextoken.algorithms import CharacterTokenizer, UnigramTokenizer, WordPieceTokenizer

SAMPLE_CORPUS = [
    "Tokenization converts raw text into compact subword sequences.",
    "Tokenizers compare WordPiece, Unigram, and BPE algorithms cleanly.",
    "Whitespace:\ttabs,  double spaces,\nand\nnewlines stay lossless.",
    "Unicode & symbols: café, naïve, Ωmega, 12345, (test)! 🚀",
] * 15


def test_wordpiece_round_trip_and_compression() -> None:
    char_tok = CharacterTokenizer().train(SAMPLE_CORPUS)
    wp_tok = WordPieceTokenizer(vocab_size=220, min_pair_frequency=2).train(SAMPLE_CORPUS)

    assert wp_tok.is_trained
    assert wp_tok.vocab_size <= 220
    assert any(t.startswith("##") for t in wp_tok.vocab.tokens)

    for text in SAMPLE_CORPUS[:4]:
        ids = wp_tok.encode(text)
        assert wp_tok.decode(ids) == text
        assert len(ids) < len(char_tok.encode(text))

    # Completely unseen character triggers UNK for that word chunk
    unk_ids = wp_tok.encode("zzzzzz")
    assert unk_ids == [wp_tok.vocab.unk_id]


def test_wordpiece_special_tokens_decode() -> None:
    wp_tok = WordPieceTokenizer(vocab_size=150, min_pair_frequency=2).train(SAMPLE_CORPUS)
    ids = wp_tok.encode("Tokenization", add_bos=True, add_eos=True)
    assert wp_tok.decode(ids, skip_special_tokens=True) == "Tokenization"
    assert wp_tok.decode(ids, skip_special_tokens=False) == "[BOS]Tokenization[EOS]"


def test_unigram_round_trip_and_compression() -> None:
    char_tok = CharacterTokenizer().train(SAMPLE_CORPUS)
    uni_tok = UnigramTokenizer(
        vocab_size=220,
        seed_vocab_size=500,
        shrinking_factor=0.75,
        n_sub_iterations=2,
    ).train(SAMPLE_CORPUS)

    assert uni_tok.is_trained
    assert uni_tok.vocab_size <= 220
    assert len(uni_tok.scores) > 0
    assert all(score <= 0.0 for score in uni_tok.scores.values())

    for text in SAMPLE_CORPUS[:4]:
        ids = uni_tok.encode(text)
        assert uni_tok.decode(ids) == text
        assert len(ids) < len(char_tok.encode(text))


def test_unigram_invalid_params_raise() -> None:
    with pytest.raises(ValueError, match="vocab_size"):
        UnigramTokenizer(vocab_size=2)
    with pytest.raises(ValueError, match="shrinking_factor"):
        UnigramTokenizer(vocab_size=100, shrinking_factor=1.2)
