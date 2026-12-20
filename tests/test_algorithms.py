"""Unit tests for baseline tokenizers (Character, Word, BPE)."""

from __future__ import annotations

from collections import Counter
import re

import pytest

from nextoken.algorithms import (
    BPETokenizer,
    ByteLevelBPETokenizer,
    CharacterTokenizer,
    DEFAULT_BPE_PATTERN,
    WordTokenizer,
)

SAMPLE_TEXTS = [
    "Hello world! Hello NexToken.",
    "Tokenization is fascinating, fast, and flexible.",
    "Numbers: 12345, 3.14159, and symbols @#$%^&*()_+-=[]{}|;:'\",.<>?/",
    "Whitespace:\ttabs,  double  spaces,\nand\nnewlines.",
    "Multilingual Unicode: café, naïve, Ωmega, 日本語, 한국어, 🚀✨.",
]


def _naive_bpe_merges(
    texts: list[str],
    pattern: str,
    max_merges: int,
    min_pair_frequency: int = 2,
) -> list[tuple[str, str]]:
    """Reference BPE trainer for verifying exact equivalence of indexed trainer."""
    regex = re.compile(pattern)
    chunk_counts: Counter[str] = Counter()
    for text in texts:
        chunk_counts.update(regex.findall(text))

    words = {tuple(chunk): freq for chunk, freq in chunk_counts.items()}
    merges: list[tuple[str, str]] = []

    for _ in range(max_merges):
        pair_counts: Counter[tuple[str, str]] = Counter()
        for symbols, freq in words.items():
            for i in range(len(symbols) - 1):
                pair_counts[(symbols[i], symbols[i + 1])] += freq
        eligible = [(count, pair) for pair, count in pair_counts.items() if count >= min_pair_frequency]
        if not eligible:
            break
        # Match heap ordering: highest frequency, then lexicographically smallest pair
        eligible.sort(key=lambda item: (-item[0], item[1]))
        _, best_pair = eligible[0]
        merges.append(best_pair)
        left, right = best_pair
        merged = left + right

        new_words: dict[tuple[str, ...], int] = {}
        for symbols, freq in words.items():
            out: list[str] = []
            i = 0
            while i < len(symbols):
                if i + 1 < len(symbols) and symbols[i] == left and symbols[i + 1] == right:
                    out.append(merged)
                    i += 2
                else:
                    out.append(symbols[i])
                    i += 1
            key = tuple(out)
            new_words[key] = new_words.get(key, 0) + freq
        words = new_words

    return merges


def test_bpe_pretokenizer_is_total_and_lossless() -> None:
    regex = re.compile(DEFAULT_BPE_PATTERN)
    for text in SAMPLE_TEXTS + ["", "   ", "foo_bar__baz", "a  b\t c\nd", "aaaa ababab"]:
        assert "".join(regex.findall(text)) == text


def test_character_tokenizer_round_trip_and_special_tokens() -> None:
    tok = CharacterTokenizer().train(SAMPLE_TEXTS)
    assert tok.is_trained
    for text in SAMPLE_TEXTS:
        ids = tok.encode(text)
        assert tok.decode(ids) == text

    ids_with_specials = tok.encode("Hello", add_bos=True, add_eos=True)
    assert ids_with_specials[0] == tok.vocab.bos_id
    assert ids_with_specials[-1] == tok.vocab.eos_id
    assert tok.decode(ids_with_specials, skip_special_tokens=True) == "Hello"
    assert tok.decode(ids_with_specials, skip_special_tokens=False) == "[BOS]Hello[EOS]"


def test_word_tokenizer_round_trip_and_unk() -> None:
    tok = WordTokenizer().train(SAMPLE_TEXTS)
    for text in SAMPLE_TEXTS:
        assert tok.decode(tok.encode(text)) == text

    unknown_ids = tok.encode("UnseenWord")
    assert unknown_ids == [tok.vocab.unk_id]


def test_bpe_matches_naive_reference_exact() -> None:
    tricky_corpus = [
        "aaaa aaaa aaa ababab ababab",
        "low lower lowest newer wider",
        "café café   café\n\nline",
        "foo_bar foo_bar foo_baz",
    ]
    tok = BPETokenizer(vocab_size=500, min_pair_frequency=2).train(tricky_corpus)
    expected_merges = _naive_bpe_merges(
        tricky_corpus,
        DEFAULT_BPE_PATTERN,
        max_merges=500 - (tok.vocab_size - len(tok.merges)),
        min_pair_frequency=2,
    )
    assert tok.merges == expected_merges


def test_bpe_round_trip_and_compression() -> None:
    corpus = SAMPLE_TEXTS * 20
    char_tok = CharacterTokenizer().train(corpus)
    bpe_tok = BPETokenizer(vocab_size=250, min_pair_frequency=2).train(corpus)

    assert bpe_tok.is_trained
    assert bpe_tok.vocab_size <= 250
    assert len(bpe_tok.merges) > 0

    for text in SAMPLE_TEXTS:
        char_ids = char_tok.encode(text)
        bpe_ids = bpe_tok.encode(text)
        assert bpe_tok.decode(bpe_ids) == text
        assert len(bpe_ids) < len(char_ids)


def test_bpe_invalid_config_raises() -> None:
    with pytest.raises(ValueError, match="vocab_size"):
        BPETokenizer(vocab_size=2)
    with pytest.raises(ValueError, match="min_pair_frequency"):
        BPETokenizer(vocab_size=100, min_pair_frequency=0)


def test_byte_bpe_zero_unk_on_unseen_unicode() -> None:
    # Train ONLY on ASCII English
    tok = ByteLevelBPETokenizer(vocab_size=320, min_pair_frequency=2).train(
        ["Hello world! Simple ASCII training text only."] * 20
    )
    unseen_samples = [
        "Emoji: 🚀🔥✨👨‍👩‍👧‍👦",
        "CJK & Cyrillic & Arabic & Hindi: 日本語 한국어 Привет العربية हिन्दी",
        "Math & symbols: ∀x∈ℝ, ∑xᵢ² ≥ 0, €£¥₹\t\n\x00",
    ]
    for sample in unseen_samples:
        ids = tok.encode(sample)
        assert tok.vocab.unk_id not in ids
        assert tok.decode(ids) == sample

    # Special tokens preserved accurately when skip_special_tokens=False
    ids_spec = tok.encode("café 🚀", add_bos=True, add_eos=True)
    assert tok.decode(ids_spec, skip_special_tokens=True) == "café 🚀"
    assert tok.decode(ids_spec, skip_special_tokens=False) == "[BOS]café 🚀[EOS]"


def test_byte_bpe_invalid_vocab_size_raises() -> None:
    with pytest.raises(ValueError, match="256 base byte tokens"):
        ByteLevelBPETokenizer(vocab_size=100)
