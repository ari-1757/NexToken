"""Unit tests for nextoken.evaluation."""

from __future__ import annotations

import json

from nextoken.algorithms import ByteLevelBPETokenizer, CharacterTokenizer
from nextoken.evaluation import (
    default_domain_probes,
    evaluate_tokenizer,
    save_benchmark_reports,
)


def test_default_domain_probes_non_empty() -> None:
    probes = default_domain_probes()
    assert {"english", "unicode", "code", "numbers", "punctuation", "multilingual"} <= set(probes)
    for texts in probes.values():
        assert len(texts) >= 1


def test_evaluate_and_save_reports(tmp_path) -> None:
    train_texts = ["Hello world! Tokenization is fast and flexible. 12345."] * 10
    char_tok = CharacterTokenizer().train(train_texts)
    byte_tok = ByteLevelBPETokenizer(vocab_size=320, min_pair_frequency=2).train(train_texts)

    res_char = evaluate_tokenizer(char_tok, name="char", unseen_texts=["Hello world!"])
    res_byte = evaluate_tokenizer(byte_tok, name="byte_bpe", unseen_texts=["Hello 🚀 日本語!"])

    # Byte-level BPE must have 0% UNK and 100% round-trip across ALL domains!
    for metrics in res_byte.domains.values():
        assert metrics.unknown_rate == 0.0
        assert metrics.round_trip_accuracy == 1.0

    paths = save_benchmark_reports([res_char, res_byte], tmp_path, run_label="unit_bench")
    assert paths["json"].exists()
    assert paths["csv"].exists()
    assert paths["markdown"].exists()

    data = json.loads(paths["json"].read_text(encoding="utf-8"))
    assert len(data["results"]) == 2
    assert "Domain: `multilingual`" in paths["markdown"].read_text(encoding="utf-8")
