"""Unit tests for nextoken.datasets modules."""

from __future__ import annotations

import pytest

from nextoken.datasets import (
    compute_corpus_stats,
    load_documents,
    read_delimited_documents,
    read_jsonl_documents,
    split_documents,
    validate_utf8_file,
    write_delimited_documents,
    write_jsonl_documents,
)


def test_validate_utf8_file(tmp_path) -> None:
    good = tmp_path / "good.txt"
    good.write_text("Hello world — 日本語", encoding="utf-8")
    res_good = validate_utf8_file(good)
    assert res_good.exists and res_good.valid_utf8

    bad = tmp_path / "bad.txt"
    bad.write_bytes(b"valid \xff\xfe invalid")
    res_bad = validate_utf8_file(bad)
    assert res_bad.exists and not res_bad.valid_utf8
    assert res_bad.error is not None

    missing = validate_utf8_file(tmp_path / "missing.txt")
    assert not missing.exists and not missing.valid_utf8


def test_delimited_and_jsonl_round_trip(tmp_path) -> None:
    docs = [
        "First doc\nwith a second line.",
        "Second doc with café & 🚀.",
    ]

    txt_path = tmp_path / "corpus.txt"
    assert write_delimited_documents(docs, txt_path) == 2
    assert b"\r" not in txt_path.read_bytes()
    assert read_delimited_documents(txt_path) == docs
    assert load_documents(txt_path) == docs

    jsonl_docs = ["Doc with\n\nblank line inside.", "Another doc."]
    jsonl_path = tmp_path / "corpus.jsonl"
    assert write_jsonl_documents(jsonl_docs, jsonl_path) == 2
    assert read_jsonl_documents(jsonl_path) == jsonl_docs
    assert load_documents(jsonl_path) == jsonl_docs


def test_split_documents_deterministic_and_disjoint() -> None:
    docs = [f"Unique document {i}." for i in range(100)]
    split_a = split_documents(docs, train_ratio=0.90, val_ratio=0.05, test_ratio=0.05, seed=42)
    split_b = split_documents(docs, train_ratio=0.90, val_ratio=0.05, test_ratio=0.05, seed=42)

    assert split_a == split_b
    assert len(split_a.train) == 90
    assert len(split_a.validation) == 5
    assert len(split_a.test) == 5

    all_sets = [set(split_a.train), set(split_a.validation), set(split_a.test)]
    assert all_sets[0].isdisjoint(all_sets[1])
    assert all_sets[0].isdisjoint(all_sets[2])
    assert all_sets[1].isdisjoint(all_sets[2])
    assert set().union(*all_sets) == set(docs)


def test_split_documents_bad_ratios_raise() -> None:
    with pytest.raises(ValueError, match="sum to 1.0"):
        split_documents(["a", "b"], train_ratio=0.5, val_ratio=0.2, test_ratio=0.2)


def test_compute_corpus_stats_empty_and_non_empty() -> None:
    empty = compute_corpus_stats([])
    assert empty.documents == 0
    assert empty.total_chars == 0

    stats = compute_corpus_stats(["Hello world.", "Café\nline"])
    assert stats.documents == 2
    assert stats.total_words == 4
    assert stats.non_ascii_unique_chars == 1
    assert stats.carriage_returns == 0
