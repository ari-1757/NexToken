"""Unit tests for nextoken.preprocessing modules."""

from __future__ import annotations

import unicodedata

import pytest

from nextoken.preprocessing import (
    ExactDeduplicator,
    FilterConfig,
    NormalizerConfig,
    PreprocessingConfig,
    TextNormalizer,
    collapse_horizontal_whitespace,
    filter_reason,
    inspect_unicode,
    normalize_line_endings,
    normalize_nbsp,
    normalize_unicode,
    remove_soft_hyphens,
    run_preprocessing_pipeline,
    strip_control_chars,
)


def test_normalize_unicode_preserves_multilingual_text() -> None:
    decomposed = "cafe\u0301"
    composed = normalize_unicode(decomposed, "NFC")
    assert composed == "café"
    assert unicodedata.is_normalized("NFC", composed)
    assert normalize_unicode("日本語 🚀 Ω", "NFC") == "日本語 🚀 Ω"
    assert normalize_unicode(decomposed, "NONE") == decomposed


def test_normalize_unicode_invalid_form_raises() -> None:
    with pytest.raises(ValueError, match="Unsupported Unicode normalization form"):
        normalize_unicode("abc", "INVALID")  # type: ignore[arg-type]


def test_inspect_unicode_reports_control_format_and_spaces() -> None:
    sample = "Hi\x00\n\u00ad\u00a0é"
    report = inspect_unicode(sample)
    assert report.non_ascii_unique == 3  # \u00ad, \u00a0, é
    assert any(code == "U+0000" for code, _, _ in report.control_chars)
    assert any(code == "U+00AD" for code, _, _ in report.format_chars)
    assert any(code == "U+00A0" for code, _, _ in report.space_separators)


def test_cleaners() -> None:
    assert normalize_line_endings("a\r\nb\rc\n") == "a\nb\nc\n"
    assert strip_control_chars("a\x00b\nc\td") == "ab\nc\td"
    assert strip_control_chars("a\nb\tc", preserve_newlines=False, preserve_tabs=False) == "abc"
    assert remove_soft_hyphens("co\u00adoperate") == "cooperate"
    assert normalize_nbsp("foo\u00a0bar") == "foo bar"
    assert collapse_horizontal_whitespace("a   \t  b\nc  d") == "a b\nc d"


def test_normalizer_preserves_case_by_default() -> None:
    norm = TextNormalizer()
    assert norm.normalize("  Hello\r\nWorld\x07 cafe\u0301  ") == "Hello\nWorld café"

    lower_norm = TextNormalizer(NormalizerConfig(lowercase=True, collapse_horizontal_whitespace=True))
    assert lower_norm.normalize("Hello   WORLD") == "hello world"


def test_filter_reason() -> None:
    cfg = FilterConfig(min_doc_chars=10, min_doc_words=3, max_doc_chars=40)
    assert filter_reason("   \n ", cfg) == "empty"
    assert filter_reason("short", cfg) == "too_short_chars"
    assert filter_reason("onetwothreefour", cfg) == "too_short_words"
    assert filter_reason("a " * 25, cfg) == "too_long_chars"
    assert filter_reason("This document passes.", cfg) is None


def test_deduplicator_case_sensitivity() -> None:
    dedup = ExactDeduplicator(case_sensitive=True)
    assert dedup.deduplicate(["Hello", "hello", "Hello"]) == ["Hello", "hello"]
    assert dedup.duplicate_count == 1
    assert dedup.unique_count == 2

    dedup_ci = ExactDeduplicator(case_sensitive=False)
    assert dedup_ci.deduplicate(["Hello", "hello"]) == ["Hello"]
    assert dedup_ci.duplicate_count == 1


def test_preprocessing_pipeline_end_to_end(tmp_path) -> None:
    raw_dir = tmp_path / "data" / "raw"
    raw_dir.mkdir(parents=True)
    raw_file = raw_dir / "sample.txt"

    docs = [
        f"Document number {i} contains enough words to pass filtering."
        for i in range(10)
    ]
    # Add a duplicate and a too-short doc and CRLF line endings
    payload = "\r\n\r\n".join(docs + [docs[0], "tiny"])
    raw_file.write_bytes(payload.encode("utf-8"))

    cfg = PreprocessingConfig(
        input_path="data/raw/sample.txt",
        min_doc_chars=20,
        min_doc_words=4,
        split_ratios={"train": 0.8, "validation": 0.1, "test": 0.1},
        random_seed=7,
    )
    meta = run_preprocessing_pipeline(cfg, project_root=tmp_path)

    assert meta["valid_utf8"] is True
    assert meta["raw_stats"]["documents"] == 12
    assert meta["cleaned_stats"]["documents"] == 10
    assert meta["dropped_documents"] == {"duplicate": 1, "too_short_chars": 1}
    assert meta["splits"]["train_documents"] == 8
    assert meta["splits"]["validation_documents"] == 1
    assert meta["splits"]["test_documents"] == 1
    assert (tmp_path / "data" / "processed" / "corpus_metadata.json").exists()
    assert (tmp_path / "data" / "training" / "train.txt").exists()
    assert (tmp_path / "data" / "validation" / "validation.txt").exists()
    assert (tmp_path / "data" / "evaluation" / "test.txt").exists()
    # Ensure LF-only outputs
    cleaned_bytes = (tmp_path / "data" / "processed" / "cleaned_corpus.txt").read_bytes()
    assert b"\r" not in cleaned_bytes
