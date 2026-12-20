"""Dataset management utilities for NexToken."""

from nextoken.datasets.corpus import (
    Document,
    read_delimited_documents,
    read_jsonl_documents,
    write_delimited_documents,
    write_jsonl_documents,
)
from nextoken.datasets.loader import load_documents
from nextoken.datasets.splitting import SplitResult, split_documents
from nextoken.datasets.statistics import CorpusStats, compute_corpus_stats
from nextoken.datasets.validation import ValidationResult, validate_utf8_file

__all__ = [
    "CorpusStats",
    "Document",
    "SplitResult",
    "ValidationResult",
    "compute_corpus_stats",
    "load_documents",
    "read_delimited_documents",
    "read_jsonl_documents",
    "split_documents",
    "validate_utf8_file",
    "write_delimited_documents",
    "write_jsonl_documents",
]
