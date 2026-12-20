"""Corpus-level statistics calculation."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass
import statistics


@dataclass(frozen=True, slots=True)
class CorpusStats:
    """Quantitative summary of a list of documents."""

    documents: int
    total_bytes_utf8: int
    total_chars: int
    total_words: int
    total_lines: int
    unique_chars: int
    non_ascii_unique_chars: int
    spaces: int
    newlines: int
    tabs: int
    carriage_returns: int
    doc_chars_min: int
    doc_chars_median: float
    doc_chars_max: int
    doc_chars_mean: float
    unicode_categories: dict[str, int]
    control_chars: list[tuple[str, str, int]]
    format_chars: list[tuple[str, str, int]]
    space_separators: list[tuple[str, str, int]]

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def compute_corpus_stats(documents: Sequence[str], *, separator: str = "\n\n") -> CorpusStats:
    """Compute descriptive and Unicode statistics across a collection of documents."""
    from nextoken.preprocessing.unicode import inspect_unicode

    if not documents:
        return CorpusStats(
            documents=0,
            total_bytes_utf8=0,
            total_chars=0,
            total_words=0,
            total_lines=0,
            unique_chars=0,
            non_ascii_unique_chars=0,
            spaces=0,
            newlines=0,
            tabs=0,
            carriage_returns=0,
            doc_chars_min=0,
            doc_chars_median=0.0,
            doc_chars_max=0,
            doc_chars_mean=0.0,
            unicode_categories={},
            control_chars=[],
            format_chars=[],
            space_separators=[],
        )

    joined = separator.join(documents)
    unicode_report = inspect_unicode(joined)
    doc_lengths = [len(doc) for doc in documents]
    total_words = sum(len(doc.split()) for doc in documents)
    total_lines = sum(len(doc.splitlines()) for doc in documents)

    return CorpusStats(
        documents=len(documents),
        total_bytes_utf8=len(joined.encode("utf-8")),
        total_chars=unicode_report.total_chars,
        total_words=total_words,
        total_lines=total_lines,
        unique_chars=unicode_report.unique_chars,
        non_ascii_unique_chars=unicode_report.non_ascii_unique,
        spaces=joined.count(" "),
        newlines=joined.count("\n"),
        tabs=joined.count("\t"),
        carriage_returns=joined.count("\r"),
        doc_chars_min=min(doc_lengths),
        doc_chars_median=float(statistics.median(doc_lengths)),
        doc_chars_max=max(doc_lengths),
        doc_chars_mean=round(statistics.fmean(doc_lengths), 2),
        unicode_categories=unicode_report.category_counts,
        control_chars=unicode_report.control_chars,
        format_chars=unicode_report.format_chars,
        space_separators=unicode_report.space_separators,
    )
