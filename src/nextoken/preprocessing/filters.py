"""Document-level filtering predicates."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class FilterConfig:
    """Thresholds for dropping empty or overly short/long documents."""

    min_doc_chars: int = 1
    min_doc_words: int = 1
    max_doc_chars: int | None = None

    def __post_init__(self) -> None:
        if self.min_doc_chars < 0:
            raise ValueError("min_doc_chars must be non-negative.")
        if self.min_doc_words < 0:
            raise ValueError("min_doc_words must be non-negative.")
        if self.max_doc_chars is not None and self.max_doc_chars < self.min_doc_chars:
            raise ValueError("max_doc_chars must be >= min_doc_chars.")


def filter_reason(text: str, config: FilterConfig) -> str | None:
    """Return a short rejection reason if text fails filtering, else None."""
    stripped = text.strip()
    if not stripped:
        return "empty"
    if len(stripped) < config.min_doc_chars:
        return "too_short_chars"
    if len(stripped.split()) < config.min_doc_words:
        return "too_short_words"
    if config.max_doc_chars is not None and len(stripped) > config.max_doc_chars:
        return "too_long_chars"
    return None
