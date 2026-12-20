"""Unicode inspection and configurable normalization utilities."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import unicodedata
from typing import Literal

NormalizationForm = Literal["NFC", "NFD", "NFKC", "NFKD", "NONE"]
VALID_FORMS: frozenset[str] = frozenset({"NFC", "NFD", "NFKC", "NFKD", "NONE"})


@dataclass(frozen=True, slots=True)
class UnicodeReport:
    """Summary of Unicode characteristics in a text string."""

    total_chars: int
    unique_chars: int
    non_ascii_unique: int
    category_counts: dict[str, int]
    control_chars: list[tuple[str, str, int]]
    format_chars: list[tuple[str, str, int]]
    private_use_unique: int
    surrogate_unique: int
    space_separators: list[tuple[str, str, int]]


def normalize_unicode(text: str, form: NormalizationForm = "NFC") -> str:
    """Normalize text with a Unicode normalization form without stripping non-ASCII."""
    upper_form = form.upper()
    if upper_form not in VALID_FORMS:
        raise ValueError(
            f"Unsupported Unicode normalization form {form!r}. "
            f"Expected one of {sorted(VALID_FORMS)}."
        )
    if upper_form == "NONE":
        return text
    return unicodedata.normalize(upper_form, text)


def _describe_chars(counts: Counter[str], target_category: str) -> list[tuple[str, str, int]]:
    items: list[tuple[str, str, int]] = []
    for char, count in counts.items():
        if unicodedata.category(char) == target_category:
            items.append((f"U+{ord(char):04X}", unicodedata.name(char, "UNKNOWN"), count))
    return sorted(items, key=lambda entry: entry[0])


def inspect_unicode(text: str) -> UnicodeReport:
    """Analyze Unicode categories, control/format chars, and space separators."""
    char_counts = Counter(text)
    category_counts: Counter[str] = Counter()
    non_ascii_unique = 0
    private_use_unique = 0
    surrogate_unique = 0

    for char in char_counts:
        cat = unicodedata.category(char)
        category_counts[cat] += 1
        if ord(char) > 127:
            non_ascii_unique += 1
        if cat == "Co":
            private_use_unique += 1
        elif cat == "Cs":
            surrogate_unique += 1

    return UnicodeReport(
        total_chars=len(text),
        unique_chars=len(char_counts),
        non_ascii_unique=non_ascii_unique,
        category_counts=dict(sorted(category_counts.items())),
        control_chars=_describe_chars(char_counts, "Cc"),
        format_chars=_describe_chars(char_counts, "Cf"),
        private_use_unique=private_use_unique,
        surrogate_unique=surrogate_unique,
        space_separators=_describe_chars(char_counts, "Zs"),
    )
