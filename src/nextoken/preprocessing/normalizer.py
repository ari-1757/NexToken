"""Configurable text normalizer preserving meaningful Unicode by default."""

from __future__ import annotations

from dataclasses import dataclass

from nextoken.preprocessing.cleaner import (
    collapse_horizontal_whitespace,
    normalize_line_endings,
    normalize_nbsp,
    remove_soft_hyphens,
    strip_control_chars,
)
from nextoken.preprocessing.unicode import NormalizationForm, normalize_unicode


@dataclass(frozen=True, slots=True)
class NormalizerConfig:
    """Options controlling lossless vs. lossy text normalization."""

    unicode_normalization: NormalizationForm = "NFC"
    lowercase: bool = False
    remove_control_chars: bool = True
    remove_soft_hyphens: bool = False
    normalize_nbsp: bool = False
    preserve_newlines: bool = True
    preserve_tabs: bool = True
    collapse_horizontal_whitespace: bool = False
    strip_documents: bool = True


class TextNormalizer:
    """Applies a deterministic sequence of normalization steps to text."""

    def __init__(self, config: NormalizerConfig | None = None) -> None:
        self.config = config or NormalizerConfig()

    def normalize(self, text: str) -> str:
        """Normalize a single document string according to config."""
        cfg = self.config
        result = normalize_line_endings(text)

        if cfg.remove_control_chars:
            result = strip_control_chars(
                result,
                preserve_newlines=cfg.preserve_newlines,
                preserve_tabs=cfg.preserve_tabs,
            )

        if cfg.remove_soft_hyphens:
            result = remove_soft_hyphens(result)

        if cfg.normalize_nbsp:
            result = normalize_nbsp(result)

        if cfg.unicode_normalization != "NONE":
            result = normalize_unicode(result, cfg.unicode_normalization)

        if cfg.collapse_horizontal_whitespace:
            result = collapse_horizontal_whitespace(result)

        if cfg.lowercase:
            result = result.lower()

        if cfg.strip_documents:
            result = result.strip()

        return result
