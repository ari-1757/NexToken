"""Text preprocessing utilities for NexToken."""

from nextoken.preprocessing.cleaner import (
    collapse_horizontal_whitespace,
    normalize_line_endings,
    normalize_nbsp,
    remove_soft_hyphens,
    strip_control_chars,
)
from nextoken.preprocessing.deduplication import ExactDeduplicator
from nextoken.preprocessing.filters import FilterConfig, filter_reason
from nextoken.preprocessing.normalizer import NormalizerConfig, TextNormalizer
from nextoken.preprocessing.pipeline import PreprocessingConfig, run_preprocessing_pipeline
from nextoken.preprocessing.unicode import (
    NormalizationForm,
    UnicodeReport,
    inspect_unicode,
    normalize_unicode,
)

__all__ = [
    "ExactDeduplicator",
    "FilterConfig",
    "NormalizationForm",
    "NormalizerConfig",
    "PreprocessingConfig",
    "TextNormalizer",
    "UnicodeReport",
    "collapse_horizontal_whitespace",
    "filter_reason",
    "inspect_unicode",
    "normalize_line_endings",
    "normalize_nbsp",
    "normalize_unicode",
    "remove_soft_hyphens",
    "run_preprocessing_pipeline",
    "strip_control_chars",
]
