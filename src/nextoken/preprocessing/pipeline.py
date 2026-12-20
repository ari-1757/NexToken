"""Reproducible end-to-end preprocessing, deduplication, splitting, and metadata pipeline."""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

from nextoken.datasets.corpus import write_delimited_documents
from nextoken.datasets.loader import load_documents
from nextoken.datasets.splitting import split_documents
from nextoken.datasets.statistics import compute_corpus_stats
from nextoken.datasets.validation import validate_utf8_file
from nextoken.preprocessing.deduplication import ExactDeduplicator
from nextoken.preprocessing.filters import FilterConfig, filter_reason
from nextoken.preprocessing.normalizer import NormalizerConfig, TextNormalizer
from nextoken.preprocessing.unicode import NormalizationForm


@dataclass(frozen=True, slots=True)
class PreprocessingConfig:
    """Configuration for the reproducible NexToken preprocessing pipeline."""

    input_path: str = "data/raw/fineweb_english.txt"
    processed_dir: str = "data/processed"
    training_dir: str = "data/training"
    validation_dir: str = "data/validation"
    evaluation_dir: str = "data/evaluation"
    cleaned_filename: str = "cleaned_corpus.txt"
    metadata_filename: str = "corpus_metadata.json"
    document_separator: str = "\n\n"
    unicode_normalization: NormalizationForm = "NFC"
    lowercase: bool = False
    remove_control_chars: bool = True
    remove_soft_hyphens: bool = False
    normalize_nbsp: bool = False
    preserve_newlines: bool = True
    preserve_tabs: bool = True
    collapse_horizontal_whitespace: bool = False
    strip_documents: bool = True
    deduplicate: bool = True
    dedup_case_sensitive: bool = True
    min_doc_chars: int = 20
    min_doc_words: int = 3
    max_doc_chars: int | None = None
    split_ratios: dict[str, float] = field(
        default_factory=lambda: {"train": 0.90, "validation": 0.05, "test": 0.05}
    )
    random_seed: int = 42

    @classmethod
    def from_json(cls, path: Path | str) -> PreprocessingConfig:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(**data)

    def to_normalizer_config(self) -> NormalizerConfig:
        return NormalizerConfig(
            unicode_normalization=self.unicode_normalization,
            lowercase=self.lowercase,
            remove_control_chars=self.remove_control_chars,
            remove_soft_hyphens=self.remove_soft_hyphens,
            normalize_nbsp=self.normalize_nbsp,
            preserve_newlines=self.preserve_newlines,
            preserve_tabs=self.preserve_tabs,
            collapse_horizontal_whitespace=self.collapse_horizontal_whitespace,
            strip_documents=self.strip_documents,
        )

    def to_filter_config(self) -> FilterConfig:
        return FilterConfig(
            min_doc_chars=self.min_doc_chars,
            min_doc_words=self.min_doc_words,
            max_doc_chars=self.max_doc_chars,
        )


def run_preprocessing_pipeline(
    config: PreprocessingConfig,
    *,
    project_root: Path | None = None,
) -> dict[str, Any]:
    """Validate, normalize, filter, deduplicate, split, and record corpus metadata."""
    root = Path(project_root) if project_root is not None else Path.cwd()
    input_path = root / config.input_path

    validation = validate_utf8_file(input_path)
    if not validation.exists:
        raise FileNotFoundError(f"Input corpus not found: {input_path}")
    if not validation.valid_utf8:
        raise ValueError(f"Input corpus is not valid UTF-8: {validation.error}")

    raw_docs = load_documents(input_path, separator=config.document_separator)
    raw_stats = compute_corpus_stats(raw_docs, separator=config.document_separator)

    normalizer = TextNormalizer(config.to_normalizer_config())
    filter_cfg = config.to_filter_config()
    deduplicator = (
        ExactDeduplicator(case_sensitive=config.dedup_case_sensitive)
        if config.deduplicate
        else None
    )

    cleaned_docs: list[str] = []
    dropped_counts: Counter[str] = Counter()

    for doc in raw_docs:
        normalized = normalizer.normalize(doc)
        reason = filter_reason(normalized, filter_cfg)
        if reason is not None:
            dropped_counts[reason] += 1
            continue
        if deduplicator is not None and deduplicator.is_duplicate(normalized):
            dropped_counts["duplicate"] += 1
            continue
        cleaned_docs.append(normalized)

    cleaned_stats = compute_corpus_stats(cleaned_docs, separator=config.document_separator)

    ratios = config.split_ratios
    splits = split_documents(
        cleaned_docs,
        train_ratio=ratios.get("train", 0.90),
        val_ratio=ratios.get("validation", 0.05),
        test_ratio=ratios.get("test", 0.05),
        seed=config.random_seed,
    )

    processed_dir = root / config.processed_dir
    training_dir = root / config.training_dir
    validation_dir = root / config.validation_dir
    evaluation_dir = root / config.evaluation_dir

    cleaned_path = processed_dir / config.cleaned_filename
    metadata_path = processed_dir / config.metadata_filename
    train_path = training_dir / "train.txt"
    val_path = validation_dir / "validation.txt"
    test_path = evaluation_dir / "test.txt"

    write_delimited_documents(cleaned_docs, cleaned_path, separator=config.document_separator)
    write_delimited_documents(splits.train, train_path, separator=config.document_separator)
    write_delimited_documents(splits.validation, val_path, separator=config.document_separator)
    write_delimited_documents(splits.test, test_path, separator=config.document_separator)

    metadata: dict[str, Any] = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "input_file": config.input_path,
        "input_size_bytes": validation.size_bytes,
        "valid_utf8": validation.valid_utf8,
        "config": asdict(config),
        "raw_stats": raw_stats.to_dict(),
        "cleaned_stats": cleaned_stats.to_dict(),
        "dropped_documents": dict(sorted(dropped_counts.items())),
        "outputs": {
            "cleaned_corpus": str(cleaned_path.relative_to(root)).replace("\\", "/"),
            "train": str(train_path.relative_to(root)).replace("\\", "/"),
            "validation": str(val_path.relative_to(root)).replace("\\", "/"),
            "test": str(test_path.relative_to(root)).replace("\\", "/"),
        },
        "splits": {
            "train_documents": len(splits.train),
            "validation_documents": len(splits.validation),
            "test_documents": len(splits.test),
            "train_words": sum(len(d.split()) for d in splits.train),
            "validation_words": sum(len(d.split()) for d in splits.validation),
            "test_words": sum(len(d.split()) for d in splits.test),
        },
    }

    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_path.write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return metadata
