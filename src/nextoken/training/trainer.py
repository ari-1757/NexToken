"""Unified CPU-first tokenizer trainer orchestrator."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
from typing import Any

from nextoken.algorithms import (
    BPETokenizer,
    BaseTokenizer,
    ByteLevelBPETokenizer,
    CharacterTokenizer,
    NAMTokenizer,
    UnigramTokenizer,
    WordPieceTokenizer,
    WordTokenizer,
)
from nextoken.training.checkpoint import save_checkpoint
from nextoken.training.logger import TrainingLogger

SUPPORTED_ALGORITHMS = frozenset(
    {"character", "word", "bpe", "byte_bpe", "wordpiece", "unigram", "nam"}
)


@dataclass(frozen=True, slots=True)
class TrainingConfig:
    """Reproducible configuration for training any supported NexToken algorithm."""

    algorithm: str = "byte_bpe"
    vocab_size: int = 8000
    min_frequency: int = 1
    min_pair_frequency: int = 2
    continuation_prefix: str = "##"
    shrinking_factor: float = 0.75
    n_sub_iterations: int = 2
    max_subword_length: int = 16
    seed_vocab_size: int | None = None
    extra_kwargs: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_json(cls, path: Path | str) -> TrainingConfig:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(**data)


def build_tokenizer(config: TrainingConfig) -> BaseTokenizer:
    """Instantiate an untrained tokenizer from a TrainingConfig."""
    algo = config.algorithm.lower()
    if algo == "character":
        return CharacterTokenizer(
            vocab_size=config.vocab_size,
            min_frequency=config.min_frequency,
            **config.extra_kwargs,
        )
    if algo == "word":
        return WordTokenizer(
            vocab_size=config.vocab_size,
            min_frequency=config.min_frequency,
            **config.extra_kwargs,
        )
    if algo == "bpe":
        return BPETokenizer(
            vocab_size=config.vocab_size,
            min_pair_frequency=config.min_pair_frequency,
            **config.extra_kwargs,
        )
    if algo == "byte_bpe":
        return ByteLevelBPETokenizer(
            vocab_size=config.vocab_size,
            min_pair_frequency=config.min_pair_frequency,
            **config.extra_kwargs,
        )
    if algo == "nam":
        return NAMTokenizer(
            vocab_size=config.vocab_size,
            min_pair_frequency=config.min_pair_frequency,
            **config.extra_kwargs,
        )
    if algo == "wordpiece":
        return WordPieceTokenizer(
            vocab_size=config.vocab_size,
            min_pair_frequency=config.min_pair_frequency,
            continuation_prefix=config.continuation_prefix,
            **config.extra_kwargs,
        )
    if algo == "unigram":
        return UnigramTokenizer(
            vocab_size=config.vocab_size,
            seed_vocab_size=config.seed_vocab_size,
            max_subword_length=config.max_subword_length,
            shrinking_factor=config.shrinking_factor,
            n_sub_iterations=config.n_sub_iterations,
            **config.extra_kwargs,
        )
    raise ValueError(
        f"Unsupported algorithm {config.algorithm!r}. "
        f"Expected one of {sorted(SUPPORTED_ALGORITHMS)}."
    )


class TokenizerTrainer:
    """Orchestrates training with structured logging and optional checkpointing."""

    def __init__(
        self,
        config: TrainingConfig,
        *,
        logger: TrainingLogger | None = None,
        checkpoint_dir: Path | str | None = None,
    ) -> None:
        self.config = config
        self.logger = logger or TrainingLogger()
        self.checkpoint_dir = Path(checkpoint_dir) if checkpoint_dir is not None else None

    def train(self, texts: Iterable[str]) -> BaseTokenizer:
        tokenizer = build_tokenizer(self.config)
        self.logger.log("train_start", config=asdict(self.config))
        tokenizer.train(texts)
        self.logger.log(
            "train_end",
            algorithm=tokenizer.algorithm_name,
            vocab_size=tokenizer.vocab_size,
            training=tokenizer.training_metadata,
        )
        if self.checkpoint_dir is not None:
            save_checkpoint(
                tokenizer,
                self.checkpoint_dir,
                tag="final",
                extra_metadata={"training_config": asdict(self.config)},
            )
            self.logger.log(
                "checkpoint_saved",
                checkpoint_dir=str(self.checkpoint_dir).replace("\\", "/"),
            )
        return tokenizer
