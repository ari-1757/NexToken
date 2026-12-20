"""Whitespace-preserving word-level baseline tokenizer."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable
import re
import time
from typing import Any

from nextoken.algorithms.base import BaseTokenizer
from nextoken.vocabulary.builder import VocabularyBuilder
from nextoken.vocabulary.special_tokens import SpecialTokens

DEFAULT_WORD_PATTERN = r"\s+|[^\s\w]|[\w]+"


class WordTokenizer(BaseTokenizer):
    """Splits text into words, punctuation symbols, and whitespace chunks."""

    algorithm_name = "word"

    def __init__(
        self,
        *,
        vocab_size: int | None = None,
        min_frequency: int = 1,
        pattern: str = DEFAULT_WORD_PATTERN,
        special_tokens: SpecialTokens | None = None,
    ) -> None:
        super().__init__(special_tokens=special_tokens)
        self.target_vocab_size = vocab_size
        self.min_frequency = min_frequency
        self.pattern = pattern
        self._regex = re.compile(pattern)

    def train(self, texts: Iterable[str]) -> WordTokenizer:
        start = time.perf_counter()
        counts: Counter[str] = Counter()
        num_texts = 0
        total_tokens = 0

        for text in texts:
            tokens = self._regex.findall(text)
            counts.update(tokens)
            num_texts += 1
            total_tokens += len(tokens)

        builder = VocabularyBuilder(
            special_tokens=self.special_tokens,
            max_size=self.target_vocab_size,
            min_frequency=self.min_frequency,
        )
        self.vocab = builder.build_from_counts(counts)
        self.is_trained = True
        self.training_metadata = {
            "documents": num_texts,
            "total_pretokens": total_tokens,
            "unique_pretokens_seen": len(counts),
            "vocab_size": len(self.vocab),
            "training_time_seconds": round(time.perf_counter() - start, 4),
        }
        return self

    def tokenize(self, text: str) -> list[str]:
        return self._regex.findall(text)

    def get_config(self) -> dict[str, Any]:
        config = super().get_config()
        config.update(
            {
                "vocab_size": self.target_vocab_size,
                "min_frequency": self.min_frequency,
                "pattern": self.pattern,
            }
        )
        return config
