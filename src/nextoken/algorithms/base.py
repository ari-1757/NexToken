"""Abstract base contract for all NexToken tokenization algorithms."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

from nextoken.vocabulary.special_tokens import SpecialTokens
from nextoken.vocabulary.vocab import Vocabulary


class BaseTokenizer(ABC):
    """Unified interface implemented by every tokenizer algorithm in NexToken."""

    algorithm_name: str = "base"

    def __init__(self, *, special_tokens: SpecialTokens | None = None) -> None:
        self.special_tokens = special_tokens or SpecialTokens()
        self.vocab = Vocabulary(special_tokens=self.special_tokens)
        self.is_trained: bool = False
        self.training_metadata: dict[str, Any] = {}

    @property
    def vocab_size(self) -> int:
        return len(self.vocab)

    @abstractmethod
    def train(self, texts: Iterable[str]) -> BaseTokenizer:
        """Learn vocabulary (and merges/parameters if applicable) from texts."""

    @abstractmethod
    def tokenize(self, text: str) -> list[str]:
        """Segment text into a list of string tokens."""

    def encode(
        self,
        text: str,
        *,
        add_bos: bool = False,
        add_eos: bool = False,
    ) -> list[int]:
        """Convert text into a list of integer token IDs."""
        tokens = self.tokenize(text)
        ids = [self.vocab.token_to_id(tok) for tok in tokens]
        if add_bos:
            ids.insert(0, self.vocab.bos_id)
        if add_eos:
            ids.append(self.vocab.eos_id)
        return ids

    def decode(
        self,
        token_ids: Sequence[int],
        *,
        skip_special_tokens: bool = True,
    ) -> str:
        """Reconstruct text from a sequence of token IDs."""
        special_ids = self.vocab.special_ids
        pieces: list[str] = []
        for token_id in token_ids:
            if skip_special_tokens and token_id in special_ids:
                continue
            pieces.append(self.vocab.id_to_token(token_id))
        return "".join(pieces)

    def encode_batch(
        self,
        texts: Iterable[str],
        *,
        add_bos: bool = False,
        add_eos: bool = False,
    ) -> list[list[int]]:
        return [self.encode(text, add_bos=add_bos, add_eos=add_eos) for text in texts]

    def decode_batch(
        self,
        batch_ids: Iterable[Sequence[int]],
        *,
        skip_special_tokens: bool = True,
    ) -> list[str]:
        return [
            self.decode(ids, skip_special_tokens=skip_special_tokens)
            for ids in batch_ids
        ]

    def get_config(self) -> dict[str, Any]:
        """Return algorithm-specific configuration needed for serialization."""
        return {
            "algorithm": self.algorithm_name,
            "special_tokens": self.special_tokens.to_dict(),
        }

    def get_merges(self) -> list[tuple[str, str]] | None:
        """Return ordered merge rules for merge-based algorithms, else None."""
        return None

    def save(self, model_dir: Path | str, *, metadata: dict[str, Any] | None = None) -> Path:
        """Persist tokenizer model artifacts in algorithm-aware layout."""
        from nextoken.serialization import save_tokenizer

        return save_tokenizer(self, model_dir, extra_metadata=metadata)

    @classmethod
    def load(cls, model_dir: Path | str) -> BaseTokenizer:
        """Load a saved tokenizer from disk."""
        from nextoken.serialization import load_tokenizer

        return load_tokenizer(model_dir)
