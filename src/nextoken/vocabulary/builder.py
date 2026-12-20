"""Vocabulary construction from token counts with size and frequency thresholds."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable

from nextoken.vocabulary.special_tokens import SpecialTokens
from nextoken.vocabulary.vocab import Vocabulary


class VocabularyBuilder:
    """Builds a deterministic Vocabulary ordered by descending frequency then lex order."""

    def __init__(
        self,
        *,
        special_tokens: SpecialTokens | None = None,
        max_size: int | None = None,
        min_frequency: int = 1,
    ) -> None:
        if max_size is not None and max_size < 1:
            raise ValueError("max_size must be >= 1.")
        if min_frequency < 1:
            raise ValueError("min_frequency must be >= 1.")
        self.special_tokens = special_tokens or SpecialTokens()
        self.max_size = max_size
        self.min_frequency = min_frequency

    def build_from_counts(self, counts: Counter[str] | dict[str, int]) -> Vocabulary:
        vocab = Vocabulary(special_tokens=self.special_tokens)
        special_set = set(self.special_tokens.as_list())

        eligible = [
            (token, int(freq))
            for token, freq in counts.items()
            if freq >= self.min_frequency and token not in special_set
        ]
        # Deterministic ordering: highest frequency first, then lexicographical
        eligible.sort(key=lambda item: (-item[1], item[0]))

        remaining = None if self.max_size is None else max(0, self.max_size - len(vocab))
        if remaining is not None:
            eligible = eligible[:remaining]

        for token, freq in eligible:
            vocab.add_token(token, frequency=freq)

        return vocab

    def build_from_tokens(self, tokens: Iterable[str]) -> Vocabulary:
        return self.build_from_counts(Counter(tokens))
