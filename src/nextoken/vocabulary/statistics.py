"""Descriptive statistics for Vocabulary instances."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import statistics

from nextoken.vocabulary.vocab import Vocabulary


@dataclass(frozen=True, slots=True)
class VocabularyStats:
    """Summary metrics describing a tokenizer vocabulary."""

    size: int
    special_count: int
    regular_count: int
    token_len_min: int
    token_len_max: int
    token_len_mean: float
    token_len_median: float

    def to_dict(self) -> dict[str, int | float]:
        return asdict(self)


def compute_vocabulary_stats(vocab: Vocabulary) -> VocabularyStats:
    special_set = set(vocab.special_tokens.as_list())
    regular_tokens = [tok for tok in vocab.tokens if tok not in special_set]
    lengths = [len(tok) for tok in regular_tokens]

    if not lengths:
        return VocabularyStats(
            size=len(vocab),
            special_count=len(vocab) - len(regular_tokens),
            regular_count=0,
            token_len_min=0,
            token_len_max=0,
            token_len_mean=0.0,
            token_len_median=0.0,
        )

    return VocabularyStats(
        size=len(vocab),
        special_count=len(vocab) - len(regular_tokens),
        regular_count=len(regular_tokens),
        token_len_min=min(lengths),
        token_len_max=max(lengths),
        token_len_mean=round(statistics.fmean(lengths), 2),
        token_len_median=float(statistics.median(lengths)),
    )
