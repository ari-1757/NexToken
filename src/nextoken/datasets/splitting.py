"""Reproducible document-level train/validation/test splitting."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import math
import random


@dataclass(frozen=True, slots=True)
class SplitResult:
    """Document lists partitioned into train, validation, and test sets."""

    train: list[str]
    validation: list[str]
    test: list[str]


def split_documents(
    documents: Sequence[str],
    *,
    train_ratio: float = 0.90,
    val_ratio: float = 0.05,
    test_ratio: float = 0.05,
    seed: int = 42,
) -> SplitResult:
    """Shuffle and partition whole documents deterministically without leakage."""
    for name, value in (
        ("train_ratio", train_ratio),
        ("val_ratio", val_ratio),
        ("test_ratio", test_ratio),
    ):
        if value < 0.0 or value > 1.0:
            raise ValueError(f"{name} must be between 0.0 and 1.0, got {value}.")

    total_ratio = train_ratio + val_ratio + test_ratio
    if not math.isclose(total_ratio, 1.0, rel_tol=0.0, abs_tol=1e-6):
        raise ValueError(
            f"Split ratios must sum to 1.0, got {total_ratio:.6f}."
        )

    n = len(documents)
    indices = list(range(n))
    rng = random.Random(seed)
    rng.shuffle(indices)

    train_end = int(round(n * train_ratio))
    val_end = train_end + int(round(n * val_ratio))
    train_end = min(train_end, n)
    val_end = min(max(val_end, train_end), n)

    train = [documents[i] for i in indices[:train_end]]
    validation = [documents[i] for i in indices[train_end:val_end]]
    test = [documents[i] for i in indices[val_end:]]
    return SplitResult(train=train, validation=validation, test=test)
