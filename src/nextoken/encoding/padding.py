"""Padding and truncation utilities for token ID sequences."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

PaddingSide = Literal["right", "left"]


def truncate_sequence(
    ids: list[int],
    max_length: int,
    *,
    tokens: list[str] | None = None,
    offsets: list[tuple[int, int]] | None = None,
) -> tuple[list[int], list[str] | None, list[tuple[int, int]] | None]:
    """Truncate sequence components to at most `max_length` items."""
    if max_length < 0:
        raise ValueError("max_length must be non-negative.")
    return (
        ids[:max_length],
        tokens[:max_length] if tokens is not None else None,
        offsets[:max_length] if offsets is not None else None,
    )


def pad_sequence(
    ids: Sequence[int],
    target_length: int,
    *,
    pad_id: int,
    padding_side: PaddingSide = "right",
) -> tuple[list[int], list[int]]:
    """Pad `ids` to `target_length` and return `(padded_ids, attention_mask)`."""
    if padding_side not in ("right", "left"):
        raise ValueError(f"padding_side must be 'right' or 'left', got {padding_side!r}.")
    current_len = len(ids)
    if current_len >= target_length:
        trimmed = list(ids[:target_length])
        return trimmed, [1] * len(trimmed)

    pad_count = target_length - current_len
    if padding_side == "right":
        return list(ids) + [pad_id] * pad_count, [1] * current_len + [0] * pad_count
    return [pad_id] * pad_count + list(ids), [0] * pad_count + [1] * current_len
