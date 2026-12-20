"""Character-span offset alignment for encoded token sequences."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from nextoken.algorithms.base import BaseTokenizer
from nextoken.algorithms.byte_bpe import BYTE_DECODER, ByteLevelBPETokenizer


@dataclass(frozen=True, slots=True)
class EncodedSequence:
    """Single encoded text with token IDs, optional tokens, attention mask, and offsets."""

    input_ids: list[int]
    attention_mask: list[int]
    tokens: list[str]
    offsets: list[tuple[int, int]] | None = None


def compute_offsets(
    tokenizer: BaseTokenizer,
    text: str,
    tokens: Sequence[str],
) -> list[tuple[int, int]]:
    """Compute half-open `(start_char, end_char)` spans for each token in `text`."""
    if isinstance(tokenizer, ByteLevelBPETokenizer):
        # Build byte_pos -> char_index map covering len(encoded_bytes) + 1
        byte_to_char: list[int] = []
        for char_idx, ch in enumerate(text):
            n_bytes = len(ch.encode("utf-8"))
            byte_to_char.extend([char_idx] * n_bytes)
        byte_to_char.append(len(text))

        offsets: list[tuple[int, int]] = []
        byte_cursor = 0
        max_bytes = len(byte_to_char) - 1
        for tok in tokens:
            n_bytes = sum(1 for ch in tok if ch in BYTE_DECODER)
            start_b = min(byte_cursor, max_bytes)
            end_b = min(byte_cursor + n_bytes, max_bytes)
            offsets.append((byte_to_char[start_b], byte_to_char[end_b]))
            byte_cursor += n_bytes
        return offsets

    offsets = []
    cursor = 0
    for tok in tokens:
        start = cursor
        end = min(cursor + len(tok), len(text))
        offsets.append((start, end))
        cursor = end
    return offsets
