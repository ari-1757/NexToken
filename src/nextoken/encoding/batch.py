"""Batch encoding with dynamic/fixed padding, truncation, and attention masks."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

from nextoken.algorithms.base import BaseTokenizer
from nextoken.encoding.encoder import Encoder
from nextoken.encoding.offsets import EncodedSequence
from nextoken.encoding.padding import PaddingSide, pad_sequence


@dataclass(frozen=True, slots=True)
class BatchEncoding:
    """Rectangular or variable-length batch of encoded sequences."""

    input_ids: list[list[int]]
    attention_mask: list[list[int]]
    offsets: list[list[tuple[int, int]]] | None = None

    def __len__(self) -> int:
        return len(self.input_ids)


def encode_batch(
    tokenizer: BaseTokenizer,
    texts: Iterable[str],
    *,
    add_bos: bool = False,
    add_eos: bool = False,
    return_offsets: bool = False,
    padding: bool = False,
    max_length: int | None = None,
    padding_side: PaddingSide = "right",
) -> BatchEncoding:
    """Encode a batch of texts into token ID lists and attention masks."""
    encoder = Encoder(tokenizer)
    sequences: list[EncodedSequence] = [
        encoder.encode(
            text,
            add_bos=add_bos,
            add_eos=add_eos,
            return_offsets=return_offsets,
            max_length=max_length,
        )
        for text in texts
    ]

    if not sequences:
        return BatchEncoding(
            input_ids=[],
            attention_mask=[],
            offsets=[] if return_offsets else None,
        )

    target_len: int | None = None
    if padding:
        longest = max(len(seq.input_ids) for seq in sequences)
        target_len = max_length if (max_length is not None and max_length < longest) else longest

    input_ids: list[list[int]] = []
    attention_mask: list[list[int]] = []
    offsets_batch: list[list[tuple[int, int]]] | None = [] if return_offsets else None
    pad_id = tokenizer.vocab.pad_id

    for seq in sequences:
        if target_len is not None and len(seq.input_ids) < target_len:
            pad_count = target_len - len(seq.input_ids)
            ids, mask = pad_sequence(
                seq.input_ids,
                target_len,
                pad_id=pad_id,
                padding_side=padding_side,
            )
            input_ids.append(ids)
            attention_mask.append(mask)
            if offsets_batch is not None and seq.offsets is not None:
                pad_offs = [(0, 0)] * pad_count
                offsets_batch.append(
                    seq.offsets + pad_offs if padding_side == "right" else pad_offs + seq.offsets
                )
        else:
            input_ids.append(seq.input_ids)
            attention_mask.append(seq.attention_mask)
            if offsets_batch is not None and seq.offsets is not None:
                offsets_batch.append(seq.offsets)

    return BatchEncoding(
        input_ids=input_ids,
        attention_mask=attention_mask,
        offsets=offsets_batch,
    )
