"""Decoding engine for reconstructing text from token ID sequences."""

from __future__ import annotations

from collections.abc import Iterable, Sequence

from nextoken.algorithms.base import BaseTokenizer
from nextoken.encoding.batch import BatchEncoding
from nextoken.encoding.offsets import EncodedSequence


class Decoder:
    """Decodes individual ID lists, EncodedSequence, or BatchEncoding objects."""

    def __init__(self, tokenizer: BaseTokenizer) -> None:
        self.tokenizer = tokenizer

    def decode(
        self,
        data: Sequence[int] | EncodedSequence,
        *,
        skip_special_tokens: bool = True,
    ) -> str:
        ids = data.input_ids if isinstance(data, EncodedSequence) else data
        return self.tokenizer.decode(ids, skip_special_tokens=skip_special_tokens)

    def decode_batch(
        self,
        batch: Iterable[Sequence[int]] | BatchEncoding,
        *,
        skip_special_tokens: bool = True,
    ) -> list[str]:
        rows = batch.input_ids if isinstance(batch, BatchEncoding) else batch
        return self.tokenizer.decode_batch(rows, skip_special_tokens=skip_special_tokens)
