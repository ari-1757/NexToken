"""High-level encoding engine wrapping any NexToken BaseTokenizer."""

from __future__ import annotations

from nextoken.algorithms.base import BaseTokenizer
from nextoken.encoding.offsets import EncodedSequence, compute_offsets
from nextoken.encoding.padding import PaddingSide, pad_sequence, truncate_sequence


class Encoder:
    """Converts text into structured token ID sequences with optional special tokens and offsets."""

    def __init__(self, tokenizer: BaseTokenizer) -> None:
        self.tokenizer = tokenizer

    def encode(
        self,
        text: str,
        *,
        add_bos: bool = False,
        add_eos: bool = False,
        return_offsets: bool = False,
        max_length: int | None = None,
        pad_to_length: int | None = None,
        padding_side: PaddingSide = "right",
    ) -> EncodedSequence:
        tokens = self.tokenizer.tokenize(text)
        ids = [self.tokenizer.vocab.token_to_id(tok) for tok in tokens]
        offsets = compute_offsets(self.tokenizer, text, tokens) if return_offsets else None

        if add_bos:
            tokens.insert(0, self.tokenizer.special_tokens.bos)
            ids.insert(0, self.tokenizer.vocab.bos_id)
            if offsets is not None:
                offsets.insert(0, (0, 0))

        if add_eos:
            tokens.append(self.tokenizer.special_tokens.eos)
            ids.append(self.tokenizer.vocab.eos_id)
            if offsets is not None:
                offsets.append((len(text), len(text)))

        if max_length is not None and len(ids) > max_length:
            ids, tokens_opt, offsets = truncate_sequence(
                ids, max_length, tokens=tokens, offsets=offsets
            )
            tokens = tokens_opt if tokens_opt is not None else []

        if pad_to_length is not None and len(ids) < pad_to_length:
            pad_count = pad_to_length - len(ids)
            ids, attention_mask = pad_sequence(
                ids,
                pad_to_length,
                pad_id=self.tokenizer.vocab.pad_id,
                padding_side=padding_side,
            )
            pad_toks = [self.tokenizer.special_tokens.pad] * pad_count
            pad_offs = [(0, 0)] * pad_count
            if padding_side == "right":
                tokens = tokens + pad_toks
                if offsets is not None:
                    offsets = offsets + pad_offs
            else:
                tokens = pad_toks + tokens
                if offsets is not None:
                    offsets = pad_offs + offsets
        else:
            attention_mask = [1] * len(ids)

        return EncodedSequence(
            input_ids=ids,
            attention_mask=attention_mask,
            tokens=tokens,
            offsets=offsets,
        )
