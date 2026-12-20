"""Lossless byte-level Byte Pair Encoding (BPE) tokenizer.

Uses a bijective byte-to-printable-Unicode mapping (GPT-2 style) so every
possible UTF-8 byte sequence (0x00..0xFF) can be encoded and decoded with
0% unknown tokens and 100% exact round-trip accuracy on arbitrary Unicode text.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable
import time
from typing import Any

from nextoken.algorithms.bpe import (
    BPETokenizer,
    DEFAULT_BPE_PATTERN,
    _count_adjacent_pairs,
    _merge_symbols,
)
from nextoken.vocabulary.special_tokens import SpecialTokens
from nextoken.vocabulary.vocab import Vocabulary


def build_byte_encoder() -> dict[int, str]:
    """Build a deterministic bijection from bytes 0..255 to printable Unicode chars."""
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {b: chr(c) for b, c in zip(bs, cs)}


BYTE_ENCODER: dict[int, str] = build_byte_encoder()
BYTE_DECODER: dict[str, int] = {v: k for k, v in BYTE_ENCODER.items()}
_BYTE_ENCODER_TUPLE: tuple[str, ...] = tuple(BYTE_ENCODER[b] for b in range(256))
_ASCII_BYTE_TRANS: dict[int, str] = {b: BYTE_ENCODER[b] for b in range(128)}


def _chunk_to_byte_symbols(chunk: str) -> str:
    if chunk.isascii():
        return chunk.translate(_ASCII_BYTE_TRANS)
    enc = _BYTE_ENCODER_TUPLE
    return "".join(enc[b] for b in chunk.encode("utf-8"))


class ByteLevelBPETokenizer(BPETokenizer):
    """Byte-level BPE tokenizer guaranteeing 0% UNK and exact UTF-8 round-trip."""

    algorithm_name = "byte_bpe"

    def __init__(
        self,
        *,
        vocab_size: int = 8000,
        min_pair_frequency: int = 2,
        pattern: str = DEFAULT_BPE_PATTERN,
        max_cache_size: int = 50_000,
        special_tokens: SpecialTokens | None = None,
    ) -> None:
        super().__init__(
            vocab_size=vocab_size,
            min_pair_frequency=min_pair_frequency,
            pattern=pattern,
            max_cache_size=max_cache_size,
            special_tokens=special_tokens,
        )
        min_required = len(self.special_tokens.as_list()) + 256
        if vocab_size < min_required:
            raise ValueError(
                f"ByteLevelBPETokenizer vocab_size ({vocab_size}) must be >= "
                f"{min_required} (special tokens + 256 base byte tokens)."
            )

    def train(self, texts: Iterable[str]) -> ByteLevelBPETokenizer:
        import heapq
        from collections import defaultdict

        start = time.perf_counter()

        chunk_counts: Counter[str] = Counter()
        num_texts = 0
        total_chars = 0

        for text in texts:
            num_texts += 1
            total_chars += len(text)
            for chunk in self._regex.findall(text):
                chunk_counts[_chunk_to_byte_symbols(chunk)] += 1

        byte_char_counts: Counter[str] = Counter()
        for mapped_chunk, freq in chunk_counts.items():
            for ch in mapped_chunk:
                byte_char_counts[ch] += freq

        # Always register all 256 byte tokens so unseen UTF-8 bytes never become [UNK].
        self.vocab = Vocabulary(special_tokens=self.special_tokens)
        for byte_val in range(256):
            ch = BYTE_ENCODER[byte_val]
            self.vocab.add_token(ch, frequency=byte_char_counts.get(ch, 0))

        words: list[tuple[str, ...]] = []
        freqs: list[int] = []
        word_pair_counts: list[Counter[tuple[str, str]]] = []
        pair_totals: dict[tuple[str, str], int] = defaultdict(int)
        pair_to_words: dict[tuple[str, str], set[int]] = defaultdict(set)

        for word_idx, (mapped_chunk, freq) in enumerate(chunk_counts.items()):
            symbols = tuple(mapped_chunk)
            words.append(symbols)
            freqs.append(freq)
            local_pairs = _count_adjacent_pairs(symbols)
            word_pair_counts.append(local_pairs)
            for pair, count in local_pairs.items():
                pair_totals[pair] += count * freq
                pair_to_words[pair].add(word_idx)

        heap: list[tuple[int, tuple[str, str]]] = [
            (-total, pair)
            for pair, total in pair_totals.items()
            if total >= self.min_pair_frequency
        ]
        heapq.heapify(heap)

        merges: list[tuple[str, str]] = []
        max_new_merges = max(0, self.target_vocab_size - len(self.vocab))

        while len(merges) < max_new_merges and heap:
            neg_freq, pair = heapq.heappop(heap)
            current_freq = pair_totals.get(pair, 0)
            if current_freq < self.min_pair_frequency or -neg_freq != current_freq:
                continue

            merged_token = pair[0] + pair[1]
            merges.append(pair)
            self.vocab.add_token(merged_token, frequency=current_freq)

            affected_words = list(pair_to_words.get(pair, ()))
            touched_pairs: set[tuple[str, str]] = set()

            for word_idx in affected_words:
                old_symbols = words[word_idx]
                old_pairs = word_pair_counts[word_idx]
                if pair not in old_pairs:
                    continue

                new_symbols = _merge_symbols(old_symbols, pair, merged_token)
                if new_symbols == old_symbols:
                    continue

                word_freq = freqs[word_idx]
                for old_pair, old_count in old_pairs.items():
                    pair_totals[old_pair] -= old_count * word_freq
                    if pair_totals[old_pair] <= 0:
                        pair_totals.pop(old_pair, None)
                    word_set = pair_to_words.get(old_pair)
                    if word_set is not None:
                        word_set.discard(word_idx)
                        if not word_set:
                            pair_to_words.pop(old_pair, None)
                    touched_pairs.add(old_pair)

                new_pairs = _count_adjacent_pairs(new_symbols)
                words[word_idx] = new_symbols
                word_pair_counts[word_idx] = new_pairs

                for new_pair, new_count in new_pairs.items():
                    pair_totals[new_pair] += new_count * word_freq
                    pair_to_words[new_pair].add(word_idx)
                    touched_pairs.add(new_pair)

            for touched in touched_pairs:
                updated_freq = pair_totals.get(touched, 0)
                if updated_freq >= self.min_pair_frequency:
                    heapq.heappush(heap, (-updated_freq, touched))

        self._set_merges(merges)
        self.is_trained = True
        self.training_metadata = {
            "documents": num_texts,
            "total_chars": total_chars,
            "unique_chunks": len(chunk_counts),
            "base_byte_tokens": 256,
            "merges_learned": len(merges),
            "vocab_size": len(self.vocab),
            "target_vocab_size": self.target_vocab_size,
            "min_pair_frequency": self.min_pair_frequency,
            "training_time_seconds": round(time.perf_counter() - start, 4),
        }
        return self

    def tokenize(self, text: str) -> list[str]:
        tokens: list[str] = []
        cache = self._encode_cache
        max_cache = self.max_cache_size
        encode_chunk = self._encode_chunk
        for chunk in self._regex.findall(text):
            cached = cache.get(chunk)
            if cached is not None:
                tokens.extend(cached)
            else:
                mapped = _chunk_to_byte_symbols(chunk)
                result = encode_chunk(mapped)
                if len(cache) < max_cache:
                    cache[chunk] = result
                tokens.extend(result)
        return tokens

    def encode(
        self,
        text: str,
        *,
        add_bos: bool = False,
        add_eos: bool = False,
    ) -> list[int]:
        ids: list[int] = [self.vocab.bos_id] if add_bos else []
        id_cache = self._encode_id_cache
        max_cache = self.max_cache_size
        token_to_id = self.vocab._token_to_id
        unk_id = self.vocab.unk_id
        encode_chunk = self._encode_chunk

        for chunk in self._regex.findall(text):
            cached_ids = id_cache.get(chunk)
            if cached_ids is not None:
                ids.extend(cached_ids)
            else:
                mapped = _chunk_to_byte_symbols(chunk)
                chunk_ids = [token_to_id.get(tok, unk_id) for tok in encode_chunk(mapped)]
                if len(id_cache) < max_cache:
                    id_cache[chunk] = chunk_ids
                ids.extend(chunk_ids)

        if add_eos:
            ids.append(self.vocab.eos_id)
        return ids

    def decode_tokens(self, tokens: Iterable[str]) -> str:
        """Decode byte-level string tokens back to UTF-8 text."""
        raw_bytes = bytearray()
        for token in tokens:
            for ch in token:
                byte_val = BYTE_DECODER.get(ch)
                if byte_val is not None:
                    raw_bytes.append(byte_val)
        return raw_bytes.decode("utf-8", errors="replace")

    def decode(
        self,
        token_ids: Iterable[int],
        *,
        skip_special_tokens: bool = True,
    ) -> str:
        special_ids = self.vocab.special_ids
        if skip_special_tokens:
            byte_buf = bytearray()
            for token_id in token_ids:
                if token_id in special_ids:
                    continue
                token = self.vocab.id_to_token(token_id)
                for ch in token:
                    byte_val = BYTE_DECODER.get(ch)
                    if byte_val is not None:
                        byte_buf.append(byte_val)
            return byte_buf.decode("utf-8", errors="replace")

        parts: list[str] = []
        byte_buf = bytearray()
        for token_id in token_ids:
            if token_id in special_ids:
                if byte_buf:
                    parts.append(byte_buf.decode("utf-8", errors="replace"))
                    byte_buf.clear()
                parts.append(self.vocab.id_to_token(token_id))
            else:
                token = self.vocab.id_to_token(token_id)
                for ch in token:
                    byte_val = BYTE_DECODER.get(ch)
                    if byte_val is not None:
                        byte_buf.append(byte_val)
        if byte_buf:
            parts.append(byte_buf.decode("utf-8", errors="replace"))
        return "".join(parts)
