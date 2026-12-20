"""Lossless Byte Pair Encoding (BPE) tokenizer with indexed heap-based training."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Iterable
import heapq
import re
import time
from typing import Any

from nextoken.algorithms.base import BaseTokenizer
from nextoken.vocabulary.special_tokens import SpecialTokens
from nextoken.vocabulary.vocab import Vocabulary

# Provably total partition over Unicode:
# letters | digits | punctuation/symbols | underscores | remaining whitespace.
# Attaches an optional single leading ASCII space to non-whitespace chunks for better compression.
DEFAULT_BPE_PATTERN = r" ?[^\W\d_]+| ?\d+| ?[^\s\w_]+| ?_+|\s+"


def _count_adjacent_pairs(symbols: tuple[str, ...]) -> Counter[tuple[str, str]]:
    counts: Counter[tuple[str, str]] = Counter()
    for i in range(len(symbols) - 1):
        counts[(symbols[i], symbols[i + 1])] += 1
    return counts


def _merge_symbols(
    symbols: tuple[str, ...],
    pair: tuple[str, str],
    merged: str,
) -> tuple[str, ...]:
    left, right = pair
    out: list[str] = []
    i = 0
    length = len(symbols)
    while i < length:
        if i + 1 < length and symbols[i] == left and symbols[i + 1] == right:
            out.append(merged)
            i += 2
        else:
            out.append(symbols[i])
            i += 1
    return tuple(out)


class BPETokenizer(BaseTokenizer):
    """Subword BPE tokenizer trained with unique-chunk aggregation and incremental updates."""

    algorithm_name = "bpe"

    def __init__(
        self,
        *,
        vocab_size: int = 8000,
        min_pair_frequency: int = 2,
        pattern: str = DEFAULT_BPE_PATTERN,
        max_cache_size: int = 50_000,
        special_tokens: SpecialTokens | None = None,
    ) -> None:
        super().__init__(special_tokens=special_tokens)
        if vocab_size < len(self.special_tokens.as_list()):
            raise ValueError(
                f"vocab_size ({vocab_size}) must be >= number of special tokens "
                f"({len(self.special_tokens.as_list())})."
            )
        if min_pair_frequency < 1:
            raise ValueError("min_pair_frequency must be >= 1.")

        self.target_vocab_size = vocab_size
        self.min_pair_frequency = min_pair_frequency
        self.pattern = pattern
        self.max_cache_size = max_cache_size
        self._regex = re.compile(pattern)

        self.merges: list[tuple[str, str]] = []
        self._merge_ranks: dict[tuple[str, str], int] = {}
        self._encode_cache: dict[str, list[str]] = {}
        self._encode_id_cache: dict[str, list[int]] = {}

    def _set_merges(self, merges: list[tuple[str, str]]) -> None:
        self.merges = list(merges)
        self._merge_ranks = {pair: rank for rank, pair in enumerate(self.merges)}
        self._encode_cache.clear()
        self._encode_id_cache.clear()

    def pretokenize(self, text: str) -> list[str]:
        """Split text into lossless chunks preserving all whitespace and Unicode."""
        return self._regex.findall(text)

    def train(self, texts: Iterable[str]) -> BPETokenizer:
        start = time.perf_counter()

        chunk_counts: Counter[str] = Counter()
        char_counts: Counter[str] = Counter()
        num_texts = 0
        total_chars = 0

        for text in texts:
            num_texts += 1
            total_chars += len(text)
            for chunk in self._regex.findall(text):
                chunk_counts[chunk] += 1

        for chunk, freq in chunk_counts.items():
            for ch in chunk:
                char_counts[ch] += freq

        # Build initial vocabulary: special tokens + sorted unique characters
        self.vocab = Vocabulary(special_tokens=self.special_tokens)
        special_set = set(self.special_tokens.as_list())
        for ch, freq in sorted(char_counts.items(), key=lambda item: (-item[1], item[0])):
            if ch not in special_set:
                self.vocab.add_token(ch, frequency=freq)

        # Prepare unique word symbol sequences, pair counts, and inverted index
        words: list[tuple[str, ...]] = []
        freqs: list[int] = []
        word_pair_counts: list[Counter[tuple[str, str]]] = []
        pair_totals: dict[tuple[str, str], int] = defaultdict(int)
        pair_to_words: dict[tuple[str, str], set[int]] = defaultdict(set)

        for word_idx, (chunk, freq) in enumerate(chunk_counts.items()):
            symbols = tuple(chunk)
            words.append(symbols)
            freqs.append(freq)
            local_pairs = _count_adjacent_pairs(symbols)
            word_pair_counts.append(local_pairs)
            for pair, count in local_pairs.items():
                pair_totals[pair] += count * freq
                pair_to_words[pair].add(word_idx)

        # Max-heap using negated frequency with deterministic lexicographical tie-breaking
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
                continue  # Stale heap entry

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

                # Remove old pair contributions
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

                # Add new pair contributions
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
            "unique_chars_seen": len(char_counts),
            "merges_learned": len(merges),
            "vocab_size": len(self.vocab),
            "target_vocab_size": self.target_vocab_size,
            "min_pair_frequency": self.min_pair_frequency,
            "training_time_seconds": round(time.perf_counter() - start, 4),
        }
        return self

    def _encode_chunk(self, chunk: str) -> list[str]:
        cached = self._encode_cache.get(chunk)
        if cached is not None:
            return cached

        symbols: list[str] = list(chunk)
        if len(symbols) <= 1 or not self._merge_ranks:
            result = symbols
        else:
            ranks = self._merge_ranks
            while len(symbols) >= 2:
                best_pair: tuple[str, str] | None = None
                best_rank: int | None = None
                for i in range(len(symbols) - 1):
                    pair = (symbols[i], symbols[i + 1])
                    rank = ranks.get(pair)
                    if rank is not None and (best_rank is None or rank < best_rank):
                        best_rank = rank
                        best_pair = pair
                if best_pair is None:
                    break
                left, right = best_pair
                merged = left + right
                new_symbols: list[str] = []
                i = 0
                length = len(symbols)
                while i < length:
                    if i + 1 < length and symbols[i] == left and symbols[i + 1] == right:
                        new_symbols.append(merged)
                        i += 2
                    else:
                        new_symbols.append(symbols[i])
                        i += 1
                symbols = new_symbols
            result = symbols

        if len(self._encode_cache) < self.max_cache_size:
            self._encode_cache[chunk] = result
        return result

    def tokenize(self, text: str) -> list[str]:
        tokens: list[str] = []
        cache = self._encode_cache
        encode_chunk = self._encode_chunk
        for chunk in self._regex.findall(text):
            cached = cache.get(chunk)
            if cached is not None:
                tokens.extend(cached)
            else:
                tokens.extend(encode_chunk(chunk))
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
                chunk_ids = [token_to_id.get(tok, unk_id) for tok in encode_chunk(chunk)]
                if len(id_cache) < max_cache:
                    id_cache[chunk] = chunk_ids
                ids.extend(chunk_ids)

        if add_eos:
            ids.append(self.vocab.eos_id)
        return ids

    def get_merges(self) -> list[tuple[str, str]]:
        return list(self.merges)

    def get_config(self) -> dict[str, Any]:
        config = super().get_config()
        config.update(
            {
                "vocab_size": self.target_vocab_size,
                "min_pair_frequency": self.min_pair_frequency,
                "pattern": self.pattern,
                "max_cache_size": self.max_cache_size,
            }
        )
        return config
