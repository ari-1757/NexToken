"""WordPiece tokenizer with likelihood-oriented pair scoring and longest-match encoding."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
import re
import time
from typing import Any

from nextoken.algorithms.base import BaseTokenizer
from nextoken.algorithms.word import DEFAULT_WORD_PATTERN
from nextoken.vocabulary.special_tokens import SpecialTokens
from nextoken.vocabulary.vocab import Vocabulary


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


def _count_adjacent_pairs(symbols: tuple[str, ...]) -> Counter[tuple[str, str]]:
    counts: Counter[tuple[str, str]] = Counter()
    for i in range(len(symbols) - 1):
        counts[(symbols[i], symbols[i + 1])] += 1
    return counts


class WordPieceTokenizer(BaseTokenizer):
    """Subword WordPiece tokenizer maximizing `freq(a, b) / (freq(a) * freq(b))`.

    Uses a continuation prefix (default `"##"`) for non-initial subword pieces
    while preserving whitespace tokens directly for accurate reconstruction.
    """

    algorithm_name = "wordpiece"

    def __init__(
        self,
        *,
        vocab_size: int = 8000,
        min_pair_frequency: int = 2,
        continuation_prefix: str = "##",
        pattern: str = DEFAULT_WORD_PATTERN,
        max_input_chars_per_word: int = 200,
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
        self.continuation_prefix = continuation_prefix
        self.pattern = pattern
        self.max_input_chars_per_word = max_input_chars_per_word
        self.max_cache_size = max_cache_size
        self._regex = re.compile(pattern)
        self._encode_cache: dict[str, list[str]] = {}

    def _split_chunk_to_symbols(self, chunk: str) -> tuple[str, ...]:
        if chunk.isspace() or len(chunk) == 1:
            return (chunk,)
        prefix = self.continuation_prefix
        return (chunk[0],) + tuple(f"{prefix}{ch}" for ch in chunk[1:])

    def _combine_symbols(self, left: str, right: str) -> str:
        prefix = self.continuation_prefix
        if prefix and right.startswith(prefix):
            return left + right[len(prefix) :]
        return left + right

    def train(self, texts: Iterable[str]) -> WordPieceTokenizer:
        start = time.perf_counter()

        chunk_counts: Counter[str] = Counter()
        num_texts = 0
        total_chars = 0

        for text in texts:
            num_texts += 1
            total_chars += len(text)
            for chunk in self._regex.findall(text):
                chunk_counts[chunk] += 1

        # Separate whitespace chunks (stored directly, not merged) from word/punct chunks.
        ws_counts: Counter[str] = Counter()
        words: list[tuple[str, ...]] = []
        freqs: list[int] = []
        token_counts: dict[str, int] = defaultdict(int)
        word_pair_counts: list[Counter[tuple[str, str]]] = []
        pair_counts: dict[tuple[str, str], int] = defaultdict(int)
        pair_to_words: dict[tuple[str, str], set[int]] = defaultdict(set)

        for chunk, freq in chunk_counts.items():
            if chunk.isspace():
                ws_counts[chunk] += freq
                continue
            symbols = self._split_chunk_to_symbols(chunk)
            word_idx = len(words)
            words.append(symbols)
            freqs.append(freq)
            for sym in symbols:
                token_counts[sym] += freq
            local_pairs = _count_adjacent_pairs(symbols)
            word_pair_counts.append(local_pairs)
            for pair, count in local_pairs.items():
                pair_counts[pair] += count * freq
                pair_to_words[pair].add(word_idx)

        # Register special tokens, base symbols, and most frequent whitespace tokens
        self.vocab = Vocabulary(special_tokens=self.special_tokens)
        special_set = set(self.special_tokens.as_list())

        for sym, freq in sorted(token_counts.items(), key=lambda item: (-item[1], item[0])):
            if sym not in special_set:
                self.vocab.add_token(sym, frequency=freq)

        for ws, freq in sorted(ws_counts.items(), key=lambda item: (-item[1], item[0])):
            if len(self.vocab) >= self.target_vocab_size:
                break
            if ws not in special_set:
                self.vocab.add_token(ws, frequency=freq)

        merges_performed = 0
        while len(self.vocab) < self.target_vocab_size and pair_counts:
            best_pair: tuple[str, str] | None = None
            best_score = -1.0

            for pair, p_freq in pair_counts.items():
                if p_freq < self.min_pair_frequency:
                    continue
                left_freq = token_counts.get(pair[0], 0)
                right_freq = token_counts.get(pair[1], 0)
                if left_freq <= 0 or right_freq <= 0:
                    continue
                score = p_freq / (left_freq * right_freq)
                if score > best_score or (
                    score == best_score and best_pair is not None and pair < best_pair
                ):
                    best_score = score
                    best_pair = pair

            if best_pair is None:
                break

            merged_token = self._combine_symbols(best_pair[0], best_pair[1])
            merged_freq = pair_counts[best_pair]
            self.vocab.add_token(merged_token, frequency=merged_freq)
            merges_performed += 1

            affected = list(pair_to_words.get(best_pair, ()))
            for word_idx in affected:
                old_symbols = words[word_idx]
                old_pairs = word_pair_counts[word_idx]
                if best_pair not in old_pairs:
                    continue

                new_symbols = _merge_symbols(old_symbols, best_pair, merged_token)
                if new_symbols == old_symbols:
                    continue

                word_freq = freqs[word_idx]
                for sym in old_symbols:
                    token_counts[sym] -= word_freq
                for sym in new_symbols:
                    token_counts[sym] += word_freq

                for old_pair, old_count in old_pairs.items():
                    pair_counts[old_pair] -= old_count * word_freq
                    if pair_counts[old_pair] <= 0:
                        pair_counts.pop(old_pair, None)
                    wset = pair_to_words.get(old_pair)
                    if wset is not None:
                        wset.discard(word_idx)
                        if not wset:
                            pair_to_words.pop(old_pair, None)

                new_pairs = _count_adjacent_pairs(new_symbols)
                words[word_idx] = new_symbols
                word_pair_counts[word_idx] = new_pairs

                for new_pair, new_count in new_pairs.items():
                    pair_counts[new_pair] += new_count * word_freq
                    pair_to_words[new_pair].add(word_idx)

        self._encode_cache.clear()
        self.is_trained = True
        self.training_metadata = {
            "documents": num_texts,
            "total_chars": total_chars,
            "unique_chunks": len(chunk_counts),
            "merges_performed": merges_performed,
            "vocab_size": len(self.vocab),
            "target_vocab_size": self.target_vocab_size,
            "min_pair_frequency": self.min_pair_frequency,
            "continuation_prefix": self.continuation_prefix,
            "training_time_seconds": round(time.perf_counter() - start, 4),
        }
        return self

    def _encode_word(self, word: str) -> list[str]:
        cached = self._encode_cache.get(word)
        if cached is not None:
            return cached

        if word.isspace():
            result = [word] if self.vocab.has_token(word) else list(word)
        elif len(word) > self.max_input_chars_per_word:
            result = [self.special_tokens.unk]
        else:
            prefix = self.continuation_prefix
            start = 0
            length = len(word)
            sub_tokens: list[str] = []
            is_bad = False

            while start < length:
                end = length
                cur_substr: str | None = None
                while start < end:
                    substr = word[start:end]
                    if start > 0:
                        substr = f"{prefix}{substr}"
                    if self.vocab.has_token(substr):
                        cur_substr = substr
                        break
                    end -= 1
                if cur_substr is None:
                    is_bad = True
                    break
                sub_tokens.append(cur_substr)
                start = end

            result = [self.special_tokens.unk] if is_bad else sub_tokens

        if len(self._encode_cache) < self.max_cache_size:
            self._encode_cache[word] = result
        return result

    def tokenize(self, text: str) -> list[str]:
        tokens: list[str] = []
        for chunk in self._regex.findall(text):
            tokens.extend(self._encode_word(chunk))
        return tokens

    def decode(
        self,
        token_ids: Sequence[int],
        *,
        skip_special_tokens: bool = True,
    ) -> str:
        special_ids = self.vocab.special_ids
        prefix = self.continuation_prefix
        pieces: list[str] = []
        for token_id in token_ids:
            if skip_special_tokens and token_id in special_ids:
                continue
            tok = self.vocab.id_to_token(token_id)
            if prefix and tok.startswith(prefix) and pieces:
                pieces.append(tok[len(prefix) :])
            else:
                pieces.append(tok)
        return "".join(pieces)

    def get_config(self) -> dict[str, Any]:
        config = super().get_config()
        config.update(
            {
                "vocab_size": self.target_vocab_size,
                "min_pair_frequency": self.min_pair_frequency,
                "continuation_prefix": self.continuation_prefix,
                "pattern": self.pattern,
                "max_input_chars_per_word": self.max_input_chars_per_word,
                "max_cache_size": self.max_cache_size,
            }
        )
        return config
