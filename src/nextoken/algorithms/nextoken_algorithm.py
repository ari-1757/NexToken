"""NexToken Adaptive Merge (NAM) experimental byte-level tokenizer.

Implements a configurable, ablatable multi-factor merge objective over the
lossless byte-level alphabet (0% UNK, 100% UTF-8 round-trip):

    Score(a, b) = alpha * F(a, b) + beta * C(a, b) + gamma * U(a, b) - delta * P(a, b)

Where:
  - F(a, b): normalized pair frequency (linear or log-scaled within candidate pool)
  - C(a, b): contextual consistency / chunk-type dispersion across distinct chunks
  - U(a, b): estimated vocabulary utility via bounded positive PMI cohesion
  - P(a, b): undesirable merge penalty (overlong tokens, singleton chunks, category mixing)

Setting alpha=1, beta=0, gamma=0, delta=0 reproduces ByteLevelBPETokenizer exactly.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Iterable
import heapq
import math
import time
from typing import Any

from nextoken.algorithms.bpe import (
    DEFAULT_BPE_PATTERN,
    _count_adjacent_pairs,
    _merge_symbols,
)
from nextoken.algorithms.byte_bpe import (
    BYTE_DECODER,
    BYTE_ENCODER,
    ByteLevelBPETokenizer,
    _chunk_to_byte_symbols,
)
from nextoken.vocabulary.special_tokens import SpecialTokens
from nextoken.vocabulary.vocab import Vocabulary


def _byte_char_class(token: str) -> str:
    """Coarse category of a byte-encoded token for boundary-mixing penalties."""
    raw = bytes(BYTE_DECODER[ch] for ch in token if ch in BYTE_DECODER)
    try:
        decoded = raw.decode("utf-8")
    except UnicodeDecodeError:
        return "bytes"
    if not decoded:
        return "empty"
    if decoded.isspace():
        return "space"
    # Ignore a single leading ASCII space attached by DEFAULT_BPE_PATTERN
    core = decoded[1:] if len(decoded) > 1 and decoded[0] == " " else decoded
    if all(ch.isalpha() for ch in core):
        return "alpha"
    if all(ch.isdigit() for ch in core):
        return "digit"
    if all(not ch.isalnum() and not ch.isspace() for ch in core):
        return "punct"
    return "mixed"


class NAMTokenizer(ByteLevelBPETokenizer):
    """Experimental NexToken Adaptive Merge (NAM) tokenizer."""

    algorithm_name = "nam"

    def __init__(
        self,
        *,
        vocab_size: int = 8000,
        min_pair_frequency: int = 2,
        alpha: float = 0.55,
        beta: float = 0.20,
        gamma: float = 0.15,
        delta: float = 0.10,
        candidate_pool_size: int = 256,
        max_merged_bytes: int = 12,
        penalize_category_mix: bool = True,
        freq_scale: str = "log",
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
        if candidate_pool_size < 1:
            raise ValueError("candidate_pool_size must be >= 1.")
        if max_merged_bytes < 2:
            raise ValueError("max_merged_bytes must be >= 2.")
        if freq_scale not in ("linear", "log"):
            raise ValueError(f"freq_scale must be 'linear' or 'log', got {freq_scale!r}.")

        self.alpha = float(alpha)
        self.beta = float(beta)
        self.gamma = float(gamma)
        self.delta = float(delta)
        self.candidate_pool_size = int(candidate_pool_size)
        self.max_merged_bytes = int(max_merged_bytes)
        self.penalize_category_mix = bool(penalize_category_mix)
        self.freq_scale = freq_scale

    def _score_pair(
        self,
        pair: tuple[str, str],
        pair_freq: int,
        dispersion: int,
        *,
        max_freq: int,
        max_dispersion: int,
        total_symbols: int,
        symbol_counts: dict[str, int],
    ) -> float:
        left, right = pair

        # 1) Frequency term F(a, b) in [0, 1]
        if self.freq_scale == "log":
            f_term = math.log1p(pair_freq) / math.log1p(max(max_freq, 1))
        else:
            f_term = pair_freq / max(max_freq, 1)

        # 2) Contextual consistency / word-type dispersion C(a, b) in [0, 1]
        if self.beta != 0.0:
            c_term = math.log1p(dispersion) / math.log1p(max(max_dispersion, 1))
        else:
            c_term = 0.0

        # 3) Estimated vocabulary utility U(a, b): bounded positive PMI cohesion in [0, 1]
        if self.gamma != 0.0:
            lf = symbol_counts.get(left, 1)
            rf = symbol_counts.get(right, 1)
            denom = max(lf * rf, 1)
            ratio = (pair_freq * max(total_symbols, 1)) / denom
            if ratio > 1.0 and total_symbols > 1:
                u_term = min(1.0, math.log(ratio) / math.log(total_symbols))
            else:
                u_term = 0.0
        else:
            u_term = 0.0

        # 4) Undesirable merge penalty P(a, b) >= 0
        penalty = 0.0
        if self.delta != 0.0:
            merged_len = len(left) + len(right)
            if merged_len > self.max_merged_bytes:
                penalty += min(1.0, (merged_len - self.max_merged_bytes) / self.max_merged_bytes)
            if dispersion <= 1:
                penalty += 0.5
            if self.penalize_category_mix:
                cls_l = _byte_char_class(left)
                cls_r = _byte_char_class(right)
                if (cls_l == "alpha" and cls_r in {"digit", "punct"}) or (
                    cls_r == "alpha" and cls_l in {"digit", "punct"}
                ):
                    penalty += 0.35

        return (
            self.alpha * f_term
            + self.beta * c_term
            + self.gamma * u_term
            - self.delta * penalty
        )

    def train(self, texts: Iterable[str]) -> NAMTokenizer:
        start = time.perf_counter()

        chunk_counts: Counter[str] = Counter()
        num_texts = 0
        total_chars = 0

        for text in texts:
            num_texts += 1
            total_chars += len(text)
            for chunk in self._regex.findall(text):
                chunk_counts[_chunk_to_byte_symbols(chunk)] += 1

        symbol_counts: dict[str, int] = defaultdict(int)
        total_symbols = 0
        for mapped_chunk, freq in chunk_counts.items():
            total_symbols += len(mapped_chunk) * freq
            for ch in mapped_chunk:
                symbol_counts[ch] += freq

        self.vocab = Vocabulary(special_tokens=self.special_tokens)
        for byte_val in range(256):
            ch = BYTE_ENCODER[byte_val]
            self.vocab.add_token(ch, frequency=symbol_counts.get(ch, 0))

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
        pure_freq_mode = (self.beta == 0.0 and self.gamma == 0.0 and self.delta == 0.0)
        score_sum = 0.0

        while len(merges) < max_new_merges and heap:
            # Pop up to candidate_pool_size valid distinct pairs from the frequency heap
            pool_size = 1 if pure_freq_mode else self.candidate_pool_size
            candidates: list[tuple[int, tuple[str, str]]] = []
            seen_candidates: set[tuple[str, str]] = set()

            while heap and len(candidates) < pool_size:
                neg_freq, pair = heapq.heappop(heap)
                if pair in seen_candidates:
                    continue
                current_freq = pair_totals.get(pair, 0)
                if current_freq < self.min_pair_frequency or -neg_freq != current_freq:
                    continue
                seen_candidates.add(pair)
                candidates.append((current_freq, pair))

            if not candidates:
                break

            if len(candidates) == 1:
                chosen_freq, chosen_pair = candidates[0]
                chosen_score = self.alpha
            else:
                max_freq = max(c_freq for c_freq, _ in candidates)
                dispersions = {
                    pair: len(pair_to_words.get(pair, ())) for _, pair in candidates
                }
                max_disp = max(dispersions.values(), default=1)

                best_tuple: tuple[float, int, tuple[str, str]] | None = None
                for c_freq, pair in candidates:
                    s = self._score_pair(
                        pair,
                        c_freq,
                        dispersions[pair],
                        max_freq=max_freq,
                        max_dispersion=max_disp,
                        total_symbols=total_symbols,
                        symbol_counts=symbol_counts,
                    )
                    # Deterministic tie-break: higher score, higher freq, lex smaller pair
                    if best_tuple is None or (s > best_tuple[0]) or (
                        s == best_tuple[0]
                        and (c_freq > best_tuple[1] or (c_freq == best_tuple[1] and pair < best_tuple[2]))
                    ):
                        best_tuple = (s, c_freq, pair)

                assert best_tuple is not None
                chosen_score, chosen_freq, chosen_pair = best_tuple

            # Return unchosen candidates back to the heap
            for c_freq, pair in candidates:
                if pair != chosen_pair:
                    heapq.heappush(heap, (-c_freq, pair))

            merged_token = chosen_pair[0] + chosen_pair[1]
            merges.append(chosen_pair)
            score_sum += chosen_score
            self.vocab.add_token(merged_token, frequency=chosen_freq)

            affected_words = list(pair_to_words.get(chosen_pair, ()))
            touched_pairs: set[tuple[str, str]] = set()

            for word_idx in affected_words:
                old_symbols = words[word_idx]
                old_pairs = word_pair_counts[word_idx]
                if chosen_pair not in old_pairs:
                    continue

                new_symbols = _merge_symbols(old_symbols, chosen_pair, merged_token)
                if new_symbols == old_symbols:
                    continue

                word_freq = freqs[word_idx]
                total_symbols += (len(new_symbols) - len(old_symbols)) * word_freq

                for sym in old_symbols:
                    symbol_counts[sym] -= word_freq
                for sym in new_symbols:
                    symbol_counts[sym] += word_freq

                for old_pair, old_count in old_pairs.items():
                    pair_totals[old_pair] -= old_count * word_freq
                    if pair_totals[old_pair] <= 0:
                        pair_totals.pop(old_pair, None)
                    wset = pair_to_words.get(old_pair)
                    if wset is not None:
                        wset.discard(word_idx)
                        if not wset:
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
            "alpha": self.alpha,
            "beta": self.beta,
            "gamma": self.gamma,
            "delta": self.delta,
            "candidate_pool_size": self.candidate_pool_size,
            "max_merged_bytes": self.max_merged_bytes,
            "penalize_category_mix": self.penalize_category_mix,
            "freq_scale": self.freq_scale,
            "mean_merge_score": round(score_sum / max(len(merges), 1), 6),
            "training_time_seconds": round(time.perf_counter() - start, 4),
        }
        return self

    def get_config(self) -> dict[str, Any]:
        config = super().get_config()
        config.update(
            {
                "alpha": self.alpha,
                "beta": self.beta,
                "gamma": self.gamma,
                "delta": self.delta,
                "candidate_pool_size": self.candidate_pool_size,
                "max_merged_bytes": self.max_merged_bytes,
                "penalize_category_mix": self.penalize_category_mix,
                "freq_scale": self.freq_scale,
            }
        )
        return config
