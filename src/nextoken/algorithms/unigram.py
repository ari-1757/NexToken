"""Probabilistic Unigram Language Model subword tokenizer (Viterbi + EM pruning)."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Iterable
import math
import re
import time
from typing import Any

from nextoken.algorithms.base import BaseTokenizer
from nextoken.algorithms.bpe import DEFAULT_BPE_PATTERN
from nextoken.vocabulary.special_tokens import SpecialTokens
from nextoken.vocabulary.vocab import Vocabulary

_NEG_INF = -1e18


class UnigramTokenizer(BaseTokenizer):
    """Unigram subword tokenizer trained via Viterbi EM and likelihood-loss pruning."""

    algorithm_name = "unigram"

    def __init__(
        self,
        *,
        vocab_size: int = 8000,
        seed_vocab_size: int | None = None,
        max_subword_length: int = 16,
        shrinking_factor: float = 0.75,
        n_sub_iterations: int = 2,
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
        if not (0.0 < shrinking_factor < 1.0):
            raise ValueError("shrinking_factor must be strictly between 0 and 1.")

        self.target_vocab_size = vocab_size
        self.seed_vocab_size = seed_vocab_size or max(vocab_size * 4, vocab_size + 1000)
        self.max_subword_length = max_subword_length
        self.shrinking_factor = shrinking_factor
        self.n_sub_iterations = n_sub_iterations
        self.pattern = pattern
        self.max_cache_size = max_cache_size
        self._regex = re.compile(pattern)

        self.scores: dict[str, float] = {}
        self._max_piece_len: int = 1
        self._encode_cache: dict[str, list[str]] = {}

    def _set_scores(self, scores: dict[str, float]) -> None:
        self.scores = dict(scores)
        self._max_piece_len = max((len(tok) for tok in self.scores), default=1)
        self._encode_cache.clear()

    def _viterbi_segment(
        self,
        text: str,
        scores: dict[str, float],
        max_len: int,
        *,
        excluded: str | None = None,
    ) -> tuple[list[str], float]:
        """Return highest log-prob segmentation and its total log-probability."""
        n = len(text)
        if n == 0:
            return [], 0.0

        best_score = [_NEG_INF] * (n + 1)
        best_prev = [-1] * (n + 1)
        best_score[0] = 0.0

        for i in range(n):
            if best_score[i] <= _NEG_INF * 0.5:
                continue
            limit = min(n, i + max_len)
            for j in range(i + 1, limit + 1):
                piece = text[i:j]
                if piece == excluded:
                    continue
                piece_score = scores.get(piece)
                if piece_score is None:
                    continue
                cand = best_score[i] + piece_score
                if cand > best_score[j]:
                    best_score[j] = cand
                    best_prev[j] = i

        if best_prev[n] == -1:
            # Fallback to single characters / UNK for out-of-vocab chars
            return list(text), -100.0 * n

        pieces: list[str] = []
        idx = n
        while idx > 0:
            prev = best_prev[idx]
            pieces.append(text[prev:idx])
            idx = prev
        pieces.reverse()
        return pieces, best_score[n]

    def _e_step(
        self,
        chunk_counts: list[tuple[str, int]],
        scores: dict[str, float],
        max_len: int,
    ) -> tuple[dict[str, float], float]:
        expected_counts: dict[str, float] = defaultdict(float)
        total_nll = 0.0
        for chunk, freq in chunk_counts:
            pieces, log_prob = self._viterbi_segment(chunk, scores, max_len)
            total_nll -= log_prob * freq
            for piece in pieces:
                expected_counts[piece] += freq
        return expected_counts, total_nll

    def _m_step(
        self,
        expected_counts: dict[str, float],
        required_chars: set[str],
    ) -> dict[str, float]:
        # Tiny smoothing floor ensures required base chars stay valid
        smoothed: dict[str, float] = {}
        for tok, count in expected_counts.items():
            if count > 0 or tok in required_chars:
                smoothed[tok] = count if count > 0 else 1e-3
        for ch in required_chars:
            if ch not in smoothed:
                smoothed[ch] = 1e-3

        total = sum(smoothed.values())
        log_total = math.log(max(total, 1e-12))
        return {tok: math.log(val) - log_total for tok, val in smoothed.items()}

    def _build_seed_vocab(
        self,
        chunk_counts: Counter[str],
        required_chars: set[str],
    ) -> dict[str, float]:
        sub_counts: Counter[str] = Counter()
        max_len = self.max_subword_length
        # Bound seed mining to frequent chunks when corpus is huge
        for chunk, freq in chunk_counts.most_common(50_000):
            n = len(chunk)
            upper = min(n, max_len)
            for i in range(n):
                end_limit = min(n, i + upper)
                for j in range(i + 2, end_limit + 1):
                    sub_counts[chunk[i:j]] += freq

        # Weight candidate substrings by count * (len - 1) (expected char savings)
        special_set = set(self.special_tokens.as_list())
        candidates = [
            (tok, freq * (len(tok) - 1), freq)
            for tok, freq in sub_counts.items()
            if freq >= 2 and tok not in special_set
        ]
        candidates.sort(key=lambda item: (-item[1], -item[2], item[0]))

        special_budget = len(self.special_tokens.as_list())
        target_pieces = max(
            len(required_chars),
            self.seed_vocab_size - special_budget,
        )
        max_multi = max(0, target_pieces - len(required_chars))
        selected: dict[str, float] = {}

        char_freq: Counter[str] = Counter()
        for chunk, freq in chunk_counts.items():
            for ch in chunk:
                char_freq[ch] += freq

        for ch in required_chars:
            selected[ch] = float(max(char_freq.get(ch, 1), 1))
        for tok, _, freq in candidates[:max_multi]:
            selected[tok] = float(freq)

        total = sum(selected.values())
        log_total = math.log(max(total, 1e-12))
        return {tok: math.log(val) - log_total for tok, val in selected.items()}

    def train(self, texts: Iterable[str]) -> UnigramTokenizer:
        start = time.perf_counter()

        chunk_counter: Counter[str] = Counter()
        num_texts = 0
        total_chars = 0

        for text in texts:
            num_texts += 1
            total_chars += len(text)
            for chunk in self._regex.findall(text):
                chunk_counter[chunk] += 1

        special_set = set(self.special_tokens.as_list())
        required_chars: set[str] = set()
        for chunk in chunk_counter:
            for ch in chunk:
                if ch not in special_set:
                    required_chars.add(ch)

        scores = self._build_seed_vocab(chunk_counter, required_chars)
        chunk_items = list(chunk_counter.items())
        special_budget = len(self.special_tokens.as_list())
        desired_pieces = max(len(required_chars), self.target_vocab_size - special_budget)

        # Iterative EM + likelihood-loss pruning down to target_vocab_size
        iterations = 0
        while True:
            max_len = max((len(tok) for tok in scores), default=1)
            for _ in range(self.n_sub_iterations):
                expected, _ = self._e_step(chunk_items, scores, max_len)
                # Drop multi-char pieces that Viterbi never used
                for tok in list(scores.keys()):
                    if len(tok) > 1 and expected.get(tok, 0.0) <= 0.0:
                        expected.pop(tok, None)
                scores = self._m_step(expected, required_chars)
                iterations += 1

            if len(scores) <= desired_pieces:
                break

            max_len = max((len(tok) for tok in scores), default=1)
            expected, _ = self._e_step(chunk_items, scores, max_len)

            # Compute approximate NLL loss for removing each multi-char piece
            losses: list[tuple[float, str]] = []
            for tok, log_p in scores.items():
                if tok in required_chars or len(tok) == 1:
                    continue
                freq = expected.get(tok, 0.0)
                if freq <= 0.0:
                    losses.append((0.0, tok))
                    continue
                _, alt_log_p = self._viterbi_segment(tok, scores, max_len, excluded=tok)
                loss = freq * (log_p - alt_log_p)
                losses.append((loss, tok))

            if not losses:
                break

            losses.sort(key=lambda item: (item[0], item[1]))
            next_size = max(desired_pieces, int(len(scores) * self.shrinking_factor))
            n_to_remove = min(len(losses), len(scores) - next_size)
            if n_to_remove <= 0:
                break

            for _, tok in losses[:n_to_remove]:
                scores.pop(tok, None)

            # Re-normalize remaining probabilities
            total_p = sum(math.exp(lp) for lp in scores.values())
            log_total = math.log(max(total_p, 1e-12))
            scores = {tok: lp - log_total for tok, lp in scores.items()}

        # Build final vocabulary ordered by descending log-probability then lex
        self.vocab = Vocabulary(special_tokens=self.special_tokens)
        ordered_pieces = sorted(scores.items(), key=lambda item: (-item[1], item[0]))
        max_regular = max(0, self.target_vocab_size - special_budget)
        if len(ordered_pieces) > max_regular:
            # Ensure required single chars stay in vocab
            req_items = [(t, s) for t, s in ordered_pieces if t in required_chars]
            multi_items = [(t, s) for t, s in ordered_pieces if t not in required_chars]
            keep_multi = max(0, max_regular - len(req_items))
            ordered_pieces = sorted(
                req_items + multi_items[:keep_multi],
                key=lambda item: (-item[1], item[0]),
            )

        final_scores: dict[str, float] = {}
        for tok, score in ordered_pieces:
            if tok not in special_set:
                self.vocab.add_token(tok)
                final_scores[tok] = round(score, 6)

        self._set_scores(final_scores)
        self.is_trained = True
        self.training_metadata = {
            "documents": num_texts,
            "total_chars": total_chars,
            "unique_chunks": len(chunk_counter),
            "em_iterations": iterations,
            "vocab_size": len(self.vocab),
            "target_vocab_size": self.target_vocab_size,
            "seed_vocab_size": self.seed_vocab_size,
            "shrinking_factor": self.shrinking_factor,
            "training_time_seconds": round(time.perf_counter() - start, 4),
        }
        return self

    def _encode_chunk(self, chunk: str) -> list[str]:
        cached = self._encode_cache.get(chunk)
        if cached is not None:
            return cached

        if len(chunk) == 1:
            result = [chunk]
        else:
            result, _ = self._viterbi_segment(chunk, self.scores, self._max_piece_len)

        if len(self._encode_cache) < self.max_cache_size:
            self._encode_cache[chunk] = result
        return result

    def tokenize(self, text: str) -> list[str]:
        tokens: list[str] = []
        for chunk in self._regex.findall(text):
            tokens.extend(self._encode_chunk(chunk))
        return tokens

    def get_config(self) -> dict[str, Any]:
        config = super().get_config()
        config.update(
            {
                "vocab_size": self.target_vocab_size,
                "seed_vocab_size": self.seed_vocab_size,
                "max_subword_length": self.max_subword_length,
                "shrinking_factor": self.shrinking_factor,
                "n_sub_iterations": self.n_sub_iterations,
                "pattern": self.pattern,
                "max_cache_size": self.max_cache_size,
            }
        )
        return config
