"""Quantitative tokenization evaluation metrics."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass
import time

from nextoken.algorithms.base import BaseTokenizer
from nextoken.decoding.reconstruction import verify_round_trip


@dataclass(frozen=True, slots=True)
class DomainMetrics:
    """Measured tokenization metrics on a single evaluation domain."""

    domain: str
    documents: int
    total_bytes_utf8: int
    total_chars: int
    total_words: int
    total_tokens: int
    compression_ratio_bytes_per_token: float
    tokens_per_word: float
    chars_per_token: float
    unknown_tokens: int
    unknown_rate: float
    round_trip_exact: int
    round_trip_accuracy: float
    encode_time_seconds: float
    decode_time_seconds: float
    encode_chars_per_sec: float
    decode_chars_per_sec: float

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def measure_domain(
    tokenizer: BaseTokenizer,
    domain: str,
    texts: Sequence[str],
) -> DomainMetrics:
    """Evaluate a tokenizer across `texts` for a single named domain."""
    if not texts:
        return DomainMetrics(
            domain=domain,
            documents=0,
            total_bytes_utf8=0,
            total_chars=0,
            total_words=0,
            total_tokens=0,
            compression_ratio_bytes_per_token=0.0,
            tokens_per_word=0.0,
            chars_per_token=0.0,
            unknown_tokens=0,
            unknown_rate=0.0,
            round_trip_exact=0,
            round_trip_accuracy=1.0,
            encode_time_seconds=0.0,
            decode_time_seconds=0.0,
            encode_chars_per_sec=0.0,
            decode_chars_per_sec=0.0,
        )

    total_bytes = sum(len(t.encode("utf-8")) for t in texts)
    total_chars = sum(len(t) for t in texts)
    total_words = max(1, sum(len(t.split()) for t in texts))

    t0 = time.perf_counter()
    encoded = [tokenizer.encode(t) for t in texts]
    enc_s = max(time.perf_counter() - t0, 1e-9)

    t1 = time.perf_counter()
    decoded = [tokenizer.decode(ids) for ids in encoded]
    dec_s = max(time.perf_counter() - t1, 1e-9)

    total_tokens = sum(len(ids) for ids in encoded)
    safe_tokens = max(1, total_tokens)
    unk_id = tokenizer.vocab.unk_id
    unk_tokens = sum(ids.count(unk_id) for ids in encoded)

    exact_matches = sum(1 for src, dst in zip(texts, decoded) if src == dst)

    return DomainMetrics(
        domain=domain,
        documents=len(texts),
        total_bytes_utf8=total_bytes,
        total_chars=total_chars,
        total_words=total_words,
        total_tokens=total_tokens,
        compression_ratio_bytes_per_token=round(total_bytes / safe_tokens, 4),
        tokens_per_word=round(total_tokens / total_words, 4),
        chars_per_token=round(total_chars / safe_tokens, 4),
        unknown_tokens=unk_tokens,
        unknown_rate=round(unk_tokens / safe_tokens, 6),
        round_trip_exact=exact_matches,
        round_trip_accuracy=round(exact_matches / len(texts), 6),
        encode_time_seconds=round(enc_s, 6),
        decode_time_seconds=round(dec_s, 6),
        encode_chars_per_sec=round(total_chars / enc_s, 1),
        decode_chars_per_sec=round(total_chars / dec_s, 1),
    )


def check_round_trip_accuracy(tokenizer: BaseTokenizer, texts: Sequence[str]) -> float:
    """Convenience wrapper returning exact round-trip accuracy in [0, 1]."""
    return verify_round_trip(tokenizer, texts).accuracy
