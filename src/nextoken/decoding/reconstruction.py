"""Round-trip reconstruction verification utilities."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import asdict, dataclass

from nextoken.algorithms.base import BaseTokenizer


@dataclass(frozen=True, slots=True)
class RoundTripReport:
    """Summary of exact encode -> decode reconstruction fidelity."""

    total: int
    exact_matches: int
    mismatches: int
    accuracy: float
    sample_mismatches: list[tuple[str, str]]

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def verify_round_trip(
    tokenizer: BaseTokenizer,
    texts: Iterable[str],
    *,
    max_samples: int = 3,
) -> RoundTripReport:
    """Check exact `decode(encode(text)) == text` accuracy across `texts`."""
    total = 0
    exact_matches = 0
    sample_mismatches: list[tuple[str, str]] = []

    for text in texts:
        total += 1
        reconstructed = tokenizer.decode(tokenizer.encode(text))
        if reconstructed == text:
            exact_matches += 1
        elif len(sample_mismatches) < max_samples:
            sample_mismatches.append((text[:120], reconstructed[:120]))

    mismatches = total - exact_matches
    accuracy = 1.0 if total == 0 else exact_matches / total
    return RoundTripReport(
        total=total,
        exact_matches=exact_matches,
        mismatches=mismatches,
        accuracy=round(accuracy, 6),
        sample_mismatches=sample_mismatches,
    )
