"""Reproducible benchmark runner and JSON/CSV/Markdown report writer."""

from __future__ import annotations

from collections.abc import Sequence
import csv
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

import psutil

from nextoken.algorithms.base import BaseTokenizer
from nextoken.evaluation.domains import default_domain_probes
from nextoken.evaluation.metrics import DomainMetrics, measure_domain


@dataclass(frozen=True, slots=True)
class BenchmarkResult:
    """Complete evaluation report for one tokenizer across one or more domains."""

    name: str
    algorithm: str
    vocab_size: int
    training_time_seconds: float | None
    memory_rss_mb: float
    dataset: str
    normalization: str
    training_documents: int
    domains: dict[str, DomainMetrics]

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["domains"] = {k: v.to_dict() for k, v in self.domains.items()}
        return payload


def _current_rss_mb() -> float:
    return round(psutil.Process().memory_info().rss / (1024 * 1024), 2)


def evaluate_tokenizer(
    tokenizer: BaseTokenizer,
    *,
    name: str | None = None,
    unseen_texts: Sequence[str] | None = None,
    domain_probes: dict[str, list[str]] | None = None,
    dataset: str = "fineweb_english",
    normalization: str = "NFC",
) -> BenchmarkResult:
    """Evaluate a trained tokenizer across unseen validation text and domain probes."""
    suites: dict[str, Sequence[str]] = {}
    if unseen_texts is not None:
        suites["unseen"] = unseen_texts
    probes = domain_probes if domain_probes is not None else default_domain_probes()
    suites.update(probes)

    domain_results = {
        domain: measure_domain(tokenizer, domain, texts)
        for domain, texts in suites.items()
    }

    train_meta = tokenizer.training_metadata
    return BenchmarkResult(
        name=name or tokenizer.algorithm_name,
        algorithm=tokenizer.algorithm_name,
        vocab_size=tokenizer.vocab_size,
        training_time_seconds=(
            float(train_meta["training_time_seconds"])
            if "training_time_seconds" in train_meta
            else None
        ),
        memory_rss_mb=_current_rss_mb(),
        dataset=dataset,
        normalization=normalization,
        training_documents=int(train_meta.get("documents", 0)),
        domains=domain_results,
    )


def save_benchmark_reports(
    results: Sequence[BenchmarkResult],
    output_dir: Path | str,
    *,
    run_label: str = "benchmark",
) -> dict[str, Path]:
    """Write benchmark results as JSON, CSV, and Markdown under `output_dir`."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    json_path = out / f"{run_label}.json"
    csv_path = out / f"{run_label}.csv"
    md_path = out / f"{run_label}.md"

    payload = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "run_label": run_label,
        "results": [r.to_dict() for r in results],
    }
    json_path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    fieldnames = [
        "name",
        "algorithm",
        "vocab_size",
        "training_time_seconds",
        "memory_rss_mb",
        "dataset",
        "normalization",
        "training_documents",
        "domain",
        "documents",
        "total_tokens",
        "compression_ratio_bytes_per_token",
        "tokens_per_word",
        "chars_per_token",
        "unknown_rate",
        "round_trip_accuracy",
        "encode_chars_per_sec",
        "decode_chars_per_sec",
    ]
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for res in results:
            for domain_name, metrics in res.domains.items():
                writer.writerow(
                    {
                        "name": res.name,
                        "algorithm": res.algorithm,
                        "vocab_size": res.vocab_size,
                        "training_time_seconds": res.training_time_seconds,
                        "memory_rss_mb": res.memory_rss_mb,
                        "dataset": res.dataset,
                        "normalization": res.normalization,
                        "training_documents": res.training_documents,
                        "domain": domain_name,
                        "documents": metrics.documents,
                        "total_tokens": metrics.total_tokens,
                        "compression_ratio_bytes_per_token": metrics.compression_ratio_bytes_per_token,
                        "tokens_per_word": metrics.tokens_per_word,
                        "chars_per_token": metrics.chars_per_token,
                        "unknown_rate": metrics.unknown_rate,
                        "round_trip_accuracy": metrics.round_trip_accuracy,
                        "encode_chars_per_sec": metrics.encode_chars_per_sec,
                        "decode_chars_per_sec": metrics.decode_chars_per_sec,
                    }
                )

    lines: list[str] = [
        f"# NexToken Benchmark Report — {run_label}",
        "",
        f"Generated: `{payload['created_at_utc']}`",
        "",
    ]

    all_domains: list[str] = []
    for res in results:
        for domain_name in res.domains:
            if domain_name not in all_domains:
                all_domains.append(domain_name)

    for domain_name in all_domains:
        lines.extend(
            [
                f"## Domain: `{domain_name}`",
                "",
                "| Tokenizer | Vocab | Bytes/Tok | Toks/Word | Chars/Tok | UNK % | Round-Trip | Enc (ch/s) | Dec (ch/s) |",
                "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for res in results:
            m = res.domains.get(domain_name)
            if m is None:
                continue
            lines.append(
                f"| `{res.name}` | {res.vocab_size:,} | {m.compression_ratio_bytes_per_token:.2f} | "
                f"{m.tokens_per_word:.2f} | {m.chars_per_token:.2f} | {m.unknown_rate * 100:.2f}% | "
                f"{m.round_trip_exact}/{m.documents} ({m.round_trip_accuracy * 100:.1f}%) | "
                f"{m.encode_chars_per_sec:,.0f} | {m.decode_chars_per_sec:,.0f} |"
            )
        lines.append("")

    md_path.write_text("\n".join(lines), encoding="utf-8")
    return {"json": json_path, "csv": csv_path, "markdown": md_path}
