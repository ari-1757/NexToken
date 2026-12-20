"""Matplotlib benchmark and ablation visualization charts."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def _load_report_results(report_json: Path | str) -> tuple[str, list[dict[str, Any]]]:
    data = json.loads(Path(report_json).read_text(encoding="utf-8"))
    return str(data.get("run_label", "benchmark")), list(data.get("results", []))


def plot_compression_comparison(
    report_json: Path | str,
    output_path: Path | str,
    *,
    domain: str = "unseen",
) -> Path:
    """Plot Bytes/Token and Tokens/Word bar chart from a benchmark JSON report."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    run_label, results = _load_report_results(report_json)
    names: list[str] = []
    bpt: list[float] = []
    tpw: list[float] = []

    for res in results:
        dom = res.get("domains", {}).get(domain)
        if dom is None:
            continue
        names.append(str(res["name"]))
        bpt.append(float(dom["compression_ratio_bytes_per_token"]))
        tpw.append(float(dom["tokens_per_word"]))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.8), dpi=150)

    bars1 = ax1.bar(names, bpt, color="#2563eb", alpha=0.9)
    ax1.set_title(f"Compression (Bytes / Token) — {domain}")
    ax1.set_ylabel("Bytes / Token (higher is better)")
    ax1.tick_params(axis="x", rotation=25)
    ax1.grid(axis="y", linestyle="--", alpha=0.4)
    for bar, val in zip(bars1, bpt):
        ax1.text(bar.get_x() + bar.get_width() / 2, val, f"{val:.2f}", ha="center", va="bottom", fontsize=8)

    bars2 = ax2.bar(names, tpw, color="#059669", alpha=0.9)
    ax2.set_title(f"Sequence Compactness (Tokens / Word) — {domain}")
    ax2.set_ylabel("Tokens / Word (lower is better)")
    ax2.tick_params(axis="x", rotation=25)
    ax2.grid(axis="y", linestyle="--", alpha=0.4)
    for bar, val in zip(bars2, tpw):
        ax2.text(bar.get_x() + bar.get_width() / 2, val, f"{val:.2f}", ha="center", va="bottom", fontsize=8)

    fig.suptitle(f"NexToken Benchmark: {run_label}", fontsize=12, fontweight="bold")
    fig.tight_layout()

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)
    return out


def plot_domain_heatmap(
    report_json: Path | str,
    output_path: Path | str,
    *,
    metric: str = "compression_ratio_bytes_per_token",
) -> Path:
    """Plot a tokenizer x domain heatmap for a chosen DomainMetrics field."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    run_label, results = _load_report_results(report_json)
    domains: list[str] = []
    for res in results:
        for d in res.get("domains", {}):
            if d not in domains:
                domains.append(d)

    names = [str(r["name"]) for r in results]
    matrix = np.zeros((len(names), len(domains)), dtype=float)
    for i, res in enumerate(results):
        for j, dom in enumerate(domains):
            m = res.get("domains", {}).get(dom)
            matrix[i, j] = float(m[metric]) if m and metric in m else 0.0

    fig, ax = plt.subplots(figsize=(max(8, len(domains) * 1.2), max(4.5, len(names) * 0.65)), dpi=150)
    im = ax.imshow(matrix, cmap="YlGnBu", aspect="auto")

    ax.set_xticks(range(len(domains)))
    ax.set_xticklabels(domains, rotation=25, ha="right")
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels(names)

    for i in range(len(names)):
        for j in range(len(domains)):
            ax.text(j, i, f"{matrix[i, j]:.2f}", ha="center", va="center", color="black", fontsize=8)

    fig.colorbar(im, ax=ax, label=metric)
    ax.set_title(f"{run_label} — {metric}")
    fig.tight_layout()

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)
    return out


def plot_speed_vs_compression(
    report_json: Path | str,
    output_path: Path | str,
    *,
    domain: str = "unseen",
) -> Path:
    """Plot encoding throughput (chars/sec) vs. compression (bytes/token)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    run_label, results = _load_report_results(report_json)
    fig, ax = plt.subplots(figsize=(8, 5), dpi=150)

    for res in results:
        dom = res.get("domains", {}).get(domain)
        if dom is None:
            continue
        x = float(dom["encode_chars_per_sec"]) / 1e6
        y = float(dom["compression_ratio_bytes_per_token"])
        ax.scatter(x, y, s=90, alpha=0.85)
        ax.annotate(str(res["name"]), (x, y), xytext=(6, 4), textcoords="offset points", fontsize=8)

    ax.set_xlabel("Encode Throughput (Million chars / sec)")
    ax.set_ylabel("Compression (Bytes / Token)")
    ax.set_title(f"{run_label} — Speed vs. Compression ({domain})")
    ax.grid(True, linestyle="--", alpha=0.4)
    fig.tight_layout()

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)
    return out
