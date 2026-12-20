"""Controlled head-to-head ablation: ByteLevelBPETokenizer vs. NAMTokenizer variants."""

from __future__ import annotations

import argparse
from pathlib import Path

from nextoken.algorithms import ByteLevelBPETokenizer, NAMTokenizer
from nextoken.datasets import load_documents
from nextoken.evaluation import evaluate_tokenizer, save_benchmark_reports

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description="Run NAM vs Byte-BPE ablation study.")
    parser.add_argument("--train-docs", type=int, default=2000)
    parser.add_argument("--val-docs", type=int, default=200)
    parser.add_argument("--vocab-size", type=int, default=8000)
    parser.add_argument("--label", type=str, default="nam_ablation_v1")
    args = parser.parse_args()

    train_docs = load_documents(PROJECT_ROOT / "data" / "training" / "train.txt")[: args.train_docs]
    val_docs = load_documents(PROJECT_ROOT / "data" / "validation" / "validation.txt")[: args.val_docs]

    variants = [
        (
            f"byte_bpe({args.vocab_size})",
            ByteLevelBPETokenizer(vocab_size=args.vocab_size, min_pair_frequency=2),
        ),
        (
            "nam_freq_only",
            NAMTokenizer(
                vocab_size=args.vocab_size,
                min_pair_frequency=2,
                alpha=1.0,
                beta=0.0,
                gamma=0.0,
                delta=0.0,
                freq_scale="linear",
            ),
        ),
        (
            "nam_dispersion",
            NAMTokenizer(
                vocab_size=args.vocab_size,
                min_pair_frequency=2,
                alpha=0.65,
                beta=0.35,
                gamma=0.0,
                delta=0.0,
                candidate_pool_size=256,
            ),
        ),
        (
            "nam_pmi",
            NAMTokenizer(
                vocab_size=args.vocab_size,
                min_pair_frequency=2,
                alpha=0.65,
                beta=0.0,
                gamma=0.35,
                delta=0.0,
                candidate_pool_size=256,
            ),
        ),
        (
            "nam_balanced",
            NAMTokenizer(
                vocab_size=args.vocab_size,
                min_pair_frequency=2,
                alpha=0.55,
                beta=0.20,
                gamma=0.15,
                delta=0.10,
                candidate_pool_size=256,
                max_merged_bytes=12,
            ),
        ),
        (
            "nam_penalty_strict",
            NAMTokenizer(
                vocab_size=args.vocab_size,
                min_pair_frequency=2,
                alpha=0.70,
                beta=0.15,
                gamma=0.05,
                delta=0.25,
                candidate_pool_size=256,
                max_merged_bytes=10,
            ),
        ),
    ]

    results = []
    print(f"NAM Ablation | train={len(train_docs):,} docs | val={len(val_docs):,} docs | vocab={args.vocab_size:,}")
    for name, tok in variants:
        tok.train(train_docs)
        res = evaluate_tokenizer(tok, name=name, unseen_texts=val_docs)
        results.append(res)
        u = res.domains["unseen"]
        # Measure active vocab utilization on unseen validation docs
        used_ids = {tid for doc in val_docs for tid in tok.encode(doc)}
        print(
            f"{name:19s} | train={res.training_time_seconds or 0:5.2f}s | "
            f"B/tok={u.compression_ratio_bytes_per_token:4.2f} | toks/w={u.tokens_per_word:4.2f} | "
            f"unk={u.unknown_rate*100:4.2f}% | rt={u.round_trip_exact}/{u.documents} | "
            f"used_vocab={len(used_ids):4d}/{res.vocab_size} | rss={res.memory_rss_mb:5.1f} MB"
        )

    out_dir = PROJECT_ROOT / "experiments" / "nextoken"
    paths = save_benchmark_reports(results, out_dir, run_label=args.label)
    print("\nSaved reports:")
    for fmt, path in paths.items():
        print(f"  {fmt}: {path.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
