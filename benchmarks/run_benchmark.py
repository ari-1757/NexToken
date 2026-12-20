"""Reproducible baseline vs. byte-level BPE benchmark on FineWeb splits + domain probes."""

from __future__ import annotations

import argparse
from pathlib import Path

from nextoken.algorithms import (
    BPETokenizer,
    ByteLevelBPETokenizer,
    CharacterTokenizer,
    UnigramTokenizer,
    WordPieceTokenizer,
    WordTokenizer,
)
from nextoken.datasets import load_documents
from nextoken.evaluation import evaluate_tokenizer, save_benchmark_reports

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark NexToken baseline tokenizers.")
    parser.add_argument("--train-docs", type=int, default=2000)
    parser.add_argument("--val-docs", type=int, default=200)
    parser.add_argument("--vocab-size", type=int, default=8000)
    parser.add_argument("--label", type=str, default="baselines_v1")
    args = parser.parse_args()

    train_docs = load_documents(PROJECT_ROOT / "data" / "training" / "train.txt")[: args.train_docs]
    val_docs = load_documents(PROJECT_ROOT / "data" / "validation" / "validation.txt")[: args.val_docs]

    candidates = [
        ("character", CharacterTokenizer()),
        (f"word({args.vocab_size})", WordTokenizer(vocab_size=args.vocab_size)),
        (f"bpe({args.vocab_size})", BPETokenizer(vocab_size=args.vocab_size, min_pair_frequency=2)),
        (
            f"byte_bpe({args.vocab_size})",
            ByteLevelBPETokenizer(vocab_size=args.vocab_size, min_pair_frequency=2),
        ),
        (
            f"wordpiece({args.vocab_size})",
            WordPieceTokenizer(vocab_size=args.vocab_size, min_pair_frequency=2),
        ),
        (
            f"unigram({args.vocab_size})",
            UnigramTokenizer(vocab_size=args.vocab_size, seed_vocab_size=args.vocab_size * 3),
        ),
    ]

    results = []
    print(f"Training on {len(train_docs):,} docs | Evaluating on {len(val_docs):,} unseen docs + 6 domains")
    for name, tok in candidates:
        tok.train(train_docs)
        res = evaluate_tokenizer(tok, name=name, unseen_texts=val_docs)
        results.append(res)
        u = res.domains["unseen"]
        print(
            f"{name:16s} | vocab={res.vocab_size:5d} | train={res.training_time_seconds or 0:6.2f}s | "
            f"B/tok={u.compression_ratio_bytes_per_token:4.2f} | toks/w={u.tokens_per_word:4.2f} | "
            f"unk={u.unknown_rate*100:5.2f}% | rt={u.round_trip_exact}/{u.documents} | "
            f"rss={res.memory_rss_mb:6.1f} MB"
        )

    out_dir = PROJECT_ROOT / "experiments" / "benchmarks"
    paths = save_benchmark_reports(results, out_dir, run_label=args.label)
    print("\nSaved reports:")
    for fmt, path in paths.items():
        print(f"  {fmt}: {path.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
