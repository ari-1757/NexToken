"""Full-corpus scale benchmark on train.txt (30,103 docs) -> test.txt (1,673 docs)."""

from __future__ import annotations

import argparse
from pathlib import Path

from nextoken.algorithms import (
    BPETokenizer,
    ByteLevelBPETokenizer,
    NAMTokenizer,
    UnigramTokenizer,
)
from nextoken.datasets import load_documents
from nextoken.evaluation import evaluate_tokenizer, save_benchmark_reports

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description="Scale benchmark on full FineWeb train/test splits.")
    parser.add_argument("--vocab-sizes", default="8000,16000")
    parser.add_argument("--train-docs", type=int, default=0, help="0 = all train.txt docs.")
    parser.add_argument("--test-docs", type=int, default=0, help="0 = all test.txt docs.")
    parser.add_argument("--include-nam", action="store_true", help="Include nam_balanced alongside bpe/byte_bpe/unigram.")
    parser.add_argument("--save-models-dir", default=None, help="Optional directory to save trained models.")
    parser.add_argument("--label", default="scale_full_v1")
    args = parser.parse_args()

    train_docs = load_documents(PROJECT_ROOT / "data" / "training" / "train.txt")
    test_docs = load_documents(PROJECT_ROOT / "data" / "evaluation" / "test.txt")
    if args.train_docs > 0:
        train_docs = train_docs[: args.train_docs]
    if args.test_docs > 0:
        test_docs = test_docs[: args.test_docs]

    vocab_sizes = [int(v.strip()) for v in args.vocab_sizes.split(",") if v.strip()]
    results = []

    print(
        f"Scale Benchmark | train={len(train_docs):,} docs | "
        f"test={len(test_docs):,} docs | vocabs={vocab_sizes}",
        flush=True,
    )

    for vocab_size in vocab_sizes:
        candidates = [
            (f"bpe({vocab_size})", BPETokenizer(vocab_size=vocab_size, min_pair_frequency=2)),
            (f"byte_bpe({vocab_size})", ByteLevelBPETokenizer(vocab_size=vocab_size, min_pair_frequency=2)),
            (
                f"unigram({vocab_size})",
                UnigramTokenizer(vocab_size=vocab_size, seed_vocab_size=vocab_size * 3),
            ),
        ]
        if args.include_nam:
            candidates.append(
                (
                    f"nam_balanced({vocab_size})",
                    NAMTokenizer(
                        vocab_size=vocab_size,
                        min_pair_frequency=2,
                        alpha=0.55,
                        beta=0.20,
                        gamma=0.15,
                        delta=0.10,
                        candidate_pool_size=256,
                        max_merged_bytes=12,
                    ),
                )
            )

        for name, tok in candidates:
            tok.train(train_docs)
            if args.save_models_dir:
                safe_name = name.replace("(", "_").replace(")", "")
                tok.save(Path(args.save_models_dir) / safe_name, metadata={"benchmark_label": args.label})
            res = evaluate_tokenizer(tok, name=name, unseen_texts=test_docs)
            results.append(res)
            u = res.domains["unseen"]
            print(
                f"{name:22s} | vocab={res.vocab_size:5d} | train={res.training_time_seconds or 0:6.2f}s | "
                f"B/tok={u.compression_ratio_bytes_per_token:4.2f} | toks/w={u.tokens_per_word:4.2f} | "
                f"unk={u.unknown_rate*100:5.2f}% | rt={u.round_trip_exact}/{u.documents} | "
                f"rss={res.memory_rss_mb:6.1f} MB",
                flush=True,
            )

    out_dir = PROJECT_ROOT / "experiments" / "benchmarks"
    paths = save_benchmark_reports(results, out_dir, run_label=args.label)
    print("\nSaved reports:")
    for fmt, path in paths.items():
        print(f"  {fmt}: {path.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
