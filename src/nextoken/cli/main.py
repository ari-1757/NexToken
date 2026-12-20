"""Command-line interface for NexToken (`python -m nextoken`)."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
import json
from pathlib import Path
import time

from nextoken.datasets import compute_corpus_stats, load_documents, validate_utf8_file
from nextoken.evaluation import evaluate_tokenizer, save_benchmark_reports
from nextoken.playground import serve_playground
from nextoken.preprocessing import PreprocessingConfig, run_preprocessing_pipeline
from nextoken.serialization import load_tokenizer, save_tokenizer
from nextoken.training import (
    SUPPORTED_ALGORITHMS,
    TokenizerTrainer,
    TrainingConfig,
    TrainingLogger,
    build_tokenizer,
)
from nextoken.visualization import (
    format_segmentation_ansi,
    inspect_segmentation,
    plot_compression_comparison,
    plot_domain_heatmap,
    plot_speed_vs_compression,
    render_segmentation_html,
)


def _cmd_inspect(args: argparse.Namespace) -> int:
    path = Path(args.path)
    validation = validate_utf8_file(path)
    if not validation.exists:
        print(f"Error: file not found: {path}")
        return 1
    if not validation.valid_utf8:
        print(f"Error: invalid UTF-8 in {path}: {validation.error}")
        return 1

    docs = load_documents(path, separator=args.separator)
    stats = compute_corpus_stats(docs, separator=args.separator)
    print(f"File:          {path}")
    print(f"Size:          {validation.size_bytes / (1024 * 1024):.2f} MB ({validation.size_bytes:,} bytes)")
    print(f"UTF-8 valid:   {validation.valid_utf8}")
    print(f"Documents:     {stats.documents:,}")
    print(f"Words:         {stats.total_words:,}")
    print(f"Chars:         {stats.total_chars:,} ({stats.unique_chars:,} unique, {stats.non_ascii_unique_chars:,} non-ASCII)")
    print(f"Doc chars:     min={stats.doc_chars_min:,}, median={stats.doc_chars_median:,.1f}, max={stats.doc_chars_max:,}")
    print(f"Control chars: {stats.control_chars}")
    print(f"Format chars:  {stats.format_chars}")
    return 0


def _cmd_preprocess(args: argparse.Namespace) -> int:
    cfg = PreprocessingConfig.from_json(args.config)
    start = time.perf_counter()
    meta = run_preprocessing_pipeline(cfg, project_root=Path(args.project_root))
    elapsed = time.perf_counter() - start
    splits = meta["splits"]
    print(f"Preprocessing completed in {elapsed:.2f}s")
    print(
        f"Documents: raw={meta['raw_stats']['documents']:,} -> "
        f"cleaned={meta['cleaned_stats']['documents']:,} (dropped={meta['dropped_documents']})"
    )
    print(
        f"Splits: train={splits['train_documents']:,}, "
        f"val={splits['validation_documents']:,}, test={splits['test_documents']:,}"
    )
    return 0


def _cmd_train(args: argparse.Namespace) -> int:
    docs = load_documents(args.input)
    if args.max_docs is not None:
        docs = docs[: args.max_docs]

    extra: dict[str, object] = {}
    if args.extra_json:
        extra = json.loads(args.extra_json)

    cfg = TrainingConfig(
        algorithm=args.algorithm,
        vocab_size=args.vocab_size,
        min_frequency=args.min_frequency,
        min_pair_frequency=args.min_pair_frequency,
        extra_kwargs=extra,
    )
    logger = TrainingLogger(args.log_file) if args.log_file else TrainingLogger()
    trainer = TokenizerTrainer(cfg, logger=logger)
    tok = trainer.train(docs)
    saved_dir = save_tokenizer(tok, args.output, extra_metadata={"input": str(args.input)})
    ts = tok.training_metadata.get("training_time_seconds", 0.0)
    print(f"Trained {tok.algorithm_name} (vocab={tok.vocab_size:,}) on {len(docs):,} docs in {ts:.2f}s")
    print(f"Saved model to: {saved_dir}")
    return 0


def _cmd_encode(args: argparse.Namespace) -> int:
    tok = load_tokenizer(args.model)
    t0 = time.perf_counter()
    tokens = tok.tokenize(args.text)
    ids = tok.encode(args.text, add_bos=args.add_bos, add_eos=args.add_eos)
    enc_ms = (time.perf_counter() - t0) * 1000.0
    decoded = tok.decode(ids)

    n_bytes = len(args.text.encode("utf-8"))
    n_toks = max(1, len(ids))
    unk_count = ids.count(tok.vocab.unk_id)

    print(f"Model:      {tok.algorithm_name} (vocab={tok.vocab_size:,})")
    print(f"Tokens:     {tokens}")
    print(f"IDs:        {ids}")
    print(
        f"Stats:      {len(ids)} tokens | {n_bytes / n_toks:.2f} bytes/tok | "
        f"{unk_count} UNK | {enc_ms:.3f} ms"
    )
    print(f"Round-trip: {'OK' if decoded == args.text else 'MISMATCH'} -> {decoded!r}")
    return 0


def _cmd_benchmark(args: argparse.Namespace) -> int:
    train_docs = load_documents(args.train_file)[: args.train_docs]
    val_docs = load_documents(args.val_file)[: args.val_docs]

    algorithms = [a.strip() for a in args.algorithms.split(",") if a.strip()]
    results = []
    for algo in algorithms:
        min_pf = args.min_pair_frequency if algo != "wordpiece" else max(args.min_pair_frequency, 50)
        cfg = TrainingConfig(
            algorithm=algo,
            vocab_size=args.vocab_size,
            min_pair_frequency=min_pf,
        )
        tok = build_tokenizer(cfg)
        tok.train(train_docs)
        res = evaluate_tokenizer(
            tok,
            name=f"{algo}({args.vocab_size})" if algo != "character" else "character",
            unseen_texts=val_docs,
        )
        results.append(res)
        u = res.domains["unseen"]
        print(
            f"{res.name:18s} | vocab={res.vocab_size:5d} | train={res.training_time_seconds or 0:6.2f}s | "
            f"B/tok={u.compression_ratio_bytes_per_token:4.2f} | toks/w={u.tokens_per_word:4.2f} | "
            f"unk={u.unknown_rate*100:5.2f}% | rt={u.round_trip_exact}/{u.documents}"
        )

    paths = save_benchmark_reports(results, args.output_dir, run_label=args.label)
    print(f"Saved reports: {paths['markdown']}")
    return 0


def _cmd_visualize(args: argparse.Namespace) -> int:
    if args.report:
        out_dir = Path(args.output_dir)
        p1 = plot_compression_comparison(args.report, out_dir / "compression.png", domain=args.domain)
        p2 = plot_domain_heatmap(args.report, out_dir / "domain_heatmap.png")
        p3 = plot_speed_vs_compression(args.report, out_dir / "speed_vs_compression.png", domain=args.domain)
        print(f"Saved charts: {p1}, {p2}, {p3}")
        return 0

    if not args.model or args.text is None:
        print("Error: provide either --report or both --model and --text.")
        return 1

    tok = load_tokenizer(args.model)
    report = inspect_segmentation(tok, args.text)
    print(format_segmentation_ansi(report, use_color=not args.no_color))
    if args.html_out:
        out_path = Path(args.html_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(render_segmentation_html(report), encoding="utf-8")
        print(f"Saved HTML: {out_path}")
    return 0


def _cmd_serve(args: argparse.Namespace) -> int:
    serve_playground(args.models_dir, host=args.host, port=args.port)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="nextoken", description="NexToken research CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_inspect = sub.add_parser("inspect", help="Inspect a UTF-8 text or JSONL corpus.")
    p_inspect.add_argument("path", help="Corpus file path.")
    p_inspect.add_argument("--separator", default="\n\n")
    p_inspect.set_defaults(func=_cmd_inspect)

    p_pre = sub.add_parser("preprocess", help="Run the preprocessing and splitting pipeline.")
    p_pre.add_argument("--config", default="configs/preprocessing.json")
    p_pre.add_argument("--project-root", default=".")
    p_pre.set_defaults(func=_cmd_preprocess)

    p_train = sub.add_parser("train", help="Train and save a tokenizer model.")
    p_train.add_argument("--algorithm", choices=sorted(SUPPORTED_ALGORITHMS), default="byte_bpe")
    p_train.add_argument("--vocab-size", type=int, default=8000)
    p_train.add_argument("--min-frequency", type=int, default=1)
    p_train.add_argument("--min-pair-frequency", type=int, default=2)
    p_train.add_argument("--input", default="data/training/train.txt")
    p_train.add_argument("--output", required=True)
    p_train.add_argument("--max-docs", type=int, default=None)
    p_train.add_argument("--log-file", default=None)
    p_train.add_argument("--extra-json", default=None, help="JSON dict of algorithm kwargs.")
    p_train.set_defaults(func=_cmd_train)

    p_enc = sub.add_parser("encode", help="Encode text with a saved tokenizer model.")
    p_enc.add_argument("--model", required=True, help="Saved tokenizer directory.")
    p_enc.add_argument("--text", required=True, help="Text string to tokenize.")
    p_enc.add_argument("--add-bos", action="store_true")
    p_enc.add_argument("--add-eos", action="store_true")
    p_enc.set_defaults(func=_cmd_encode)

    p_bench = sub.add_parser("benchmark", help="Benchmark tokenizers on identical splits.")
    p_bench.add_argument("--algorithms", default="character,word,bpe,byte_bpe,unigram,nam")
    p_bench.add_argument("--train-file", default="data/training/train.txt")
    p_bench.add_argument("--val-file", default="data/validation/validation.txt")
    p_bench.add_argument("--train-docs", type=int, default=2000)
    p_bench.add_argument("--val-docs", type=int, default=200)
    p_bench.add_argument("--vocab-size", type=int, default=8000)
    p_bench.add_argument("--min-pair-frequency", type=int, default=2)
    p_bench.add_argument("--output-dir", default="experiments/benchmarks")
    p_bench.add_argument("--label", default="cli_benchmark")
    p_bench.set_defaults(func=_cmd_benchmark)

    p_vis = sub.add_parser("visualize", help="Visualize token segmentation or benchmark charts.")
    p_vis.add_argument("--model", default=None, help="Saved tokenizer directory for text inspection.")
    p_vis.add_argument("--text", default=None, help="Text to segment and visualize.")
    p_vis.add_argument("--no-color", action="store_true", help="Disable ANSI color blocks.")
    p_vis.add_argument("--html-out", default=None, help="Optional path to write HTML token view.")
    p_vis.add_argument("--report", default=None, help="Benchmark JSON report to plot charts from.")
    p_vis.add_argument("--domain", default="unseen", help="Domain for bar/scatter charts.")
    p_vis.add_argument("--output-dir", default="experiments/charts", help="Output directory for PNG charts.")
    p_vis.set_defaults(func=_cmd_visualize)

    p_serve = sub.add_parser("serve", help="Start the local Playground & Vocabulary Explorer web UI.")
    p_serve.add_argument("--models-dir", default="models", help="Directory containing saved tokenizer models.")
    p_serve.add_argument("--host", default="127.0.0.1")
    p_serve.add_argument("--port", type=int, default=8765)
    p_serve.set_defaults(func=_cmd_serve)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
