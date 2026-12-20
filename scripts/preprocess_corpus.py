"""Run the reproducible NexToken preprocessing pipeline from a JSON config."""

from __future__ import annotations

import argparse
from pathlib import Path
import time

from nextoken.preprocessing import PreprocessingConfig, run_preprocessing_pipeline

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "preprocessing.json"


def main() -> None:
    parser = argparse.ArgumentParser(description="Preprocess and split a NexToken corpus.")
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG,
        help="Path to preprocessing JSON config.",
    )
    args = parser.parse_args()

    config = PreprocessingConfig.from_json(args.config)
    start = time.perf_counter()
    metadata = run_preprocessing_pipeline(config, project_root=PROJECT_ROOT)
    elapsed = time.perf_counter() - start

    raw = metadata["raw_stats"]
    cleaned = metadata["cleaned_stats"]
    splits = metadata["splits"]

    print(f"Preprocessing completed in {elapsed:.2f}s")
    print(f"Raw documents:     {raw['documents']:,} ({raw['total_words']:,} words, {raw['unique_chars']:,} unique chars)")
    print(f"Cleaned documents: {cleaned['documents']:,} ({cleaned['total_words']:,} words, {cleaned['unique_chars']:,} unique chars)")
    print(f"Dropped:           {metadata['dropped_documents']}")
    print(f"CRLF remaining:    {cleaned['carriage_returns']}")
    print(
        f"Splits (docs):     train={splits['train_documents']:,}, "
        f"val={splits['validation_documents']:,}, test={splits['test_documents']:,}"
    )
    print(f"Metadata saved to: {config.processed_dir}/{config.metadata_filename}")


if __name__ == "__main__":
    main()
