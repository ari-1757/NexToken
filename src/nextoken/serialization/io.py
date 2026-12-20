"""Algorithm-aware tokenizer serialization and loading."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

from nextoken.algorithms.base import BaseTokenizer
from nextoken.algorithms.bpe import BPETokenizer
from nextoken.algorithms.byte_bpe import ByteLevelBPETokenizer
from nextoken.algorithms.character import CharacterTokenizer
from nextoken.algorithms.nextoken_algorithm import NAMTokenizer
from nextoken.algorithms.unigram import UnigramTokenizer
from nextoken.algorithms.word import WordTokenizer
from nextoken.algorithms.wordpiece import WordPieceTokenizer
from nextoken.vocabulary.special_tokens import SpecialTokens
from nextoken.vocabulary.vocab import Vocabulary

FORMAT_VERSION = 1
MERGES_HEADER = "# nextoken-merges-v1 (JSON [left, right] per line)"


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def _write_merges(path: Path, merges: list[tuple[str, str]]) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write(MERGES_HEADER + "\n")
        for left, right in merges:
            handle.write(json.dumps([left, right], ensure_ascii=False) + "\n")


def _read_merges(path: Path) -> list[tuple[str, str]]:
    merges: list[tuple[str, str]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_num, raw_line in enumerate(handle, start=1):
            line = raw_line.rstrip("\n")
            if not line or line.startswith("#"):
                continue
            pair = json.loads(line)
            if (
                not isinstance(pair, list)
                or len(pair) != 2
                or not isinstance(pair[0], str)
                or not isinstance(pair[1], str)
            ):
                raise ValueError(f"Invalid merge entry on line {line_num} of {path}.")
            merges.append((pair[0], pair[1]))
    return merges


def save_tokenizer(
    tokenizer: BaseTokenizer,
    model_dir: Path | str,
    *,
    extra_metadata: dict[str, Any] | None = None,
) -> Path:
    """Save tokenizer artifacts to `model_dir` in algorithm-aware layout."""
    out_dir = Path(model_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    config = tokenizer.get_config()
    vocab_dict = tokenizer.vocab.to_dict()
    merges = tokenizer.get_merges()
    unigram_scores = tokenizer.scores if isinstance(tokenizer, UnigramTokenizer) else None

    metadata: dict[str, Any] = {
        "format_version": FORMAT_VERSION,
        "saved_at_utc": datetime.now(timezone.utc).isoformat(),
        "algorithm": tokenizer.algorithm_name,
        "vocab_size": tokenizer.vocab_size,
        "is_trained": tokenizer.is_trained,
        "has_merges": merges is not None,
        "has_unigram_scores": unigram_scores is not None,
        "training": tokenizer.training_metadata,
    }
    if extra_metadata:
        metadata["extra"] = extra_metadata

    _write_json(out_dir / "config.json", config)
    _write_json(out_dir / "vocabulary.json", vocab_dict)
    _write_json(out_dir / "metadata.json", metadata)

    if merges is not None:
        _write_merges(out_dir / "merges.txt", merges)
    if unigram_scores is not None:
        _write_json(out_dir / "unigram_scores.json", unigram_scores)

    manifest: dict[str, Any] = {
        "format_version": FORMAT_VERSION,
        "algorithm": tokenizer.algorithm_name,
        "files": {
            "config": "config.json",
            "vocabulary": "vocabulary.json",
            "metadata": "metadata.json",
        },
        "config": config,
    }
    if merges is not None:
        manifest["files"]["merges"] = "merges.txt"
    if unigram_scores is not None:
        manifest["files"]["unigram_scores"] = "unigram_scores.json"

    _write_json(out_dir / "tokenizer.json", manifest)
    return out_dir


def load_tokenizer(model_dir: Path | str) -> BaseTokenizer:
    """Load and validate a saved tokenizer directory."""
    in_dir = Path(model_dir)
    tokenizer_path = in_dir / "tokenizer.json"
    if not tokenizer_path.exists():
        raise FileNotFoundError(f"Missing tokenizer manifest: {tokenizer_path}")

    manifest = json.loads(tokenizer_path.read_text(encoding="utf-8"))
    files = manifest.get("files", {})
    config_path = in_dir / files.get("config", "config.json")
    vocab_path = in_dir / files.get("vocabulary", "vocabulary.json")
    metadata_path = in_dir / files.get("metadata", "metadata.json")

    config = json.loads(config_path.read_text(encoding="utf-8"))
    vocab = Vocabulary.load(vocab_path)
    metadata = (
        json.loads(metadata_path.read_text(encoding="utf-8"))
        if metadata_path.exists()
        else {}
    )

    algorithm = str(config.get("algorithm", "")).lower()
    special_raw = config.get("special_tokens")
    special = (
        SpecialTokens.from_dict(special_raw)
        if isinstance(special_raw, dict)
        else vocab.special_tokens
    )

    if algorithm == "character":
        tokenizer: BaseTokenizer = CharacterTokenizer(
            vocab_size=config.get("vocab_size"),
            min_frequency=int(config.get("min_frequency", 1)),
            special_tokens=special,
        )
    elif algorithm == "word":
        tokenizer = WordTokenizer(
            vocab_size=config.get("vocab_size"),
            min_frequency=int(config.get("min_frequency", 1)),
            pattern=config["pattern"],
            special_tokens=special,
        )
    elif algorithm in {"bpe", "byte_bpe", "nam"}:
        if algorithm == "nam":
            tokenizer = NAMTokenizer(
                vocab_size=int(config["vocab_size"]),
                min_pair_frequency=int(config.get("min_pair_frequency", 2)),
                alpha=float(config.get("alpha", 0.55)),
                beta=float(config.get("beta", 0.20)),
                gamma=float(config.get("gamma", 0.15)),
                delta=float(config.get("delta", 0.10)),
                candidate_pool_size=int(config.get("candidate_pool_size", 256)),
                max_merged_bytes=int(config.get("max_merged_bytes", 12)),
                penalize_category_mix=bool(config.get("penalize_category_mix", True)),
                freq_scale=str(config.get("freq_scale", "log")),
                pattern=config["pattern"],
                max_cache_size=int(config.get("max_cache_size", 50_000)),
                special_tokens=special,
            )
        else:
            cls = ByteLevelBPETokenizer if algorithm == "byte_bpe" else BPETokenizer
            tokenizer = cls(
                vocab_size=int(config["vocab_size"]),
                min_pair_frequency=int(config.get("min_pair_frequency", 2)),
                pattern=config["pattern"],
                max_cache_size=int(config.get("max_cache_size", 50_000)),
                special_tokens=special,
            )
        merges_filename = files.get("merges", "merges.txt")
        merges = _read_merges(in_dir / merges_filename)
        tokenizer._set_merges(merges)
    elif algorithm == "wordpiece":
        tokenizer = WordPieceTokenizer(
            vocab_size=int(config["vocab_size"]),
            min_pair_frequency=int(config.get("min_pair_frequency", 2)),
            continuation_prefix=str(config.get("continuation_prefix", "##")),
            pattern=config["pattern"],
            max_input_chars_per_word=int(config.get("max_input_chars_per_word", 200)),
            max_cache_size=int(config.get("max_cache_size", 50_000)),
            special_tokens=special,
        )
    elif algorithm == "unigram":
        tokenizer = UnigramTokenizer(
            vocab_size=int(config["vocab_size"]),
            seed_vocab_size=config.get("seed_vocab_size"),
            max_subword_length=int(config.get("max_subword_length", 16)),
            shrinking_factor=float(config.get("shrinking_factor", 0.75)),
            n_sub_iterations=int(config.get("n_sub_iterations", 2)),
            pattern=config["pattern"],
            max_cache_size=int(config.get("max_cache_size", 50_000)),
            special_tokens=special,
        )
        scores_filename = files.get("unigram_scores", "unigram_scores.json")
        raw_scores = json.loads((in_dir / scores_filename).read_text(encoding="utf-8"))
        tokenizer._set_scores({str(k): float(v) for k, v in raw_scores.items()})
    else:
        raise ValueError(f"Unsupported tokenizer algorithm {algorithm!r} in {in_dir}.")

    tokenizer.vocab = vocab
    tokenizer.is_trained = bool(metadata.get("is_trained", True))
    training_meta = metadata.get("training", {})
    tokenizer.training_metadata = training_meta if isinstance(training_meta, dict) else {}

    # Integrity check
    expected_size = metadata.get("vocab_size")
    if expected_size is not None and tokenizer.vocab_size != int(expected_size):
        raise ValueError(
            f"Vocabulary integrity mismatch: expected {expected_size}, got {tokenizer.vocab_size}."
        )

    return tokenizer
