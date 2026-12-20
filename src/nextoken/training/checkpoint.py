"""Training checkpoint persistence for trained NexToken snapshots."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

from nextoken.algorithms.base import BaseTokenizer
from nextoken.serialization import load_tokenizer, save_tokenizer


def save_checkpoint(
    tokenizer: BaseTokenizer,
    checkpoint_dir: Path | str,
    *,
    tag: str = "final",
    extra_metadata: dict[str, Any] | None = None,
) -> Path:
    """Save a model snapshot and checkpoint metadata manifest under `checkpoint_dir`."""
    ckpt_dir = Path(checkpoint_dir)
    model_dir = ckpt_dir / "model"
    save_tokenizer(tokenizer, model_dir, extra_metadata=extra_metadata)

    manifest = {
        "saved_at_utc": datetime.now(timezone.utc).isoformat(),
        "tag": tag,
        "algorithm": tokenizer.algorithm_name,
        "vocab_size": tokenizer.vocab_size,
        "training": tokenizer.training_metadata,
        "model_dir": "model",
    }
    manifest_path = ckpt_dir / "checkpoint.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return ckpt_dir


def load_checkpoint(checkpoint_dir: Path | str) -> tuple[BaseTokenizer, dict[str, Any]]:
    """Restore a tokenizer and its checkpoint metadata from `checkpoint_dir`."""
    ckpt_dir = Path(checkpoint_dir)
    manifest_path = ckpt_dir / "checkpoint.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Missing checkpoint manifest: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    model_dir = ckpt_dir / manifest.get("model_dir", "model")
    tokenizer = load_tokenizer(model_dir)
    return tokenizer, manifest
