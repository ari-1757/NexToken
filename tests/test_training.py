"""Unit tests for nextoken.training (trainer, logger, checkpoint)."""

from __future__ import annotations

import json

import pytest

from nextoken.training import (
    TokenizerTrainer,
    TrainingConfig,
    TrainingLogger,
    load_checkpoint,
)


@pytest.mark.parametrize("algorithm", ["bpe", "byte_bpe", "wordpiece", "unigram"])
def test_trainer_with_logger_and_checkpoint(tmp_path, algorithm: str) -> None:
    corpus = [
        "Hello world! NexToken training engine test.",
        "Subword tokenization: WordPiece, Unigram, BPE, Byte-BPE.",
    ] * 15

    log_path = tmp_path / f"{algorithm}.jsonl"
    ckpt_dir = tmp_path / f"ckpt_{algorithm}"
    cfg = TrainingConfig(
        algorithm=algorithm,
        vocab_size=340,
        min_pair_frequency=2,
        seed_vocab_size=600,
    )

    trainer = TokenizerTrainer(
        cfg,
        logger=TrainingLogger(log_path),
        checkpoint_dir=ckpt_dir,
    )
    tok = trainer.train(corpus)
    assert tok.is_trained

    # Check JSONL log events
    events = [
        json.loads(line)
        for line in log_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert [e["event"] for e in events] == ["train_start", "train_end", "checkpoint_saved"]
    assert all("memory_rss_mb" in e for e in events)

    # Restore from checkpoint and verify identical outputs
    restored, manifest = load_checkpoint(ckpt_dir)
    assert manifest["algorithm"] == algorithm
    assert restored.vocab == tok.vocab
    sample = corpus[0]
    assert restored.encode(sample) == tok.encode(sample)
    assert restored.decode(restored.encode(sample)) == sample


def test_trainer_invalid_algorithm_raises() -> None:
    trainer = TokenizerTrainer(TrainingConfig(algorithm="unknown_algo"))
    with pytest.raises(ValueError, match="Unsupported algorithm"):
        trainer.train(["hello"])
