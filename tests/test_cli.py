"""End-to-end smoke tests for the `python -m nextoken` CLI."""

from __future__ import annotations

from nextoken.cli.main import main


def test_cli_inspect_train_encode(tmp_path, capsys) -> None:
    corpus = tmp_path / "mini.txt"
    corpus.write_text(
        "\n\n".join(
            [
                "NexToken builds modular tokenizers in Python.",
                "Adaptive merging compares frequency and dispersion.",
                "Multilingual Unicode: café, Ωmega, 日本語, 🚀.",
            ]
            * 5
        ),
        encoding="utf-8",
    )

    # 1. inspect
    rc = main(["inspect", str(corpus)])
    assert rc == 0
    out = capsys.readouterr().out
    assert "UTF-8 valid:   True" in out
    assert "Documents:     15" in out

    # 2. train NAM model
    model_dir = tmp_path / "model_nam"
    rc = main(
        [
            "train",
            "--algorithm",
            "nam",
            "--vocab-size",
            "320",
            "--input",
            str(corpus),
            "--output",
            str(model_dir),
        ]
    )
    assert rc == 0
    assert (model_dir / "tokenizer.json").exists()
    assert (model_dir / "merges.txt").exists()

    # 3. encode with round-trip verification
    rc = main(["encode", "--model", str(model_dir), "--text", "Hello 🚀 café!"])
    assert rc == 0
    enc_out = capsys.readouterr().out
    assert "Round-trip: OK" in enc_out
    assert "0 UNK" in enc_out
