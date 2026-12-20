"""Unified corpus loading interface."""

from __future__ import annotations

from pathlib import Path

from nextoken.datasets.corpus import read_delimited_documents, read_jsonl_documents


def load_documents(
    path: Path | str,
    *,
    separator: str = "\n\n",
    text_field: str = "text",
) -> list[str]:
    """Load documents from a `.jsonl` or delimited text corpus file."""
    file_path = Path(path)
    if file_path.suffix.lower() == ".jsonl":
        return read_jsonl_documents(file_path, text_field=text_field)
    return read_delimited_documents(file_path, separator=separator)
