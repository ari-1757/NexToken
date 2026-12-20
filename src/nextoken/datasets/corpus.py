"""Corpus document I/O helpers supporting delimited text and JSONL formats."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
import json
from pathlib import Path


@dataclass(frozen=True, slots=True)
class Document:
    """A single corpus document with optional identifier and metadata."""

    text: str
    doc_id: int | None = None


def read_delimited_documents(
    path: Path | str,
    *,
    separator: str = "\n\n",
    encoding: str = "utf-8",
    drop_empty: bool = True,
) -> list[str]:
    """Read a UTF-8 corpus file and split it into documents on `separator`."""
    file_path = Path(path)
    raw = file_path.read_bytes().decode(encoding)
    normalized = raw.replace("\r\n", "\n").replace("\r", "\n")
    parts = normalized.split(separator)
    if drop_empty:
        return [part for part in parts if part.strip()]
    return parts


def write_delimited_documents(
    documents: Iterable[str],
    path: Path | str,
    *,
    separator: str = "\n\n",
    encoding: str = "utf-8",
) -> int:
    """Write documents with LF line endings separated by `separator`. Returns count."""
    file_path = Path(path)
    file_path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with file_path.open("w", encoding=encoding, newline="\n") as handle:
        for idx, doc in enumerate(documents):
            if idx > 0:
                handle.write(separator)
            handle.write(doc)
            count += 1
    return count


def read_jsonl_documents(
    path: Path | str,
    *,
    text_field: str = "text",
    encoding: str = "utf-8",
) -> list[str]:
    """Read documents from a JSONL file where each line is a JSON object."""
    file_path = Path(path)
    documents: list[str] = []
    with file_path.open("r", encoding=encoding) as handle:
        for line_num, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            record = json.loads(stripped)
            if not isinstance(record, dict) or text_field not in record:
                raise ValueError(
                    f"Line {line_num} in {file_path} missing field {text_field!r}."
                )
            text = record[text_field]
            if not isinstance(text, str):
                raise TypeError(
                    f"Field {text_field!r} on line {line_num} must be a string."
                )
            documents.append(text)
    return documents


def write_jsonl_documents(
    documents: Iterable[str],
    path: Path | str,
    *,
    text_field: str = "text",
    encoding: str = "utf-8",
) -> int:
    """Write documents as UTF-8 JSONL (safe for documents with arbitrary newlines)."""
    file_path = Path(path)
    file_path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with file_path.open("w", encoding=encoding, newline="\n") as handle:
        for idx, doc in enumerate(documents):
            record = {"id": idx, text_field: doc}
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            count += 1
    return count
