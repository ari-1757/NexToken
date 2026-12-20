"""UTF-8 and raw file validation utilities."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True, slots=True)
class ValidationResult:
    """Result of validating a corpus file's encoding and basic integrity."""

    path: Path
    exists: bool
    size_bytes: int
    valid_utf8: bool
    error: str | None = None


def validate_utf8_file(path: Path | str, *, chunk_size: int = 1024 * 1024) -> ValidationResult:
    """Stream-validate that a file exists and contains valid UTF-8 bytes."""
    import codecs

    file_path = Path(path)
    if not file_path.exists():
        return ValidationResult(
            path=file_path,
            exists=False,
            size_bytes=0,
            valid_utf8=False,
            error="File does not exist.",
        )

    size_bytes = file_path.stat().st_size
    decoder = codecs.getincrementaldecoder("utf-8")(errors="strict")

    try:
        with file_path.open("rb") as handle:
            while chunk := handle.read(chunk_size):
                decoder.decode(chunk, final=False)
        decoder.decode(b"", final=True)
    except UnicodeDecodeError as exc:
        return ValidationResult(
            path=file_path,
            exists=True,
            size_bytes=size_bytes,
            valid_utf8=False,
            error=str(exc),
        )

    return ValidationResult(
        path=file_path,
        exists=True,
        size_bytes=size_bytes,
        valid_utf8=True,
    )
