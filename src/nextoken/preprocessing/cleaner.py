"""Line-ending, control-character, and whitespace cleaning helpers."""

from __future__ import annotations

import re
import unicodedata

_HORIZONTAL_WS_RE = re.compile(r"[^\S\n]+")


def normalize_line_endings(text: str) -> str:
    """Convert CRLF and lone CR line endings to LF."""
    return text.replace("\r\n", "\n").replace("\r", "\n")


def strip_control_chars(
    text: str,
    *,
    preserve_newlines: bool = True,
    preserve_tabs: bool = True,
) -> str:
    """Remove Unicode control characters (category Cc) except preserved whitespace."""
    allowed: set[str] = set()
    if preserve_newlines:
        allowed.add("\n")
    if preserve_tabs:
        allowed.add("\t")

    out: list[str] = []
    changed = False
    for char in text:
        if char in allowed or unicodedata.category(char) != "Cc":
            out.append(char)
        else:
            changed = True
    return "".join(out) if changed else text


def remove_soft_hyphens(text: str) -> str:
    """Remove invisible soft hyphen format characters (U+00AD)."""
    return text.replace("\u00ad", "") if "\u00ad" in text else text


def normalize_nbsp(text: str) -> str:
    """Replace non-breaking spaces (U+00A0) with regular ASCII spaces."""
    return text.replace("\u00a0", " ") if "\u00a0" in text else text


def collapse_horizontal_whitespace(text: str) -> str:
    """Collapse runs of horizontal whitespace within each line to a single space."""
    return _HORIZONTAL_WS_RE.sub(" ", text)
