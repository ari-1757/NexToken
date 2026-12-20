"""Token segmentation inspection and terminal/HTML visualization helpers."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import html
import time

from nextoken.algorithms.base import BaseTokenizer
from nextoken.algorithms.byte_bpe import BYTE_DECODER, ByteLevelBPETokenizer

_ANSI_BG_COLORS = (
    "\x1b[48;5;24m",
    "\x1b[48;5;28m",
    "\x1b[48;5;58m",
    "\x1b[48;5;94m",
    "\x1b[48;5;90m",
    "\x1b[48;5;23m",
)
_ANSI_RESET = "\x1b[0m"

_HTML_PALETTE = (
    "#dbeafe",
    "#dcfce7",
    "#fef3c7",
    "#fce7f3",
    "#ede9fe",
    "#cffafe",
)


@dataclass(frozen=True, slots=True)
class TokenSpanView:
    """Display metadata for a single token in a segmented string."""

    index: int
    token: str
    display_token: str
    token_id: int
    char_length: int
    is_unk: bool


@dataclass(frozen=True, slots=True)
class SegmentationReport:
    """Complete segmentation analysis for one input string."""

    algorithm: str
    text: str
    total_tokens: int
    total_chars: int
    total_bytes_utf8: int
    bytes_per_token: float
    chars_per_token: float
    unknown_tokens: int
    encode_ms: float
    round_trip_ok: bool
    spans: list[TokenSpanView]

    def to_dict(self) -> dict[str, object]:
        payload = asdict(self)
        payload["spans"] = [asdict(s) for s in self.spans]
        return payload


def _display_token(tokenizer: BaseTokenizer, token: str) -> str:
    if isinstance(tokenizer, ByteLevelBPETokenizer):
        raw = bytes(BYTE_DECODER[ch] for ch in token if ch in BYTE_DECODER)
        try:
            return raw.decode("utf-8")
        except UnicodeDecodeError:
            return token
    return token


def inspect_segmentation(
    tokenizer: BaseTokenizer,
    text: str,
    *,
    add_bos: bool = False,
    add_eos: bool = False,
) -> SegmentationReport:
    """Tokenize `text` and collect token IDs, lengths, compression, and timing."""
    t0 = time.perf_counter()
    tokens = tokenizer.tokenize(text)
    ids = tokenizer.encode(text, add_bos=add_bos, add_eos=add_eos)
    encode_ms = round((time.perf_counter() - t0) * 1000.0, 4)

    if add_bos:
        tokens = [tokenizer.special_tokens.bos] + tokens
    if add_eos:
        tokens = tokens + [tokenizer.special_tokens.eos]

    decoded = tokenizer.decode(ids)
    unk_id = tokenizer.vocab.unk_id
    spans: list[TokenSpanView] = []
    unk_count = 0

    for idx, (tok, tid) in enumerate(zip(tokens, ids)):
        is_unk = tid == unk_id
        if is_unk:
            unk_count += 1
        disp = _display_token(tokenizer, tok)
        spans.append(
            TokenSpanView(
                index=idx,
                token=tok,
                display_token=disp,
                token_id=tid,
                char_length=len(disp),
                is_unk=is_unk,
            )
        )

    n_bytes = len(text.encode("utf-8"))
    n_chars = len(text)
    denom = max(1, len(ids))

    return SegmentationReport(
        algorithm=tokenizer.algorithm_name,
        text=text,
        total_tokens=len(ids),
        total_chars=n_chars,
        total_bytes_utf8=n_bytes,
        bytes_per_token=round(n_bytes / denom, 4),
        chars_per_token=round(n_chars / denom, 4),
        unknown_tokens=unk_count,
        encode_ms=encode_ms,
        round_trip_ok=(decoded == text),
        spans=spans,
    )


def format_segmentation_ansi(report: SegmentationReport, *, use_color: bool = True) -> str:
    """Render segmented tokens and summary stats for terminal output."""
    if use_color:
        pieces = [
            f"{_ANSI_BG_COLORS[s.index % len(_ANSI_BG_COLORS)]} {s.display_token!r} ({s.token_id}) {_ANSI_RESET}"
            for s in report.spans
        ]
    else:
        pieces = [f"[{s.display_token!r}:{s.token_id}]" for s in report.spans]

    lines = [
        f"Algorithm:  {report.algorithm} | Tokens: {report.total_tokens} | "
        f"B/tok: {report.bytes_per_token:.2f} | Ch/tok: {report.chars_per_token:.2f} | "
        f"UNK: {report.unknown_tokens} | Time: {report.encode_ms:.3f} ms | "
        f"Round-trip: {'OK' if report.round_trip_ok else 'MISMATCH'}",
        "Segments:   " + " ".join(pieces),
    ]
    return "\n".join(lines)


def render_segmentation_html(report: SegmentationReport) -> str:
    """Render a standalone HTML snippet with color-coded tokens and metrics."""
    chips: list[str] = []
    for span in report.spans:
        bg = "#fee2e2" if span.is_unk else _HTML_PALETTE[span.index % len(_HTML_PALETTE)]
        escaped = html.escape(span.display_token).replace(" ", "&nbsp;").replace("\n", "\\n")
        chips.append(
            f'<span title="id={span.token_id}, len={span.char_length}" '
            f'style="display:inline-block;background:{bg};border:1px solid #cbd5e1;'
            f'border-radius:4px;padding:2px 6px;margin:2px;font-family:monospace;">'
            f'{escaped}<sub style="color:#475569;margin-left:4px;">{span.token_id}</sub></span>'
        )

    return (
        '<div style="font-family:system-ui,sans-serif;padding:12px;border:1px solid #e2e8f0;border-radius:8px;">'
        f'<div style="font-size:13px;color:#334155;margin-bottom:8px;">'
        f'<strong>{html.escape(report.algorithm)}</strong> &middot; '
        f'{report.total_tokens} tokens &middot; '
        f'{report.bytes_per_token:.2f} B/tok &middot; '
        f'{report.unknown_tokens} UNK &middot; '
        f'{report.encode_ms:.3f} ms &middot; '
        f'Round-trip: {"OK" if report.round_trip_ok else "MISMATCH"}'
        f'</div>'
        f'<div>{"".join(chips)}</div>'
        '</div>'
    )
