"""Local REST API and Interactive Playground server for NexToken."""

from __future__ import annotations

from dataclasses import asdict
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

from nextoken.algorithms.base import BaseTokenizer
from nextoken.algorithms.byte_bpe import BYTE_DECODER, ByteLevelBPETokenizer
from nextoken.serialization import load_tokenizer
from nextoken.visualization.segmentation import inspect_segmentation
from nextoken.vocabulary.statistics import compute_vocabulary_stats


def _display_token(tokenizer: BaseTokenizer, token: str) -> str:
    if isinstance(tokenizer, ByteLevelBPETokenizer):
        raw = bytes(BYTE_DECODER[ch] for ch in token if ch in BYTE_DECODER)
        try:
            return raw.decode("utf-8")
        except UnicodeDecodeError:
            return token
    return token


class ModelRegistry:
    """Discovers and caches saved NexToken models from a directory."""

    def __init__(self, models_dir: Path | str = "models") -> None:
        self.models_dir = Path(models_dir)
        self._models: dict[str, BaseTokenizer] = {}
        self.refresh()

    def refresh(self) -> list[str]:
        if not self.models_dir.exists():
            return []
        for entry in sorted(self.models_dir.iterdir()):
            if entry.is_dir() and (entry / "tokenizer.json").exists():
                if entry.name not in self._models:
                    self._models[entry.name] = load_tokenizer(entry)
        return sorted(self._models.keys())

    def list_models(self) -> list[dict[str, Any]]:
        self.refresh()
        items: list[dict[str, Any]] = []
        for name, tok in self._models.items():
            stats = compute_vocabulary_stats(tok.vocab)
            items.append(
                {
                    "name": name,
                    "algorithm": tok.algorithm_name,
                    "vocab_size": tok.vocab_size,
                    "special_tokens": tok.special_tokens.to_dict(),
                    "vocab_stats": stats.to_dict(),
                    "training_metadata": tok.training_metadata,
                }
            )
        return items

    def get(self, name: str) -> BaseTokenizer:
        if name not in self._models:
            self.refresh()
        if name not in self._models:
            raise KeyError(f"Unknown model {name!r}.")
        return self._models[name]

    def names(self) -> list[str]:
        self.refresh()
        return list(self._models.keys())

    def query_vocab(
        self,
        model_name: str,
        *,
        query: str = "",
        sort_by: str = "id",
        offset: int = 0,
        limit: int = 50,
    ) -> dict[str, Any]:
        tok = self.get(model_name)
        special_ids = tok.vocab.special_ids
        q_lower = query.lower()

        rows: list[dict[str, Any]] = []
        for tid, raw_tok in enumerate(tok.vocab.tokens):
            disp = _display_token(tok, raw_tok)
            if q_lower and (q_lower not in disp.lower()) and (q_lower not in raw_tok.lower()) and (q_lower != str(tid)):
                continue
            rows.append(
                {
                    "id": tid,
                    "token": raw_tok,
                    "display_token": disp,
                    "frequency": tok.vocab.frequency(raw_tok),
                    "length": len(disp),
                    "is_special": tid in special_ids,
                }
            )

        if sort_by == "freq_desc":
            rows.sort(key=lambda r: (-r["frequency"], r["id"]))
        elif sort_by == "len_desc":
            rows.sort(key=lambda r: (-r["length"], r["id"]))
        else:
            rows.sort(key=lambda r: r["id"])

        total = len(rows)
        safe_offset = max(0, offset)
        safe_limit = max(1, min(limit, 500))
        return {
            "model": model_name,
            "algorithm": tok.algorithm_name,
            "total_matching": total,
            "offset": safe_offset,
            "limit": safe_limit,
            "items": rows[safe_offset : safe_offset + safe_limit],
        }


def _load_ui_html() -> str:
    ui_path = Path(__file__).resolve().parent / "ui.html"
    return ui_path.read_text(encoding="utf-8")


def create_handler(registry: ModelRegistry) -> type[BaseHTTPRequestHandler]:
    """Bind a ThreadingHTTPServer handler class to a ModelRegistry instance."""

    class PlaygroundHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _send_json(self, status: int, payload: dict[str, Any]) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _send_html(self, html_text: str) -> None:
            body = html_text.encode("utf-8")
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            if parsed.path in ("/", "/index.html"):
                self._send_html(_load_ui_html())
                return
            if parsed.path == "/api/health":
                self._send_json(
                    HTTPStatus.OK,
                    {"status": "ok", "models": registry.names()},
                )
                return
            if parsed.path == "/api/models":
                self._send_json(HTTPStatus.OK, {"models": registry.list_models()})
                return
            if parsed.path == "/api/vocab":
                qs = parse_qs(parsed.query)
                model_name = qs.get("model", [""])[0]
                if not model_name:
                    names = registry.names()
                    if not names:
                        self._send_json(HTTPStatus.NOT_FOUND, {"error": "No models available."})
                        return
                    model_name = names[0]
                try:
                    payload = registry.query_vocab(
                        model_name,
                        query=qs.get("q", [""])[0],
                        sort_by=qs.get("sort", ["id"])[0],
                        offset=int(qs.get("offset", ["0"])[0]),
                        limit=int(qs.get("limit", ["50"])[0]),
                    )
                except KeyError as exc:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": str(exc)})
                    return
                except ValueError as exc:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                    return
                self._send_json(HTTPStatus.OK, payload)
                return

            self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown path: {parsed.path}"})

        def do_POST(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            if parsed.path != "/api/encode":
                self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown path: {parsed.path}"})
                return

            content_len = int(self.headers.get("Content-Length", "0"))
            raw_body = self.rfile.read(content_len)
            try:
                req = json.loads(raw_body.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": f"Invalid JSON: {exc}"})
                return

            text = req.get("text", "")
            if not isinstance(text, str):
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "'text' must be a string."})
                return

            requested_models = req.get("models")
            if not requested_models:
                requested_models = registry.names()
            if not requested_models:
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "No models loaded."})
                return

            add_bos = bool(req.get("add_bos", False))
            add_eos = bool(req.get("add_eos", False))

            comparisons: list[dict[str, Any]] = []
            for model_name in requested_models:
                try:
                    tok = registry.get(str(model_name))
                except KeyError as exc:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": str(exc)})
                    return
                report = inspect_segmentation(tok, text, add_bos=add_bos, add_eos=add_eos)
                payload = report.to_dict()
                payload["model"] = str(model_name)
                payload["vocab_size"] = tok.vocab_size
                comparisons.append(payload)

            self._send_json(HTTPStatus.OK, {"text": text, "results": comparisons})

    return PlaygroundHandler


def create_server(
    models_dir: Path | str = "models",
    *,
    host: str = "127.0.0.1",
    port: int = 8765,
) -> tuple[ThreadingHTTPServer, ModelRegistry]:
    """Create a configured ThreadingHTTPServer without blocking."""
    registry = ModelRegistry(models_dir)
    handler_cls = create_handler(registry)
    server = ThreadingHTTPServer((host, port), handler_cls)
    return server, registry


def serve_playground(
    models_dir: Path | str = "models",
    *,
    host: str = "127.0.0.1",
    port: int = 8765,
) -> None:
    """Start the blocking NexToken Playground & Vocabulary Explorer HTTP server."""
    server, registry = create_server(models_dir, host=host, port=port)
    print(f"NexToken Playground running at http://{host}:{port}")
    print(f"Loaded models ({len(registry.names())}): {registry.names()}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down NexToken Playground.")
    finally:
        server.server_close()
