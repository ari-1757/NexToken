"""Integration tests for the NexToken Playground REST API and UI."""

from __future__ import annotations

import json
import threading
import urllib.request

from nextoken.algorithms import BPETokenizer, NAMTokenizer
from nextoken.playground import create_server


def test_playground_api_and_ui(tmp_path) -> None:
    corpus = [
        "NexToken playground tests interactive tokenization and vocabulary search.",
        "Adaptive merging compares frequency, dispersion, and PMI cohesion.",
    ] * 10

    bpe = BPETokenizer(vocab_size=200, min_pair_frequency=2).train(corpus)
    nam = NAMTokenizer(vocab_size=340, min_pair_frequency=2).train(corpus)
    bpe.save(tmp_path / "bpe_test")
    nam.save(tmp_path / "nam_test")

    server, registry = create_server(tmp_path, host="127.0.0.1", port=0)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    try:
        base = f"http://127.0.0.1:{port}"
        assert set(registry.names()) == {"bpe_test", "nam_test"}

        # 1. HTML UI
        with urllib.request.urlopen(f"{base}/") as resp:
            assert resp.status == 200
            html = resp.read().decode("utf-8")
            assert "NexToken Playground" in html

        # 2. GET /api/models
        with urllib.request.urlopen(f"{base}/api/models") as resp:
            models_data = json.loads(resp.read().decode("utf-8"))
            assert len(models_data["models"]) == 2

        # 3. POST /api/encode
        req = urllib.request.Request(
            f"{base}/api/encode",
            data=json.dumps({"text": "NexToken 🚀!", "models": ["bpe_test", "nam_test"]}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req) as resp:
            enc_data = json.loads(resp.read().decode("utf-8"))
            assert len(enc_data["results"]) == 2
            nam_res = enc_data["results"][1]
            assert nam_res["unknown_tokens"] == 0
            assert nam_res["round_trip_ok"] is True

        # 4. GET /api/vocab
        with urllib.request.urlopen(f"{base}/api/vocab?model=nam_test&q=UNK&limit=10") as resp:
            vocab_data = json.loads(resp.read().decode("utf-8"))
            assert vocab_data["total_matching"] >= 1
            assert any(item["display_token"] == "[UNK]" for item in vocab_data["items"])
    finally:
        server.shutdown()
        server.server_close()
