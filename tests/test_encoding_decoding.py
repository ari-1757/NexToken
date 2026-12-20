"""Unit tests for nextoken.encoding and nextoken.decoding."""

from __future__ import annotations

import pytest

from nextoken.algorithms import BPETokenizer, ByteLevelBPETokenizer, CharacterTokenizer
from nextoken.decoding import Decoder, verify_round_trip
from nextoken.encoding import Encoder, encode_batch, pad_sequence

CORPUS = [
    "Hello world! Café naïve Ωmega 🚀.",
    "def f(x): return x * 2  # test\n",
    "Numbers 12345 and symbols @#$%.",
] * 5


def test_encoder_offsets_and_special_tokens() -> None:
    tok = BPETokenizer(vocab_size=200, min_pair_frequency=2).train(CORPUS)
    enc = Encoder(tok)
    text = "Hello Café 🚀!"
    seq = enc.encode(text, add_bos=True, add_eos=True, return_offsets=True)

    assert seq.input_ids[0] == tok.vocab.bos_id
    assert seq.input_ids[-1] == tok.vocab.eos_id
    assert seq.offsets is not None
    assert len(seq.offsets) == len(seq.input_ids)
    assert seq.offsets[0] == (0, 0)
    assert seq.offsets[-1] == (len(text), len(text))

    # Reconstruct text from interior spans
    reconstructed = "".join(text[s:e] for s, e in seq.offsets[1:-1])
    assert reconstructed == text

    dec = Decoder(tok)
    assert dec.decode(seq, skip_special_tokens=True) == text
    assert dec.decode(seq, skip_special_tokens=False) == f"[BOS]{text}[EOS]"


def test_byte_bpe_offsets_cover_multibyte_unicode() -> None:
    tok = ByteLevelBPETokenizer(vocab_size=350, min_pair_frequency=2).train(["hello world"])
    enc = Encoder(tok)
    text = "🚀 café 日本語!"
    seq = enc.encode(text, return_offsets=True)
    assert seq.offsets is not None
    assert len(seq.offsets) == len(seq.input_ids)
    assert seq.offsets[0][0] == 0
    assert seq.offsets[-1][1] == len(text)
    for start, end in seq.offsets:
        assert 0 <= start <= end <= len(text)
    assert Decoder(tok).decode(seq) == text


def test_batch_encoding_padding_and_truncation() -> None:
    tok = CharacterTokenizer().train(CORPUS)
    texts = ["Hi", "Hello world"]

    right_batch = encode_batch(tok, texts, padding=True, padding_side="right", return_offsets=True)
    assert len(right_batch) == 2
    assert len(right_batch.input_ids[0]) == len(right_batch.input_ids[1])
    assert right_batch.attention_mask[0] == [1, 1] + [0] * 9
    assert right_batch.input_ids[0][-1] == tok.vocab.pad_id

    left_batch = encode_batch(tok, ["He", "Hello world"], padding=True, max_length=5, padding_side="left")
    assert left_batch.attention_mask[0] == [0, 0, 0, 1, 1]
    assert len(left_batch.input_ids[1]) == 5
    assert Decoder(tok).decode_batch(left_batch) == ["He", "Hello"]


def test_pad_sequence_invalid_side_raises() -> None:
    with pytest.raises(ValueError, match="padding_side"):
        pad_sequence([1, 2], 4, pad_id=0, padding_side="middle")  # type: ignore[arg-type]


def test_verify_round_trip_reports_mismatches() -> None:
    tok = CharacterTokenizer().train(["abc"])
    report = verify_round_trip(tok, ["abc", "xyz"])
    assert report.total == 2
    assert report.exact_matches == 1
    assert report.mismatches == 1
    assert report.accuracy == 0.5
    assert len(report.sample_mismatches) == 1
