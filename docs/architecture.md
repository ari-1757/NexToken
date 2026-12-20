# NexToken Architecture

NexToken is a modular, CPU-first Python 3.12 framework for training, evaluating, serializing, and comparing text tokenization algorithms.

## Package Layout (`src/nextoken/`)

```text
src/nextoken/
├── datasets/       # UTF-8 validation, delimited/JSONL I/O, corpus stats, document splitting
├── preprocessing/  # Unicode inspection, NFC/NFD/NFKC/NFKD normalization, cleaners, filters, SHA-256 dedup
├── vocabulary/     # SpecialTokens, Vocabulary, VocabularyBuilder, VocabularyStats
├── algorithms/     # BaseTokenizer + 7 tokenizers (character, word, bpe, byte_bpe, wordpiece, unigram, nam)
├── training/       # TrainingConfig, build_tokenizer, TokenizerTrainer, TrainingLogger, checkpoints
├── encoding/       # Encoder, EncodedSequence, compute_offsets, pad_sequence, truncate_sequence, encode_batch
├── decoding/       # Decoder, RoundTripReport, verify_round_trip
├── serialization/  # Algorithm-aware save/load (tokenizer.json, vocabulary.json, merges.txt, unigram_scores.json)
├── evaluation/     # 6 domain probes + unseen split metrics, psutil RSS memory, JSON/CSV/Markdown reports
├── visualization/  # Token segmentation inspector (ANSI/HTML) & matplotlib benchmark charts
└── cli/            # `python -m nextoken` (inspect, preprocess, train, encode, benchmark, visualize)
```

## Design Principles

1. **Unicode Preservation:** Non-ASCII text is preserved by default (`NFC` normalization, `lowercase=False`, `remove_control_chars=True` keeping `\n` and `\t`).
2. **Document-Level Splitting:** Splits (`90%` train / `5%` validation / `5%` test) are performed on whole documents to prevent cross-split leakage.
3. **Unified Tokenizer Contract:** Every algorithm inherits from `BaseTokenizer` (`train`, `tokenize`, `encode`, `decode`, `encode_batch`, `decode_batch`, `save`, `load`) and uses `SpecialTokens` (`[UNK]`, `[PAD]`, `[BOS]`, `[EOS]`, `[MASK]`).
4. **Algorithm-Aware Serialization:** Saved model directories always include `tokenizer.json`, `vocabulary.json`, `config.json`, and `metadata.json`, plus `merges.txt` for merge-based models (`bpe`, `byte_bpe`, `nam`) or `unigram_scores.json` for `unigram`.
5. **Reproducible Evaluation:** `evaluate_tokenizer` measures compression (`bytes/token`, `tokens/word`, `chars/token`), `unknown_rate`, `round_trip_accuracy`, encoding/decoding throughput, and process RSS memory under identical splits and domain probes.
