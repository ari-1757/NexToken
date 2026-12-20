# NexToken — Project Context for AI Agents

**NexToken** is a standalone experimental, modular, high-performance text tokenization research framework in Python 3.12.

- **Project root:** `D:\tokenizer project\NexToken`
- **Virtual env:** `.venv\Scripts\python.exe` (always use `.venv` Python / pytest)
- **Full blueprint:** [docs/blueprint.md](docs/blueprint.md)
- **Central goal:** Build a modular tokenizer platform to train, benchmark, compare, and optimize tokenization algorithms (Character, Word, BPE, WordPiece, Unigram, and experimental **NexToken Adaptive Merge (NAM)**) with reproducible experiments and lossless round-trip guarantees where applicable.

## Architecture (`src/nextoken/`)

- `datasets/` — loading (FineWeb, local files, JSONL), validation, corpus stats, document-level splitting
- `preprocessing/` — configurable Unicode normalization, control-char analysis, whitespace handling, filtering, deduplication, reproducible pipeline
- `vocabulary/` — token-to-ID/ID-to-token mappings, special tokens (`[UNK]`, `[PAD]`, `[BOS]`, `[EOS]`, `[MASK]`), builder, persistence
- `algorithms/` — `base.py`, `character.py`, `word.py`, `bpe.py`, `wordpiece.py`, `unigram.py`, `nextoken_algorithm.py`
- `training/` — trainers, checkpointing, logging, memory-aware CPU-first execution
- `encoding/` — encoder, batching, padding/truncation, offsets
- `decoding/` — decoder and round-trip reconstruction
- `serialization/` — algorithm-aware model saving/loading (`tokenizer.json`, `vocabulary.json`, `merges.txt`, `config.json`, `metadata.json`)
- `evaluation/` — compression ratio, tokens/word, chars/token, speed, memory, unknown rate, round-trip accuracy across text domains
- `visualization/` / `cli/` — planned after core modules

## Important Engineering Rules

1. **Do NOT blindly delete non-ASCII Unicode characters.** Inspect and preserve legitimate multilingual/accented/symbol text.
2. **Make normalization configurable.** Lowercasing must NOT be mandatory.
3. **Never modify `data/raw/fineweb_english.txt`.** Write outputs to `data/processed/`, `data/training/`, `data/validation/`, `data/evaluation/`.
4. **Document delimiter caveat:** `datasets/download_fineweb.py` originally joined FineWeb documents with `"\n\n"`. Because web documents can contain internal blank lines, naive `\n\n` splitting may split multi-paragraph documents. Prefer JSONL (one document per line) or explicit separators for any future downloads, and account for this when splitting legacy raw `.txt` files.
5. **CPU-first, incremental development.** Do not create empty placeholder files for future modules. Build, test, and verify each module before moving on.
6. **Always keep this status section accurate** as modules are completed.

## Current Project Status

- [x] Raw dataset collected: `data/raw/fineweb_english.txt` (~100.60 MB, 33,450 docs, 17.53M words, 104.25M normalized chars; CRLF on disk) via `datasets/download_fineweb.py`
- [x] Packaging & config: `pyproject.toml` (installed editable in `.venv`), `requirements.txt`, `.gitignore`, `README.md`, `configs/corpus_config.json`, `configs/preprocessing.json`, `docs/blueprint.md`
- [x] Module A (`src/nextoken/datasets/`) & Module B (`src/nextoken/preprocessing/`): UTF-8 validation, Unicode inspection/normalization, control-char/line-ending cleaning, filtering, SHA-256 exact deduplication, document-level splitting, corpus statistics, metadata pipeline (`scripts/preprocess_corpus.py`)
- [x] Tests passing: `13 passed` (`tests/test_datasets.py`, `tests/test_preprocessing.py`)
- [x] Processed splits generated (`data/processed/cleaned_corpus.txt`, `corpus_metadata.json`, `data/training/train.txt` [30,103 docs], `data/validation/validation.txt` [1,672 docs], `data/evaluation/test.txt` [1,673 docs]; 2 exact duplicates removed, 0 CRLF remaining)
- [x] Module C (`src/nextoken/vocabulary/`): `SpecialTokens`, `Vocabulary`, `VocabularyBuilder`, `statistics`
- [x] Module D algorithms (`src/nextoken/algorithms/`): `BaseTokenizer`, `CharacterTokenizer`, `WordTokenizer`, `BPETokenizer` (indexed heap-based trainer verified exact against naive reference), `ByteLevelBPETokenizer` (`byte_bpe`, 0% UNK & 100% round-trip), `WordPieceTokenizer` (likelihood-ratio scoring + `##` continuations + greedy longest-match), `UnigramTokenizer` (Viterbi EM + likelihood-loss pruning), `NAMTokenizer` (`nam`, experimental NexToken Adaptive Merge over byte-level alphabet)
- [x] Module E (`src/nextoken/training/`): `TrainingConfig`, `build_tokenizer`, `TokenizerTrainer`, `TrainingLogger` (JSONL + RSS memory), `save_checkpoint` / `load_checkpoint`
- [x] Module F (`src/nextoken/encoding/`): `Encoder`, `EncodedSequence`, `compute_offsets` (including byte-to-char offsets for `byte_bpe`/`nam`), `pad_sequence`, `truncate_sequence`, `BatchEncoding`, `encode_batch`
- [x] Module G (`src/nextoken/decoding/`): `Decoder`, `RoundTripReport`, `verify_round_trip`
- [x] Module H (`src/nextoken/serialization/`): algorithm-aware save/load for all 7 algorithms (`character`, `word`, `bpe`, `byte_bpe`, `wordpiece`, `unigram`, `nam`; `merges.txt` for BPE/Byte-BPE/NAM, `unigram_scores.json` for Unigram)
- [x] Module I (`src/nextoken/evaluation/`): 6 built-in domain probes + unseen validation suite, compression/speed/memory/UNK/round-trip metrics, JSON/CSV/Markdown report writer (`benchmarks/run_benchmark.py`, `benchmarks/run_nam_ablation.py`)
- [x] CLI (`src/nextoken/cli/`): `python -m nextoken` (`inspect`, `preprocess`, `train`, `encode`, `benchmark`, `visualize`, `serve`)
- [x] Visualization (`src/nextoken/visualization/`): `inspect_segmentation`, ANSI/HTML token renderers, `matplotlib` charts (`compression.png`, `domain_heatmap.png`, `speed_vs_compression.png` under `experiments/charts/`)
- [x] Playground & Vocabulary Explorer (`src/nextoken/playground/`): stdlib `ThreadingHTTPServer` REST API (`/api/health`, `/api/models`, `/api/encode`, `/api/vocab`) + accessible web UI (`ui.html`) launched via `python -m nextoken serve`
- [x] Documentation (`docs/`): `blueprint.md`, `architecture.md`, `algorithms.md`, `experiments.md`
- [x] Tests passing: `57 passed` (`test_datasets`, `test_preprocessing`, `test_vocabulary`, `test_algorithms`, `test_wordpiece_unigram`, `test_nam`, `test_training`, `test_encoding_decoding`, `test_serialization`, `test_evaluation`, `test_visualization`, `test_playground`, `test_cli`)
- [x] Benchmark `baselines_v2` (2,000 train / 200 unseen val docs + 6 domains, saved to `experiments/benchmarks/baselines_v2.{json,csv,md}`): `byte_bpe(8k)` = **3.70 B/tok**, **1.63 toks/w**, **0.00% UNK**, **200/200 rt** (18.62s); `bpe(8k)` = 3.69 B/tok, 1.63 toks/w, 0.17% UNK, 193/200 rt (16.63s); `unigram(8k)` = 3.57 B/tok, 1.69 toks/w, 0.17% UNK, 193/200 rt (18.38s); `word(8k)` = 2.71 B/tok, 2.22 toks/w, 7.32% UNK, 0/200 rt (1.63s); `wordpiece(8k, min_freq=2)` = 1.05 B/tok, 5.73 toks/w (classic rare-pair PMI pathology; improves to 1.85 B/tok at `min_freq=50` and 2.07 B/tok at `min_freq=200`/vocab 4,012); `character` = 1.01 B/tok, 5.99 toks/w, 0.05% UNK, 193/200 rt (0.55s)
- [x] NAM ablation `nam_ablation_v1` (2,000 train / 200 unseen val docs + 6 domains, vocab 8,000, saved to `experiments/nextoken/nam_ablation_v1.{json,csv,md}`): `nam_freq_only` matches `byte_bpe(8k)` bit-for-bit (`175,189` unseen tokens, `3.6997` B/tok); `nam_balanced` (`alpha=0.55, beta=0.20, gamma=0.15, delta=0.10`) edges out `byte_bpe(8k)` on unseen text (**175,175** tokens, **3.7000** B/tok, **1.6310** toks/w, **0.00% UNK**, **200/200 rt**) at higher training cost (`31.13s` vs `11.14s`)
- [x] Full-corpus scale benchmark `scale_full_8k` (`30,103` train docs / `1,673` test docs + 6 domains, vocab 8,000, saved to `experiments/benchmarks/scale_full_8k.{json,csv,md}`): `nam_balanced(8k)` = **3.73 B/tok**, **1.61 toks/w**, **0.00% UNK**, **1,673/1,673 rt** (`136.86s`, `724.6 MB`); `byte_bpe(8k)` = `3.72 B/tok`, `1.61 toks/w`, `0.00% UNK`, `1,673/1,673 rt` (`132.73s`, `692.8 MB`); `bpe(8k)` = `3.53 B/tok`, `1.69 toks/w`, `0.01% UNK`, `1,655/1,673 rt` (`83.05s`); `unigram(8k)` = `3.49 B/tok`, `1.72 toks/w`, `0.01% UNK`, `1,655/1,673 rt` (`123.06s`)
- [x] Encoding optimization (`bpe.py`, `byte_bpe.py`): ASCII `str.translate` fast path + raw-chunk & ID-level caching (`793K` ch/s cold, `3.83M` ch/s warm — 2.51× warm speedup, exact bit-for-bit IDs)
- [x] Full-corpus 16k scale benchmark `scale_full_16k` & saved reference models (`models/{bpe_16000,byte_bpe_16000,nam_balanced_16000,unigram_16000}`): `nam_balanced(16k)` = **1,240,898** test tokens (**4.0886 B/tok**, **1.4640 toks/w**, **0.00% UNK**, **1,673/1,673 rt**, `73.65s` train); `byte_bpe(16k)` = `1,241,307` tokens (`4.0873 B/tok`, `0.00% UNK`); `bpe(16k)` = `1,263,095` tokens (`4.0167 B/tok`); `unigram(16k)` = `1,301,208` tokens (`3.8991 B/tok`)
- [x] Full-corpus 32k scale benchmark `scale_full_32k` & saved reference models (`models/{bpe_32000,byte_bpe_32000,nam_balanced_32000,unigram_32000}`): `nam_balanced(32k)` = **1,161,739** test tokens (**4.3672 B/tok**, **1.3706 toks/w**, **0.00% UNK**, **1,673/1,673 rt**, `148.79s` train); `byte_bpe(32k)` = `1,162,087` tokens (`4.3659 B/tok`, `0.00% UNK`); `bpe(32k)` = `1,167,206` tokens (`4.3467 B/tok`); `unigram(32k)` = `1,197,124` tokens (`4.2381 B/tok`)
- [ ] **Optional future:** PyTorch/Hugging Face wrapper or `git init`

## Commands

```powershell
# Run tests
.venv\Scripts\python.exe -m pytest

# Inspect raw dataset
.venv\Scripts\python.exe scripts\inspect_dataset.py

# Run preprocessing & splitting pipeline
.venv\Scripts\python.exe scripts\preprocess_corpus.py
```
