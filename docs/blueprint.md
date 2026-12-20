# NexToken — Master Project Blueprint

*Untangling Tokenization: How NLP Turns Text Into Insights*

> **Note:** This blueprint preserves the project vision, architecture, and proposed research roadmap. Check [AGENTS.md](../AGENTS.md) for verified current implementation status.

## 1. Project Vision

NexToken is a standalone tokenizer research and engineering framework designed to investigate how raw text is transformed into compact, efficient, meaningful token sequences across:

- Compression efficiency
- Vocabulary quality
- Encoding and decoding speed
- Memory consumption
- Unicode and multilingual handling
- Training time
- Generalization to unseen text
- Practical usability in NLP and language-model pipelines

**Central objective:** Build a modular tokenizer platform that can demonstrate measurable improvements over baseline approaches, supported by reproducible experiments.

## 2. Tokenization Trade-offs & Research Questions

| Approach | Strength | Limitation |
| --- | --- | --- |
| Character-level | Simple, universal | Very long sequences |
| Word-level | Intuitive words | Huge vocabulary, unknown words |
| BPE | Efficient, widely used | Merge decisions can be suboptimal |
| WordPiece | Useful subword representation | More complex training |
| Unigram | Probabilistic vocabulary selection | Training complexity |
| Byte-level BPE | Robust handling of arbitrary text | Can produce inefficient fragments |

Research questions:
1. Can vocabulary construction be improved?
2. Can token sequences become shorter without losing useful linguistic structure?
3. Can training be made more memory-efficient?
4. Can tokenization handle multilingual text reliably?
5. Can a tokenizer learn useful representations from a large general-purpose corpus?
6. Can different algorithms be combined or selected adaptively?
7. Can we provide a transparent benchmark rather than relying on assumptions?

## 3. Dataset

Initial raw corpus: `data/raw/fineweb_english.txt` (collected via `datasets/download_fineweb.py` from `HuggingFaceFW/fineweb`, `sample-10BT` streaming).

- File size: ~100.6 MB (105,491,588 bytes)
- Reported inspection stats: 33,450 documents collected, 17,531,076 words, 104,245,454 characters, 583,074 lines, 2,754 unique chars (2,659 non-ASCII), 0 tabs, 0 carriage returns.

Target data layout:

```text
data/
├── raw/
│   └── fineweb_english.txt
├── processed/
│   ├── cleaned_corpus.txt
│   └── corpus_metadata.json
├── training/
│   └── train.txt
├── validation/
│   └── validation.txt
└── evaluation/
    └── test.txt
```

## 4. Planned Modular Architecture

```text
src/nextoken/
├── algorithms/      # base, character, word, bpe, wordpiece, unigram, nextoken_algorithm
├── datasets/        # loader, fineweb, corpus, statistics, splitting, validation
├── decoding/        # decoder, reconstruction
├── encoding/        # encoder, batch, offsets, padding
├── evaluation/      # compression, speed, memory, unknown rate, round-trip accuracy
├── preprocessing/   # normalizer, unicode, cleaner, filters, deduplication, pipeline
├── serialization/   # algorithm-aware model persistence
├── training/        # trainers, checkpointing, logging
├── vocabulary/      # vocab, builder, special_tokens, mappings, statistics
├── visualization/   # optional token visualizer / explorer
└── cli/             # CLI commands (inspect, preprocess, train, encode, benchmark)
```

### Special Tokens

`[UNK]`, `[PAD]`, `[BOS]`, `[EOS]`, `[MASK]`

### Round-Trip Correctness

For lossless tokenizers under the selected normalization policy:

```python
decoded = tokenizer.decode(tokenizer.encode(text))
assert decoded == text
```

### Saved Model Format (Algorithm-Aware)

```text
model/
├── tokenizer.json
├── vocabulary.json
├── merges.txt       # when applicable
├── config.json
└── metadata.json
```

### Experiment Tracking

Save reproducible JSON/CSV measurements and Markdown summaries under `experiments/{bpe,wordpiece,unigram,nextoken}/`.

## 5. Experimental Research Direction: NexToken Adaptive Merge (NAM)

Proposed merge scoring formula (to be experimentally defined and benchmarked against BPE under identical datasets, vocab sizes, preprocessing, and evaluation samples):

$$Score(a,b) = \alpha F(a,b) + \beta C(a,b) + \gamma U(a,b) - \delta P(a,b)$$

- $F(a,b)$: normalized pair frequency
- $C(a,b)$: contextual consistency
- $U(a,b)$: estimated vocabulary utility
- $P(a,b)$: undesirable merge penalty
- $\alpha, \beta, \gamma, \delta$: tunable weights

## 6. Evaluation Domains

Measure compression ratio, tokens/word, chars/token, encoding/decoding speed, vocab size, memory usage, unknown-token rate, and round-trip accuracy across:

- Normal English
- Unseen text
- Unicode-heavy text
- Code
- Numbers
- Punctuation-heavy text
- Multilingual samples

## 7. Hardware & Engineering Strategy

- Python 3.12, CPU-first implementations (no GPU dependency required for v1)
- Streaming and incremental processing, memory-efficient counters
- Profile before optimizing; checkpoint longer runs
- Build and test modules incrementally (no empty placeholder files)
