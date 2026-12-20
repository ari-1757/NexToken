<div align="center">

# NexToken BUILD IT FOR LEARNING PURPOSE

**A modular, CPU-first tokenizer research framework in Python.**
Train, benchmark and compare 7 tokenization algorithms with reproducible experiments and lossless round-trip checks.

!\[Python](https://img.shields.io/badge/python-3.12-blue)
!\[Tests](https://img.shields.io/badge/tests-57%20passing-brightgreen)
!\[License](https://img.shields.io/badge/license-MIT-lightgrey)

</div>

\---

## Overview

Language models do not read text directly. They read **tokens**, small pieces of text such as `Token`, `ization`, or `.`. How a tokenizer cuts text affects cost, speed, and how well a model handles different languages.

NexToken is a from-scratch framework for studying that question. It covers the full pipeline: cleaning and splitting data, training seven different tokenizers, and measuring each one on the same unseen text.

It also includes **NAM (NexToken Adaptive Merge)**, an experimental merge-scoring method designed and tested as part of this project (see [NAM](#nam-nextoken-adaptive-merge)).

```text
Tokenization is untangling text.
        ↓  byte-level BPE, 16k vocabulary
T | oken | ization |  is |  unt | ang | ling |  text | .      (9 tokens)
```

## Features

* **7 algorithms** behind one shared interface: Character, Word, BPE, Byte-level BPE, WordPiece, Unigram, NAM
* **Lossless byte-level tokenizers**: 0% unknown tokens and exact UTF-8 round-trip on any text, including emoji and code
* **Fast BPE trainer** using an inverted index and max-heap, verified identical to a naive reference implementation
* **Reproducible evaluation**: compression, speed, memory, UNK rate and round-trip accuracy, saved as JSON, CSV and Markdown
* **Document-level data splits** (90 / 5 / 5) so test text never leaks into training
* **Algorithm-aware save and load** (`tokenizer.json`, `vocabulary.json`, `merges.txt`, `config.json`, `metadata.json`)
* **CLI, token visualizer and a local web playground** for exploring vocabularies
* **57 automated tests**

## Results

Trained on the full FineWeb English training split (30,103 documents) and evaluated on **1,673 unseen test documents** (about 5.07 MB).
*Bytes per token: higher is better.*

|Tokenizer|8k vocab|16k vocab|32k vocab|Exact round-trip|
|-|-:|-:|-:|-:|
|**NAM**|**3.73**|**4.0886**|**4.3672**|100%|
|Byte-level BPE|3.72|4.0873|4.3659|100%|
|BPE|3.53|4.0167|4.3467|98.9%|
|Unigram|3.49|3.8991|4.2381|98.9%|

<p align="center">
  <img src="experiments/charts/scale\_full\_16k/compression.png" width="48%" alt="Compression at 16k vocabulary">
  <img src="experiments/charts/scale\_full\_16k/domain\_heatmap.png" width="48%" alt="Per-domain heatmap at 16k vocabulary">
</p>

### What the results show

1. **Byte-level beats character-level BPE.** At 16k it needs about 1.7% fewer tokens and never produces `\[UNK]`. Plain BPE fails exact round-trip on 18 of 1,673 documents because of rare characters.
2. **NAM is tied with byte-level BPE.** At 16k it saves 409 tokens out of 1.24 million (0.033%). A paired bootstrap over documents gives a 95% interval of roughly −0.004% to +0.070%, which includes zero. At 32k the gain is 0.030% with an interval of +0.002% to +0.057%, which only just excludes zero. The honest conclusion is that NAM works correctly but gives no practical improvement over its baseline.
3. **Unigram is the weakest** in this setup, using about 4.6% more tokens than byte-level BPE at 16k.

Full tables are in [`experiments/benchmarks/`](experiments/benchmarks/).

## Algorithms

|Algorithm|Idea|Strength|Weakness|
|-|-|-|-|
|`character`|One token per Unicode character|Simple, universal|Very long sequences|
|`word`|Regex word and punctuation split|Fast|7.3% `\[UNK]` at 8k, no exact round-trip|
|`bpe`|Repeatedly merge the most frequent pair|Efficient, widely used|`\[UNK]` on rare characters|
|`byte\_bpe`|BPE over the 256 UTF-8 bytes|0% UNK, exact round-trip|Non-English text splits into many tokens|
|`wordpiece`|Likelihood-ratio merges with `##` pieces|Classic subword method|Very sensitive to `min\_pair\_frequency` on noisy web text|
|`unigram`|Viterbi + EM, prune low-value pieces|Probabilistic vocabulary|Training complexity|
|`nam`|BPE with a multi-factor merge score|Configurable, ablatable|No measurable gain so far|

### NAM (NexToken Adaptive Merge)

Standard BPE always merges the most frequent pair. NAM takes the top-256 most frequent candidates and re-ranks them:

$$\\text{Score}(a,b) = \\alpha F(a,b) + \\beta C(a,b) + \\gamma U(a,b) - \\delta P(a,b)$$

|Term|Meaning|
|-|-|
|**F**|Normalized pair frequency|
|**C**|Contextual consistency: how many distinct words contain the pair|
|**U**|Utility: bounded positive PMI (do the two symbols truly belong together?)|
|**P**|Penalty: overlong tokens, single-word pairs, mixing letters with digits or punctuation|

Default weights are `α=0.55, β=0.20, γ=0.15, δ=0.10`. Setting `α=1` and the rest to `0` reproduces byte-level BPE exactly (checked by tests and by the `nam\_freq\_only` ablation).

## Quickstart

```bash
# 1. Install
git clone https://github.com/YOUR-USERNAME/NexToken.git
cd NexToken
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\\Scripts\\Activate.ps1
pip install -e ".\[dev]"

# 2. Run the tests
pytest

# 3. Get and prepare data (not included in the repo because of size)
python datasets/download\_fineweb.py
python scripts/preprocess\_corpus.py

# 4. Train a tokenizer
python -m nextoken train --algorithm byte\_bpe --vocab-size 16000 \\
    --input data/training/train.txt --output models/my\_tokenizer

# 5. Encode text
python -m nextoken encode --model models/my\_tokenizer --text "Tokenization is untangling text."

# 6. Benchmark several algorithms
python -m nextoken benchmark --algorithms bpe,byte\_bpe,unigram --vocab-size 8000

# 7. Explore visually
python -m nextoken visualize --model models/my\_tokenizer --text "Hello 😀"
python -m nextoken serve --models-dir models      # local web playground
```

### Python API

```python
from nextoken.algorithms import ByteLevelBPETokenizer

tok = ByteLevelBPETokenizer(vocab\_size=8000)
tok.train(\["your training documents ...", "..."])

ids = tok.encode("Hello world")
assert tok.decode(ids) == "Hello world"      # lossless round-trip
```

## Project structure

```text
src/nextoken/
├── algorithms/      # character, word, bpe, byte\_bpe, wordpiece, unigram, nam
├── datasets/        # loading, validation, statistics, document-level splitting
├── preprocessing/   # Unicode normalization, cleaning, filtering, deduplication
├── vocabulary/      # vocabulary, special tokens, builder, statistics
├── training/        # trainer, checkpoints, logging
├── encoding/        # encoder, batching, padding, offsets
├── decoding/        # decoder, round-trip verification
├── serialization/   # algorithm-aware save and load
├── evaluation/      # metrics, domain probes, report writers
├── visualization/   # token segmentation view, benchmark charts
├── playground/      # local web UI for exploring tokenizers
└── cli/             # python -m nextoken ...
benchmarks/          # benchmark and ablation scripts
experiments/         # saved results (JSON, CSV, Markdown) and charts
docs/                # architecture, algorithms, experiments, blueprint
tests/               # 57 tests
```

## Limitations

* Trained on about 100 MB of **English** web text only. Non-English text is expensive: the Tamil word `நன்றி` (5 characters) becomes 15 byte-level tokens because no Tamil merges were learned.
* Pure Python, so it is slower than Rust-based libraries such as Hugging Face `tokenizers` or `tiktoken`.
* Domain probes (code, numbers, Unicode, and so on) contain only 3 short texts each, so per-domain differences are indicative, not conclusive.
* Training times in the benchmark files are single runs on a shared machine and are noisy.
* Digits are split by frequency, not by rule (`12345678` becomes `12|3|45|6|78`).
* Tokenizers trained here are not compatible with existing pretrained language models.

## Roadmap

* \[ ] Tune NAM weights on the validation split and report once on the test split
* \[ ] Add multilingual training data, including Indian languages
* \[ ] Add a deliberate digit-splitting rule
* \[ ] Downstream test: train a small language model and compare perplexity per byte
* \[ ] Hugging Face compatible wrapper

## Documentation

* [Architecture](docs/architecture.md)
* [Algorithms](docs/algorithms.md)
* [Experiments](docs/experiments.md)
* [Blueprint](docs/blueprint.md)

## License

MIT. See [LICENSE](LICENSE).

## Author

**Your Arihara SUthan L K**, [GitHub](https://github.com/YOUR-USERNAME)

Data: [FineWeb](https://huggingface.co/datasets/HuggingFaceFW/fineweb) by Hugging Face.

