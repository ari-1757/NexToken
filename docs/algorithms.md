# Tokenization Algorithms in NexToken

NexToken implements 7 tokenization algorithms under a shared `BaseTokenizer` interface:

## 1. Character (`character`)
- **File:** `src/nextoken/algorithms/character.py`
- Splits text into individual Unicode code points. Universal on seen characters, long sequences (`~5.99` tokens/word on FineWeb), `0.05%` UNK on unseen validation text due to rare Unicode code points.

## 2. Word (`word`)
- **File:** `src/nextoken/algorithms/word.py`
- Regex pre-tokenization (`r"\s+|[^\s\w]|[\w]+"`) preserving whitespace and punctuation tokens. Fast encoding (`4.23M` ch/s), but suffers from out-of-vocabulary `[UNK]` tokens (`7.32%` on FineWeb at `vocab_size=8000`) and `0%` exact document round-trip.

## 3. Subword BPE (`bpe`)
- **File:** `src/nextoken/algorithms/bpe.py`
- Uses a provably total Unicode pre-tokenizer (`r" ?[^\W\d_]+| ?\d+| ?[^\s\w_]+| ?_+|\s+"`) and an inverted-index + max-heap incremental trainer (verified exact against a naive reference BPE implementation).
- Compresses unseen FineWeb text to `3.69` bytes/token (`1.63` tokens/word), with `0.17%` UNK on unseen rare characters.

## 4. Byte-Level BPE (`byte_bpe`)
- **File:** `src/nextoken/algorithms/byte_bpe.py`
- Maps UTF-8 bytes `0..255` bijectively to 256 printable Unicode characters before BPE merging.
- Guarantees **0.00% UNK** and **100% exact round-trip** across arbitrary Unicode, emoji, code, and multilingual text (`3.70` bytes/token on FineWeb at `vocab_size=8000`).

## 5. WordPiece (`wordpiece`)
- **File:** `src/nextoken/algorithms/wordpiece.py`
- Scores adjacent subword pairs by likelihood ratio $\text{freq}(a, b) / (\text{freq}(a) \cdot \text{freq}(b))$, uses `##` continuation prefixes, and encodes via greedy longest-match.
- Sensitive to `min_pair_frequency` on noisy web corpora: low thresholds (`min_pair_frequency=2`) allow rare bigrams to dominate PMI (`1.05` B/tok), whereas `min_pair_frequency=50`–`200` recovers coherent subwords (`1.85`–`2.07` B/tok).

## 6. Unigram (`unigram`)
- **File:** `src/nextoken/algorithms/unigram.py`
- Mines a seed substring vocabulary, runs Viterbi segmentation + Expectation-Maximization (EM), and iteratively prunes pieces with the lowest approximate negative log-likelihood loss.
- Achieves `3.57` bytes/token (`1.69` tokens/word) on unseen FineWeb text at `vocab_size=8000`.

## 7. NexToken Adaptive Merge (`nam`)
- **File:** `src/nextoken/algorithms/nextoken_algorithm.py`
- Experimental byte-level tokenizer (`0.00%` UNK, `100%` round-trip) that re-ranks the top-`candidate_pool_size` pairs from the frequency heap using:
  $$\text{Score}(a, b) = \alpha F(a, b) + \beta C(a, b) + \gamma U(a, b) - \delta P(a, b)$$
  - $F(a, b)$: normalized pair frequency (`log` or `linear`)
  - $C(a, b)$: chunk-type dispersion (distinct chunks containing the pair)
  - $U(a, b)$: bounded positive PMI cohesion
  - $P(a, b)$: penalties for overlong byte tokens, singleton dispersion, and alpha/digit-or-punct mixing
- Setting $\alpha=1, \beta=\gamma=\delta=0$ (`freq_scale="linear"`) reproduces `byte_bpe` bit-for-bit.
