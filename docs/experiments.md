# NexToken Experiments Summary

All experiments run on CPU using the preprocessed FineWeb English splits (`data/training/train.txt`, `data/validation/validation.txt`, `data/evaluation/test.txt`).

## 1. Corpus Preprocessing (`scripts/preprocess_corpus.py`)
- **Raw input:** `data/raw/fineweb_english.txt` (`105,491,588` bytes, `33,450` docs, `17,531,076` words, `2,754` unique chars, `2,659` non-ASCII)
- **Cleaned corpus:** `33,448` docs (`2` exact duplicates removed, `0` `\r` remaining, all `2,754` unique chars preserved under `NFC`)
- **Splits:** `train.txt` (`30,103` docs), `validation.txt` (`1,672` docs), `test.txt` (`1,673` docs)

## 2. 6-Algorithm Baseline Benchmark (`experiments/benchmarks/baselines_v2.md`)
- **Setup:** `2,000` train docs, `200` unseen validation docs + 6 domain probes (`vocab_size=8,000`).
- **Unseen validation results:**
  - `byte_bpe(8000)`: **3.70 B/tok**, **1.63 toks/w**, **0.00% UNK**, **200/200 rt** (`18.62s` train)
  - `bpe(8000)`: `3.69 B/tok`, `1.63 toks/w`, `0.17% UNK`, `193/200 rt` (`16.63s` train)
  - `unigram(8000)`: `3.57 B/tok`, `1.69 toks/w`, `0.17% UNK`, `193/200 rt` (`18.38s` train)
  - `word(8000)`: `2.71 B/tok`, `2.22 toks/w`, `7.32% UNK`, `0/200 rt` (`1.63s` train)
  - `wordpiece(8000, min_freq=2)`: `1.05 B/tok`, `5.73 toks/w`, `0.04% UNK` (`30.54s` train; improves to `1.85 B/tok` at `min_freq=50` and `2.07 B/tok` at `min_freq=200`)
  - `character`: `1.01 B/tok`, `5.99 toks/w`, `0.05% UNK`, `193/200 rt` (`0.55s` train)

## 3. NAM Ablation Study (`experiments/nextoken/nam_ablation_v1.md`)
- **Setup:** `2,000` train docs, `200` unseen validation docs + 6 domain probes (`vocab_size=8,000`).
- **Findings:**
  - `nam_freq_only` matches `byte_bpe(8000)` bit-for-bit (`175,189` unseen tokens, `3.6997 B/tok`).
  - `nam_balanced` ($\alpha=0.55, \beta=0.20, \gamma=0.15, \delta=0.10$) achieves the best unseen compression (**175,175** tokens, **3.7000 B/tok**, **1.6310 toks/w**, **0.00% UNK**, **200/200 rt**) at `31.13s` training time vs `11.14s` for `byte_bpe`.

## 4. Full-Corpus Scale Benchmark (`experiments/benchmarks/scale_full_8k.md`)
- **Setup:** Full `train.txt` (`30,103` docs) evaluated on full `test.txt` (`1,673` docs) + 6 domain probes (`vocab_size=8,000`).
- **Results on `test.txt` (`1,673` unseen docs):**
  - `nam_balanced(8000)`: **3.73 B/tok**, **1.61 toks/w**, **0.00% UNK**, **1,673/1,673 rt** (`136.86s` train, `724.6 MB` RSS)
  - `byte_bpe(8000)`: `3.72 B/tok`, `1.61 toks/w`, `0.00% UNK`, `1,673/1,673 rt` (`132.73s` train, `692.8 MB` RSS)
  - `bpe(8000)`: `3.53 B/tok`, `1.69 toks/w`, `0.01% UNK`, `1,655/1,673 rt` (`83.05s` train, `649.9 MB` RSS)
  - `unigram(8000)`: `3.49 B/tok`, `1.72 toks/w`, `0.01% UNK`, `1,655/1,673 rt` (`123.06s` train, `693.2 MB` RSS)
- **Generated charts:** `experiments/charts/{baselines_v2,nam_ablation_v1,scale_full_8k}/{compression,domain_heatmap,speed_vs_compression}.png`

## 5. Full-Corpus 16k Scale Benchmark & Saved Reference Models (`experiments/benchmarks/scale_full_16k.md`)
- **Setup:** Full `train.txt` (`30,103` docs) evaluated on full `test.txt` (`1,673` docs) + 6 domain probes (`vocab_size=16,000`), with all 4 models saved under `models/`.
- **Results on `test.txt` (`1,673` unseen docs):**
  - `nam_balanced(16000)`: **1,240,898** tokens (**4.0886 B/tok**, **1.4640 toks/w**, **0.00% UNK**, **1,673/1,673 rt**, `73.65s` train, `3.43M` ch/s enc)
  - `byte_bpe(16000)`: `1,241,307` tokens (`4.0873 B/tok`, `1.4645 toks/w`, `0.00% UNK`, `1,673/1,673 rt`, `133.44s` train)
  - `bpe(16000)`: `1,263,095` tokens (`4.0167 B/tok`, `1.4902 toks/w`, `0.01% UNK`, `1,655/1,673 rt`, `110.20s` train)
  - `unigram(16000)`: `1,301,208` tokens (`3.8991 B/tok`, `1.5352 toks/w`, `0.01% UNK`, `1,655/1,673 rt`, `89.71s` train)
- **Generated charts:** `experiments/charts/scale_full_16k/{compression,domain_heatmap,speed_vs_compression}.png`

## 6. Full-Corpus 32k Scale Benchmark & Saved Reference Models (`experiments/benchmarks/scale_full_32k.md`)
- **Setup:** Full `train.txt` (`30,103` docs) evaluated on full `test.txt` (`1,673` docs) + 6 domain probes (`vocab_size=32,000`), with all 4 models saved under `models/`.
- **Results on `test.txt` (`1,673` unseen docs):**
  - `nam_balanced(32000)`: **1,161,739** tokens (**4.3672 B/tok**, **1.3706 toks/w**, **0.00% UNK**, **1,673/1,673 rt**, `148.79s` train, `2.25M` ch/s enc)
  - `byte_bpe(32000)`: `1,162,087` tokens (`4.3659 B/tok`, `1.3710 toks/w`, `0.00% UNK`, `1,673/1,673 rt`, `53.67s` train)
  - `bpe(32000)`: `1,167,206` tokens (`4.3467 B/tok`, `1.3771 toks/w`, `0.01% UNK`, `1,655/1,673 rt`, `42.34s` train)
  - `unigram(32000)`: `1,197,124` tokens (`4.2381 B/tok`, `1.4124 toks/w`, `0.01% UNK`, `1,655/1,673 rt`, `60.79s` train)
- **Generated charts:** `experiments/charts/scale_full_32k/{compression,domain_heatmap,speed_vs_compression}.png`
