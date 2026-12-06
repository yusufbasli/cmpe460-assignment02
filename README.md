# Multilingual Linguistic Acceptability Classification (mDeBERTa-v3)

![Python](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-Transformers-EE4C2C?logo=pytorch&logoColor=white)
![Macro F1](https://img.shields.io/badge/Val%20Macro%20F1-0.8166-brightgreen)
![MCC](https://img.shields.io/badge/Val%20MCC-0.6362-blue)

**Author:** Yusuf Baslı  
**Weights & Biases Report:** [Interactive Experiment & Ablation Report (W&B)](https://forge.coreweave.com/wandb/yusuf-basli-istanbul-bilgi-university/cmpe460_assignment02/reports/CMPE-460-%E2%80%94-Assignment-02:-Multilingual-Linguistic-Acceptability-%28122200109---Yusuf-Basl%C4%B1%29--VmlldzoxODQxMDkyOQ==?accessToken=k51jxaadd55oycja31k3jk7l0tsvtyhcj21fbza2p3lph0eeah08236qaeyblni6)

---

## Task Overview

Multilingual **Linguistic Acceptability** binary classification — predicting whether a given sentence in **English**, **French**, or **German** is grammatically and linguistically acceptable (`1`) or unacceptable (`0`).

- **Dataset:** 9,232 training examples (`english`: 7,261 · `french`: 1,144 · `german`: 827) and 1,154 validation examples (`english`: 909 · `french`: 149 · `german`: 96)
- **Class Imbalance:** 72.3% acceptable (`1`) vs. 27.7% unacceptable (`0`)
- **Evaluation Metric:** Batch-averaged **Macro F1** via `run_test.py` (Baseline F1: `0.551754`)
- **Final Validation Result (`python run_test.py --valid`):** **`0.816638`** (+0.2649 over baseline · **0.6362 MCC** · **86.1% Accuracy**)

---

## Architecture & Methodology

### 1. Data Preprocessing & Tokenization (`data_utils.py`)
- **Unicode & Whitespace Normalization:** Canonical NFC Unicode normalization (preserving French accents and German umlauts/ß) and whitespace trimming (`strip` + collapsing consecutive spaces). Casing and punctuation are strictly preserved because both carry critical grammatical cues (e.g., German noun capitalization, clause punctuation).
- **Tokenizer (`Tokenizer`):** Fast Rust-backed `PreTrainedTokenizerFast` based on `microsoft/mdeberta-v3-base`'s SentencePiece Unigram vocabulary (`vocab_size = 250,101`, `max_length = 96`, `pad_token_id = 0`), saved cleanly as `tokenizer.json` and `tokenizer_config.json` with zero external runtime dependencies (no `sentencepiece` or internet access required during evaluation).
- **Labels:** 2-class one-hot encoding (`[1, 0]` for unacceptable, `[0, 1]` for acceptable) compatible with `run_test.py`'s `np.argmax(..., axis=1)` evaluation.
- **Input Dimensionality:** Compatible directly with `Model(input_dim=tokenizer.vocab_size, output_dim=2, ...)` in `run_test.py` without modification.

### 2. Proposed Neural Network (`model.py`)
We use a multilingual **`mDeBERTa-v3-base`** encoder (12 Transformer layers, disentangled relative positional attention, pretrained with Replaced Token Detection — ideally suited for detecting subtle syntactic and word-order violations) paired with a custom linguistic acceptability classification head:

1. **Dynamic Padding Trimming:** Strips trailing all-padding columns per batch inside `forward()` for ~3–4× faster inference and training with mathematically identical outputs.
2. **Learnable Weighted Layer Pooling:** Combines the last 4 Transformer hidden layers via learned softmax weights $\alpha = \text{softmax}(w)$ to leverage both syntactic (mid-upper) and semantic (top) representations.
3. **Dual Representation (`[CLS]` + Token-Level Attention Pooling):** Concatenates the global `[CLS]` vector with a masked token-level attention-pooled vector so the classifier can pinpoint localized ungrammatical tokens.
4. **Multi-Sample Dropout (MSD):** Projection (`LayerNorm → Dropout → Linear → GELU → LayerNorm`) followed by 5 parallel dropout masks feeding a shared linear classifier for lower variance and better generalization.
5. **Fully Offline Evaluation:** When `pretrained_path` is provided (as in `run_test.py`), the backbone is constructed directly from offline `DebertaV2Config`, weights are loaded via `torch.load(..., weights_only=True)`, and `self.eval()` is enabled automatically.

### 3. Training & Regularization (`trainer_utils.py`, `main.py`)
- **Optimizer & LLRD:** `AdamW` with **Layer-wise Learning Rate Decay** ($\gamma = 0.92$, head LR $5\times$ base LR, weight decay `0.05`, no decay on biases/LayerNorm) + Cosine LR schedule with 10% linear warmup.
- **Imbalance Handling:** Class-weighted Cross-Entropy (`weight=[1.60, 1.00]`) with label smoothing (`0.05`) to directly improve Macro F1 on the minority unacceptable class.
- **Regularization:** **R-Drop** ($\alpha = 0.5$, symmetric KL divergence between two stochastic forward passes), **Exponential Moving Average (EMA)** of weights (`decay = 0.96`), gradient clipping (`max_norm = 1.0`), and frozen pretrained word embedding matrix to prevent overfitting rare subwords on 9.2k sentences.
- **Mixed Precision:** FP32 master weights with BF16 autocast during training; final checkpoint persisted in compact FP16 `state_dict` (`saved_objects/model.pt`, ~534 MB) and reloaded into FP32 cleanly.

---

## Experiment Results (Logged to W&B)

All 6 experiments were tracked with Weights & Biases (`project="cmpe460_assignment02"`):

| # | Run Name | Backbone | Pooling | Input | LR / LLRD | Reg. (R-Drop / EMA / CW₀) | Val Macro F1 | **Batch F1 (`run_test.py`)** | MCC | EN / FR / DE F1 |
|---|---|---|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| — | Course Baseline | — | — | — | — | — | — | `0.5518` | — | — |
| 1 | `exp01_mminilm_l12_cls_baseline` | `mMiniLMv2-L12-H384` | CLS | Pair | `4e-5` / `0.95` | `0.0` / `0.0` / `1.00` | `0.6472` | `0.6477` | `0.3192` | `0.655 / 0.599 / 0.466` |
| 2 | `exp02_xlmr_base_weighted_attn` | `XLM-RoBERTa-base` | Weighted+Attn | Pair | `2.5e-5` / `0.95` | `0.0` / `0.0` / `1.35` | `0.7787` | `0.7774` | `0.5702` | `0.792 / 0.637 / 0.678` |
| 3 | `exp03_mdeberta_v3_cls_nolang` | `mDeBERTa-v3-base` | CLS | Sent | `2.5e-5` / `1.00` | `0.0` / `0.0` / `1.00` | `0.8044` | `0.8037` | `0.6092` | `0.822 / 0.627 / 0.782` |
| 4 | `exp04_mdeberta_v3_weighted_attn_langpair` | `mDeBERTa-v3-base` | Weighted+Attn | Pair | `2.5e-5` / `0.95` | `0.0` / `0.0` / `1.35` | `0.8097` | `0.8096` | `0.6224` | `0.828 / 0.608 / 0.770` |
| 5 | `exp05_mdeberta_v3_rdrop_cw16_wd005` | `mDeBERTa-v3-base` | Weighted+Attn | Pair | `2.0e-5` / `0.92` | `0.5` / `0.96` / `1.60` | `0.8149` | `0.8117` | `0.6310` | `0.826 / 0.692 / 0.764` |
| **6** | **`exp06_mdeberta_v3_rdrop_nolang_cw16`** *(Final)* | **`mDeBERTa-v3-base`** | **Weighted+Attn** | **Sent** | **`2.0e-5` / `0.92`** | **`0.5` / `0.96` / `1.60`** | **`0.8166`** | **`0.8166`** | **`0.6362`** | **`0.828 / 0.668 / 0.779`** |

**Key Takeaways:**
- Switching from MLM-pretrained `XLM-RoBERTa-base` to RTD-pretrained `mDeBERTa-v3-base` yielded a **+3.2% Macro F1** jump, confirming that Replaced Token Detection and disentangled relative attention excel at grammaticality judgment.
- Adding **Weighted Layer + Token Attention Pooling + Multi-Sample Dropout**, **R-Drop (`0.5`)**, **EMA**, **LLRD (`0.92`)**, and **class weighting (`1.60`)** improved `mDeBERTa-v3-base` from `0.8037` to **`0.8166`** (`+0.027` MCC, `+4.1%` French F1).

---

## Project Structure

```text
.
├── data
│   ├── train.csv
│   └── validation.csv
├── saved_objects
│   ├── tokenizer
│   │   ├── tokenizer.json
│   │   └── tokenizer_config.json
│   └── model.pt                  # Included in submission zip; gitignored on GitHub (>100MB)
├── data_utils.py                 # Dataset (unmodified), Preprocessor, Tokenizer
├── model.py                      # mDeBERTa-v3 + Weighted Layer & Attention Pooling + MSD
├── trainer_utils.py              # Trainer with R-Drop, EMA, AMP, early stopping & W&B logging
├── main.py                       # Reproducible training script for the best configuration
├── run_test.py                   # Official evaluation script (unmodified)
└── README.md
```

---

## Quickstart

### Evaluate the Saved Model
```bash
python run_test.py --valid
# Output: Evaluation result:  0.8166379502616746
```

### Reproduce Training
```bash
pip install torch transformers tokenizers scikit-learn pandas numpy wandb sentencepiece
python main.py
```

### Weights & Biases Tracking & Report
All 6 experiments are logged and publicly viewable in the W&B Report:
- **Public Report:** https://forge.coreweave.com/wandb/yusuf-basli-istanbul-bilgi-university/cmpe460_assignment02/reports/CMPE-460-%E2%80%94-Assignment-02:-Multilingual-Linguistic-Acceptability-%28122200109---Yusuf-Basl%C4%B1%29--VmlldzoxODQxMDkyOQ==?accessToken=k51jxaadd55oycja31k3jk7l0tsvtyhcj21fbza2p3lph0eeah08236qaeyblni6
- **Project:** https://forge.coreweave.com/wandb/yusuf-basli-istanbul-bilgi-university/cmpe460_assignment02
