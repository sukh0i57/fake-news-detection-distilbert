---
title: NewsLens
sdk: gradio
app_file: app.py
python_version: "3.12"
sdk_version: "6.33.0"
suggested_hardware: cpu-basic
models:
  - sukh0i57/fake-news-distilbert-robust
---

# NewsLens v1.0.0 — Private Local Release

**Development status:** Complete
**Local verification:** Passed
**Public deployment:** Deferred

NewsLens is a local Gradio application that classifies English-language news text into the model labels **REAL** and **FAKE** using a pinned DistilBERT checkpoint.

> **Not fact-checking:** this system classifies patterns learned from labeled text. It does not retrieve evidence, verify sources, or establish whether a claim is true or false. Do not use it as the sole basis for editorial, legal, medical, safety, financial, or other high-impact decisions.

## Model

| Field | Value |
|---|---|
| Model repository | [`sukh0i57/fake-news-distilbert-robust`](https://huggingface.co/sukh0i57/fake-news-distilbert-robust) |
| Pinned revision | `6626e323e169a390330e29e9033fc97a0f5bf7c8` |
| Architecture | DistilBERT sequence classification |
| Parameters | 66,955,010 |
| Labels | `0 = REAL`, `1 = FAKE` |
| Model input | First 256 tokens, including special tokens |
| Runtime | CPU |

The loader uses the pinned revision, `use_safetensors=True`, and `trust_remote_code=False`, then validates the model architecture, labels, tokenizer vocabulary, parameter count, token capacity, CPU placement, and evaluation mode.

## Run locally

Requires Python 3.12. The first run needs network access to fetch the pinned model revision unless it is already cached.

```powershell
git clone https://github.com/sukh0i57/fake-news-detection-distilbert.git
cd fake-news-detection-distilbert
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python app.py
```

Open the local URL printed by Gradio. The app binds to `127.0.0.1:7860` by default. Set `GRADIO_SERVER_PORT` to use another valid port. The supported entry point is **`app.py`**; `src/app.py` is a compatibility launcher only.

## Input behavior

- An article requires at least 10 English-screened words; headline is optional.
- Article, headline, and their combined model payload are size-limited.
- HTML markup is removed. Content inside `script`, `style`, `template`, and `noscript` elements is excluded.
- Long text is tokenized exactly for statistics, then truncated to 256 tokens for inference.
- The UI returns a label, softmax scores, exact token counts, truncation status, and applicable warnings.

## Evaluation evidence

### Similarity-aware internal validation

The reported robust experiment used 38,646 exact-text-deduplicated articles and an approximate similarity-aware grouped split (normalized text, TF-IDF, nearest neighbors, connected components; threshold 0.95; at most 10 neighbors examined per article).

| Split | Articles |
|---|---:|
| Training | 30,919 |
| Validation | 7,727 |

| Model | Accuracy | Weighted F1 |
|---|---:|---:|
| TF-IDF + Logistic Regression | 98.32% | 98.32% |
| Robust DistilBERT | 99.92% | 99.92% |

This procedure reduces some observed near-duplicate risk; it does not prove independence by publisher, event, topic, or writing style.

### External evaluation

The reported exact-non-overlap WELFake evaluation contains 27,196 articles. At the default 0.50 FAKE threshold: **65.35% accuracy**, **61.53% weighted F1**, **33.84% REAL recall**, and **96.92% FAKE recall**. The material class asymmetry means the internal score must not be presented as real-world factual-verification accuracy. External labels were not independently fact-checked.

## Limitations

- Exact checkpoint-training provenance is incomplete.
- Input after 256 tokens is not evaluated.
- Dataset labels and model confidence are not factual certainty.
- Performance is not established for non-English, adversarial, current-event, source-diverse, or high-stakes use.
- The app serializes inference, but this is not authentication or rate limiting.
- Dataset usage and redistribution rights remain unresolved.
- Fine-tuned checkpoint publication rights and exact training provenance remain unresolved.
- No license is asserted in this repository; do not assume reuse or redistribution rights.
- Automated PyTorch CPU-wheel audit coverage remains incomplete.
- Linux and Hugging Face Spaces operation remain unverified; public deployment and hosted verification were not performed.
- Existing remote repositories remain unchanged. A private local release does not resolve underlying dataset or checkpoint rights.

## Repository map

```text
app.py                 supported launcher
src/                   model loader, validation, prediction, UI
tests/                 automated regression suite
benchmarks/            local performance measurements
reports/               evaluation, security, and release evidence
results/               machine-readable evidence
MODEL_CARD.md          model scope, evidence, limitations
models/README.md       model retrieval and verification
SECURITY.md            security reporting and deployment cautions
DEPLOYMENT.md          local Hugging Face Spaces preparation
```

See `MODEL_CARD.md`, `models/README.md`, `SECURITY.md`, and `reports/FINAL_RELEASE_PROGRESS.md` before publishing.
