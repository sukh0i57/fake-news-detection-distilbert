# NewsLens v1.0.0 — Final Project Completion Report

**Release type:** Private Local Release
**Development status:** Complete
**Local verification:** Passed on Windows/Python 3.12
**Public deployment:** Deferred

## Executive Summary

NewsLens is an academic and portfolio project that studies binary news-text classification and packages the selected model in a modular local Gradio application. The work compares a TF-IDF/Logistic Regression baseline with DistilBERT, investigates duplicate-sensitive internal evaluation, measures transfer to an exact-non-overlap WELFake set, analyzes errors and truncation, and delivers CPU-only inference from an immutable Hugging Face checkpoint revision.

The final application uses the labels `0 = REAL` and `1 = FAKE`. These are dataset labels, not factual determinations. Local development is complete. The release preserves the documented research limitations and does not claim public deployment, production readiness, or resolved reuse rights.

## Phase 1 — Model Development

### Dataset preprocessing

The research pipeline combined labeled news records, normalized input text, handled missing values, joined title and article content for model input, and removed exact duplicate text for the robustness experiment. The resulting similarity-aware experiment recorded 38,646 exact-text-deduplicated articles: 30,919 training and 7,727 validation examples.

### TF-IDF baseline

A TF-IDF representation with Logistic Regression established a fast, interpretable classical baseline. The original recorded baseline accuracy was 98.51%. Under the later similarity-aware split, the recorded baseline accuracy and weighted F1 were both 98.32%.

### DistilBERT architecture and training

The selected architecture is DistilBERT sequence classification with 66,955,010 parameters, a 30,522-token vocabulary, two output labels, and a maximum sequence length of 256 tokens. Training used title-plus-article text and the standard classification objective. The current application retrieves the fine-tuned checkpoint `sukh0i57/fake-news-distilbert-robust` at immutable revision `6626e323e169a390330e29e9033fc97a0f5bf7c8`.

### Internal evaluation

The original internal DistilBERT result recorded 99.9353% accuracy. The later robust validation recorded 99.9224% accuracy (reported as 99.92% in rounded tables) and approximately 99.92% weighted F1. These are historical research measurements, not current real-world performance claims.

### Near-duplicate and robustness investigation

The robustness experiment grouped approximate similarities after exact-text deduplication using normalized text, TF-IDF nearest-neighbor comparisons, connected components, a 0.95 threshold, and at most ten examined neighbors per article. This reduced observed near-duplicate leakage risk but did not establish independence by event, publisher, topic, source, or writing style.

### Provenance limitations

Exact checkpoint-training provenance remains unverified. ISOT dataset usage and redistribution rights remain unresolved. Repository licensing is unassigned. A private release does not resolve those underlying rights questions.

## Phase 2 — External Evaluation

The external study used WELFake. Exact overlaps were removed before evaluation, leaving 27,196 examples: 13,611 REAL and 13,585 FAKE. The recorded default-threshold results were:

- Accuracy: 65.35%
- Weighted F1: 61.53%
- REAL recall: 33.84%
- FAKE recall: 96.92%
- Confusion counts: 4,606 REAL correctly classified, 9,005 REAL classified as FAKE, 13,167 FAKE correctly classified, and 418 FAKE classified as REAL

The 44,899 removed exact overlaps and the large gap between internal and external results show that internal validation did not measure broad real-world generalization. WELFake labels were not independently fact-checked. WELFake metadata identifies CC BY 4.0, while rights in incorporated Reuters, Kaggle, McIntire, BuzzFeed, and other source articles remain uncertain.

## Phase 3 — Error Analysis

### Input length and token truncation

The production pipeline computes exact token statistics and feeds at most 256 tokens, including special tokens, to the model. Text beyond that limit is not evaluated. Long articles can therefore lose decisive context.

### Classification errors and confidence

External errors were strongly asymmetric: many REAL examples were assigned the FAKE label, while FAKE recall remained high. Softmax confidence describes model preference among its labels; it is not calibrated factual certainty. The application marks confidence below 0.70 as low confidence without changing the classification decision.

### Input-format experiments

The research compared article-only and title-plus-article formats and examined how formatting and available context affected predictions. The final pipeline preserves the trained title-plus-article convention when a headline is supplied.

### Threshold sensitivity

At FAKE thresholds from 0.50 through 0.99, recorded external accuracy rose from 65.35% to 72.75%, while class recalls traded off materially. The application preserves the original classification decision rule rather than selecting a threshold on the external set.

### Model limitations

The model does not retrieve evidence, check sources, reason over current events, or determine objective truth. Generalization is not established for non-English, adversarial, source-diverse, rapidly changing, or high-stakes inputs.

## Phase 4 — Application Development and Release

### Model publication history

The application references an existing public Hugging Face checkpoint but does not modify or republish it. Publication rights for the fine-tuned checkpoint remain unresolved, and the exact training provenance has not been independently verified.

### Architecture and interface

The supported launcher is root `app.py`; `src/app.py` is retained as a compatibility wrapper. Configuration, preprocessing, model loading, prediction, controller logic, and Gradio UI are separated into modules. Inference is CPU-only and loads safetensors with `trust_remote_code=False` from the pinned revision.

### Validation, tests, and performance evidence

Input validation enforces type, minimum-word, article-size, headline-size, and combined-payload limits. HTML is removed, including content in `script`, `style`, `template`, and `noscript` elements. The final regression run passed 55 of 55 tests. Historical benchmark scripts and selected results document startup, loading, latency, stability, input length, and token-count overhead; expensive benchmarks were not repeated for closure.

### Dependencies and security

Production dependencies are exactly pinned. The final environment passed `pip check`. Gradio analytics and monitoring are disabled; inference concurrency is one; queue capacity is 16; file allowlisting is empty; the working directory is blocked; sharing is disabled; errors are generic; and strict CORS is enabled.

Automated audit coverage for the `torch==2.15.0+cpu` wheel remains incomplete because the CPU-specific distribution was skipped by the automated audit tool. Separate advisory review found the pinned Torch version outside the published affected ranges reviewed for this release. This qualification is not equivalent to complete vulnerability coverage.

### Private local release

The final release is a local Git commit and annotated tag plus a clean allowlisted source archive and private Git history bundle. Existing remotes remain unchanged. No branch, tag, dataset, model weight, Space, or release artifact was uploaded.

## Final Results

| Measurement | Recorded result |
|---|---:|
| TF-IDF + Logistic Regression accuracy (original) | 98.51% |
| TF-IDF + Logistic Regression accuracy (similarity-aware split) | 98.32% |
| Original DistilBERT internal accuracy | 99.9353% |
| Robust validation accuracy | 99.9224% |
| External evaluation samples | 27,196 |
| External accuracy | 65.35% |
| External weighted F1 | 61.53% |
| External REAL recall | 33.84% |
| External FAKE recall | 96.92% |
| Final automated tests | 55/55 passed |

Research metrics are historical execution results. The final test count is a current release verification result.

## Known Limitations

- Dataset usage and redistribution rights remain unresolved, including ISOT and rights in source material incorporated into WELFake.
- Fine-tuned checkpoint publication and redistribution rights remain unresolved.
- No repository license has been assigned.
- Exact checkpoint-training provenance remains unverified.
- Automated vulnerability coverage for the PyTorch CPU wheel is incomplete.
- Linux and Hugging Face Spaces operation remain unverified.
- Public deployment and hosted verification were not performed.
- Existing remote repositories are unchanged.
- The first 256 tokens only are evaluated.
- Internal accuracy must not be presented as real-world fact-checking performance.

## Reproduction Instructions

From the project root on Windows with Python 3.12:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python app.py
```

Open `http://127.0.0.1:7860` unless the application reports another configured local port. The first launch may download the pinned checkpoint unless it is already present in the Hugging Face cache.

Run compatibility and regression checks with:

```powershell
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
git diff --check
```

## Project Closure

NewsLens v1.0.0 local development is complete as a private academic and portfolio release. Public deployment is deferred. No public deployment, hosted verification, license assignment, dataset publication, or remote repository change is represented as complete.
