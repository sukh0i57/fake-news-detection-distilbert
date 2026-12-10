# NewsLens v1.0.0 — Private Local Release Notes

**Status:** Private Local Release
**Development:** Complete
**Local verification:** Passed (55/55 automated tests)
**Public deployment:** Deferred
**Released:** 2026-12-10

## Highlights

- Adds a hardened local Gradio application for the pinned `sukh0i57/fake-news-distilbert-robust` checkpoint at revision `6626e323e169a390330e29e9033fc97a0f5bf7c8`.
- Preserves CPU inference, `REAL`/`FAKE` labels, prediction thresholds, and the 256-token model input.
- Uses root `app.py` as the supported entry point, with `src/app.py` retained as a compatibility launcher.
- Upgrades the CPU runtime to `torch==2.15.0+cpu`, the patched version identified for PyTorch advisory `GHSA-v32g-mr63-3j83`.
- Pins production dependencies and separates production, research, and historical training manifests.

## Reliability and input handling

- Excludes text inside `script`, `style`, `template`, and `noscript` elements during HTML preprocessing.
- Enforces article, headline, and combined-payload size boundaries.
- Reports exact original/processed token counts and explicit truncation status.
- Converts model-loading and inference failures into controlled UI errors while keeping technical details in operator logs.
- Validates pinned model architecture, labels, vocabulary, parameter count, token capacity, CPU placement, and evaluation mode.

## Evaluation presentation

- Presents the similarity-aware internal results with their split limitations.
- Gives external WELFake results equal prominence: 65.35% accuracy, 61.53% weighted F1, 33.84% REAL recall, and 96.92% FAKE recall on 27,196 exact-non-overlap articles.
- States that outputs are learned dataset labels rather than factual determinations.

## Verification

- 55 regression tests passed in the final private-release verification.
- Working and clean production environments passed `pip check`.
- `pip-audit` reported zero known vulnerabilities across 85 working-environment and 79 clean-environment dependency records.
- A separate clean Windows/Python 3.12 environment successfully installed production requirements, built the UI, loaded the pinned model, and passed live Gradio API prediction/rejection/truncation checks.

## Known limits

- Dataset usage and redistribution rights remain unresolved.
- Fine-tuned checkpoint publication rights and exact checkpoint-training provenance remain unresolved.
- Repository licensing remains unassigned.
- Automated PyTorch CPU-wheel audit coverage remains incomplete; separate advisory review is recorded.
- Hosted Linux and Hugging Face Spaces behavior is not release-tested.
- Public deployment and hosted verification were not performed; existing remote repositories remain unchanged.
- The application has no authentication, authorization, tenant isolation, or application-level rate limiting.
- Text after the first 256 tokens is excluded from model inference.
- Choosing a private local release does not resolve the underlying dataset or checkpoint rights.

See `reports/FINAL_RELEASE_PROGRESS.md`, `MODEL_CARD.md`, `SECURITY.md`, and `DEPLOYMENT.md` for the complete evidence and blockers.
