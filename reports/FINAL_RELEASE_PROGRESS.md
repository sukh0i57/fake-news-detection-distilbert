# NewsLens Final Release Progress

**Branch:** `phase-4-final-release`
**Workspace HEAD:** `b044a27c3fcb94cf57a9f51ced631ba45f3e0391`
**Assessment date:** 2026-12-10
**Release status:** Local candidate verified; publication and hosted deployment not performed
**Production model:** `sukh0i57/fake-news-distilbert-robust`
**Pinned revision:** `6626e323e169a390330e29e9033fc97a0f5bf7c8`

## Local release verdict

**LOCAL RELEASE STATUS: READY WITH RECORDED EXTERNAL BLOCKERS**

The application candidate passes the defined Windows CPU release checks after the Torch security upgrade. This verdict covers local source, dependency resolution, pinned-model loading, regression behavior, UI construction, and live local API behavior. It does not claim that the current Git commit contains the candidate, that Linux or Hugging Face Spaces has been tested, or that licensing and training provenance have been resolved.

Publication remains blocked until the intended files are reviewed and placed in a release commit, and until the repository/checkpoint/dataset rights are resolved. No commit, push, tag, release, deployment, Space creation, or upload was performed.

## Final local verification

| Check | Result |
|---|---|
| Python | 3.12.3 via `.venv\Scripts\python.exe` |
| Production Torch | `2.15.0+cpu`; CUDA unavailable; CPU inference retained |
| Regression suite | 54/54 passed after the Torch upgrade |
| Working-environment integrity | `pip check`: no broken requirements |
| Working-environment audit | 85 dependency records; zero known vulnerabilities reported |
| Clean production environment | Fresh install in a separate temporary virtual environment succeeded |
| Clean-environment integrity | `pip check`: no broken requirements |
| Clean-environment audit | 79 dependency records; zero known vulnerabilities reported |
| Clean-environment imports/UI | Torch, Transformers, Gradio, Hub, root launcher, and `build_ui()` succeeded |
| Pinned model | Loaded revision `6626e...f7c8` with safetensors on CPU; runtime validation passed |
| Live Gradio API | Endpoint discovery, valid prediction, rejection, and truncation cases passed |
| Server cleanup | Spawned server stopped; no listener remained on port 7860 |

The regression command was:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

The clean-environment live API returned the following observed behavior:

- Valid 21-word article: `FAKE`, 63.08% confidence, 28 original/processed tokens, no truncation.
- Invalid short article: `## Input rejected` and no article statistics.
- Long article: `FAKE`, 51.55% confidence, 404 original tokens, 256 processed tokens, truncation reported.

These are regression observations, not factual-accuracy claims.

## Security remediation record

| Package | Before | Final candidate | Status |
|---|---:|---:|---|
| Torch | 2.14.0+cpu | 2.15.0+cpu | Upgraded to the version identified as patched for `GHSA-v32g-mr63-3j83` |
| Gradio | 6.28.0 | 6.33.0 | Upgraded |
| Gradio Client | 2.7.1 | 2.7.2 | Upgraded |
| Pillow | 12.3.0 | 13.0.0 | Upgraded |
| Filelock | 4.2.4 | 4.3.0 | Upgraded |
| Setuptools | vulnerable historical version | 84.1.0 in the working environment | Remediated |

Audit evidence:

- `results/phase4_dependency_security_audit_torch_2_15.json`
- `results/phase4_clean_environment_dependency_audit_torch_2_15.json`

The earlier `phase4_dependency_security_audit*.json` files are historical snapshots and must not be described as the final dependency state. `pip-audit` is a point-in-time database-backed scan; zero reported vulnerabilities does not prove exhaustive advisory coverage.

## Model and behavioral invariants

The release work retained:

- Repository `sukh0i57/fake-news-distilbert-robust`.
- Immutable revision `6626e323e169a390330e29e9033fc97a0f5bf7c8`.
- CPU-only inference.
- Labels `0 = REAL`, `1 = FAKE`.
- Existing model thresholds and 256-token model input.
- Root `app.py` as the supported launcher; `src/app.py` delegates to it for compatibility.
- `use_safetensors=True`, `trust_remote_code=False`, and anonymous model retrieval.

Recorded model hashes are in `results/model_publication_verification.json`; `models/README.md` now matches that evidence.

## Input-cost measurement

The exact-token-count path was measured at the maximum accepted combined input size of 100,000 characters after the Torch upgrade. Across deliberately dense samples, the observed maximum was 100,002 tokens and 208.9159 ms for one token-count pass. The measurement is in `results/phase4_token_count_overhead_torch_2_15.json`.

This bounds the tested local cases, not every possible Unicode/tokenizer input or slower host. The application still performs an exact full-input tokenization for statistics before inference tokenization and truncation.

## Documentation and evidence status

Completed locally:

- README points to the supported launcher and presents qualified internal/external metrics.
- Model card records intended use, limitations, evaluation qualifications, provenance gaps, and unresolved licensing.
- Security and deployment documents describe the actual local/demo posture.
- Model retrieval documentation records the pinned revision and matching file hashes.
- Production, research, and historical/training dependency scopes are separated.
- Notebook scan found no GitHub, Hugging Face, AWS, private-key, or generic secret-assignment pattern in the two tracked notebooks.

Notebook scope remains deliberate: both tracked notebooks are historical research artifacts. `Fake_News_Detection_Robustness_Upgrade.ipynb` retains 99 outputs and Colab/widget metadata; `fake_news_distilbert.ipynb` retains one output and Colab metadata. Their outputs and metadata have not been scrubbed, so they require a final publication review rather than being treated as production runtime files.

## Remaining blockers outside the local runtime verdict

1. **Release commit absent.** The hardened source, tests, benchmarks, documentation, and evidence are modified or untracked relative to `HEAD`. A release must not be cut from the current commit.
2. **Rights unresolved.** No repository license is asserted; code, datasets, checkpoint reuse/redistribution rights, and complete training provenance remain unresolved.
3. **Hosted target unverified.** Linux and Hugging Face Spaces installation, startup, browser behavior, and operational controls have not been tested.
4. **Public-service controls absent.** The app has no authentication, authorization, tenant isolation, or application-level rate limiting. Queue concurrency of one is only capacity control.
5. **Notebook publication review pending.** Historical output and Colab metadata require an explicit keep/scrub/exclude decision before publication.
6. **Publication approval absent.** Commit, push, tag, release, deployment, Space creation, and uploads require explicit approval.

## Proposed release file scope

Include after final review:

- Runtime: `app.py`, `src/`, `assets/style.css`, `requirements.txt`.
- Tests: `tests/`.
- Documentation: `README.md`, `MODEL_CARD.md`, `SECURITY.md`, `DEPLOYMENT.md`, `models/README.md`.
- Research/reproducibility manifests: `requirements-research.txt`, `requirements-training.txt`, and any retained historical manifests with clear labels.
- Evidence: the evaluation reports and selected machine-readable release artifacts, including final model verification and the two Torch 2.15 audit files.
- Benchmarks: scripts and selected results whose recorded environment/version is stated accurately.

Exclude or separately classify:

- Virtual environments, caches, downloaded weights, local data, credentials, and temporary logs.
- Historical audit snapshots from any claim about the final release state.
- Startup logs unless intentionally retained as evidence.
- Notebook outputs/metadata unless the publication review accepts them.

## Publication commands — reference only

These commands are intentionally not executed. Construct the exact file list first; do not use a blind `git add .`.

```powershell
# Inspect the candidate
git status --short
git diff --check
git diff -- README.md MODEL_CARD.md SECURITY.md DEPLOYMENT.md requirements.txt app.py src tests

# Stage only the approved manifest
git add <approved-release-files>
git diff --cached --check
git diff --cached --stat

# Requires explicit approval
git commit -m "release: prepare NewsLens v1.0.0"
git tag -a v1.0.0 -m "NewsLens v1.0.0"
git push origin phase-4-final-release
git push origin v1.0.0
```

For a Hugging Face Space, create and validate a clean Space repository only after Linux verification and approval. With `<owner>` replaced and an explicitly curated Space directory, the installed Hugging Face CLI accepts:

```powershell
# Requires explicit approval and prior `hf auth login`
hf repos create <owner>/newslens --type space --sdk gradio --private
hf upload <owner>/newslens <curated-space-directory> . --repo-type space --commit-message "Release NewsLens v1.0.0"
```

Do not upload the working tree wholesale: it contains historical research files and local release evidence that are not part of the Space runtime. No Space URL or hosted verification exists yet.
