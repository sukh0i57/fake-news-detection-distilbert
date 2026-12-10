# NewsLens v1.0.0 — Private Local Release Manifest

This explicit allowlist governs the private release commit and clean source archive. It is not permission to publish or to stage files outside the reviewed list.

## Runtime

- `app.py`
- `src/__init__.py`
- `src/app.py`
- `src/config.py`
- `src/controller.py`
- `src/model_loader.py`
- `src/predict.py`
- `src/preprocessing.py`
- `src/ui.py`
- `assets/style.css`
- `requirements.txt`

## Tests

- `tests/__init__.py`
- `tests/test_app.py`
- `tests/test_controller.py`
- `tests/test_prediction.py`
- `tests/test_preprocessing.py`

## Public documentation

- `README.md`
- `MODEL_CARD.md`
- `SECURITY.md`
- `DEPLOYMENT.md`
- `RELEASE_NOTES.md`
- `models/README.md`
- `.gitignore`

## Research and dependency records

- `requirements-research.txt`
- `requirements-training.txt`
- `requirements-original.txt` — exclude from this release: unpinned historical snapshot
- `requirements-pre-security.txt` — exclude from this release: pre-remediation snapshot with non-publication encoding/history
- `notebooks/publication/README.md` and its sanitized notebook copies — optional historical research artifacts; source notebooks remain excluded

## Benchmark source

- `benchmarks/__init__.py`
- `benchmarks/inference_latency.py`
- `benchmarks/input_length.py`
- `benchmarks/model_loading.py`
- `benchmarks/performance_report.py`
- `benchmarks/stability.py`
- `benchmarks/startup.py`
- `benchmarks/system_profile.py`

## Release evidence

- `results/model_publication_verification.json`
- `results/phase4_dependency_security_audit_torch_2_15.json`
- `results/phase4_clean_environment_dependency_audit_torch_2_15.json`
- `results/phase4_token_count_overhead_torch_2_15.json`
- Existing external-evaluation reports and artifacts that remain accurate
- `reports/FINAL_RELEASE_PROGRESS.md`
- `reports/FINAL_PROJECT_COMPLETION_REPORT.md`
- `reports/PROPOSED_RELEASE_MANIFEST.md`
- `reports/Phase_4_Performance_Report.md` only as a clearly historical pre-final benchmark report unless regenerated
- `docs/PORTFOLIO_AND_INTERVIEW_GUIDE.md`

## Exclude from release by default

- `.venv/`, any other virtual environment, caches, local model downloads, and datasets
- `results/startup_run_*.log`
- Historical dependency-audit snapshots not selected as final evidence
- Duplicate or superseded benchmark images/results not cited by current documentation
- Secrets, environment files, credentials, and local paths beyond intentionally recorded test-environment evidence

## Mandatory pre-stage checks

```powershell
git status --short
git diff --check
git ls-files --others --exclude-standard
```

Use an explicit `git add <files...>` after review. Do not stage the repository wholesale.
