# Deployment

## Supported status

The verified target is a local Windows CPU demo using Python 3.12. Hosted Linux and Hugging Face Spaces behavior have not been verified from this workspace and must not be represented as release-tested.

## Runtime

- Entry point: `python app.py`
- Model: `sukh0i57/fake-news-distilbert-robust`
- Pinned model revision: `6626e323e169a390330e29e9033fc97a0f5bf7c8`
- Device: CPU
- Model input: first 256 tokens, including special tokens

## Environment variables

| Variable | Default | Purpose |
|---|---|---|
| `GRADIO_SERVER_NAME` | `127.0.0.1` locally; `0.0.0.0` when `SPACE_ID` is set | Bind address |
| `GRADIO_SERVER_PORT` | `7860` | Integer port from 1 through 65535 |
| `SPACE_ID` | unset | Enables the hosted bind default |

No token is required to retrieve the configured public model revision. Do not commit model tokens, service credentials, or environment files.

## Local Windows launch

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python app.py
```

The first run downloads the pinned model revision unless it is already cached. Open the local URL printed by Gradio. The default bind is `127.0.0.1:7860`.

## POSIX launch

```bash
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python app.py
```

This command sequence is installation guidance, not evidence that Linux execution has been verified.

## Hugging Face Spaces preparation

`app.py` detects `SPACE_ID` and selects `0.0.0.0` as its default bind. Before creating or publishing a Space, perform and record a clean Linux installation, startup, model-download/cache check, browser/API smoke test, and post-deployment health check. Use `app.py` as the entry point.

This is an academic demonstration, not a production fact-checking service. Its public controls are deliberately limited to a 16-request queue, single-request inference concurrency, validation limits, generic error output, disabled Gradio analytics and monitoring, strict CORS, and no allowlisted file paths. It does not persist submitted articles. Queue capacity does not provide authentication or rate limiting.

## Operations and rollback

Model-loading and inference failures are presented to callers as generic errors. Capture process logs and health signals outside the app if operating it beyond local use. Deploy immutable source revisions with their matching dependency manifest; roll back by redeploying the prior verified source revision and manifest.
