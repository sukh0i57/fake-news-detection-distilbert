# Security Policy

## Scope

NewsLens is a local/demo-oriented Gradio application. This policy covers the application source and release configuration in this repository. Historical notebooks and research manifests are not supported production environments.

## Reporting a vulnerability

Do not open a public issue for a suspected vulnerability. Use the repository maintainer's private GitHub security-advisory channel when one is enabled. Until that channel is enabled, keep reports private and include the affected revision, reproduction steps, impact, and relevant logs without sending tokens, private submissions, or other sensitive data.

## Deployment posture

The application provides no authentication, authorization, tenant isolation, or application-level rate limiting. Its serialized inference queue controls local capacity; it is not abuse protection. Any public deployment requires platform access control, TLS, request limits, logging, monitoring, and an incident response path.

The loader retrieves a public, immutable Hugging Face model revision with `use_safetensors=True` and `trust_remote_code=False`. Production now pins `torch==2.15.0+cpu`, the patched version identified by PyTorch advisory `GHSA-v32g-mr63-3j83`. Post-upgrade `pip-audit` runs against both the working environment and a separately created clean production environment reported no known vulnerabilities in the dependency records they resolved. These point-in-time scans do not guarantee that every present or future advisory is covered. See `reports/FINAL_RELEASE_PROGRESS.md` for the evidence and current verification status.
