# Model retrieval and verification

NewsLens does not store model weights in this repository.

The application downloads the public model at:

- Repository: `sukh0i57/fake-news-distilbert-robust`
- Pinned revision: `6626e323e169a390330e29e9033fc97a0f5bf7c8`

Run the supported application entry point:

```powershell
python app.py
```

On first use, Transformers/Hugging Face Hub downloads the pinned revision unless it is already present in the local cache. The loader uses `use_safetensors=True`, `trust_remote_code=False`, and `token=False`, then validates architecture, labels, tokenizer vocabulary, parameter count, token capacity, CPU placement, and evaluation mode.

Recorded verification hashes are in `results/model_publication_verification.json`:

- `model.safetensors`: `d82688fdebd371a15f19299c28ecd59e29dd3e17fd7a0c51493c288bb4435248`
- `config.json`: `5823fa402c9827de03e3caa4ceed8159dc14342cbcec938586747b2c4a350f4d`
- `tokenizer.json`: `0d3aef594edd5f9b53e7f814277a9171dc70ff93eb66bda6e01f7aa53997d963`
- `tokenizer_config.json`: `e731cd915bceb73664cccc7245eca2d99bae2ba1ed539f07fce6fba9fe450968`

The verification artifact establishes model-file integrity for the recorded check. It does not establish training-data provenance, complete dataset lineage, licensing rights, factual accuracy, fairness, or fitness for high-impact use. Confirm rights with the relevant rights holders before reuse or redistribution.
