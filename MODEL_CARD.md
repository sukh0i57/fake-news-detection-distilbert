---
language: en
pipeline_tag: text-classification
library_name: transformers
---

# NewsLens Robust DistilBERT — Model Card

## Model details

| Field | Value |
|---|---|
| Repository | `sukh0i57/fake-news-distilbert-robust` |
| Pinned model revision | `6626e323e169a390330e29e9033fc97a0f5bf7c8` |
| Architecture | DistilBERT sequence classification |
| Parameters | 66,955,010 |
| Vocabulary size | 30,522 |
| Labels | `0 = REAL`, `1 = FAKE` |
| Maximum input | 256 tokens |
| Loading controls | pinned revision, safetensors, `trust_remote_code=False` |

## Intended use

NewsLens is for research and demonstration of news-text classification. The `REAL` and `FAKE` outputs are dataset labels, not factual determinations. The model does not retrieve evidence, verify sources, or establish objective truth.

Do not use it as the sole basis for editorial, legal, financial, medical, safety, eligibility, moderation, or other high-impact decisions.

## Input and output

The reported model input was title plus article text; subject and date fields were excluded. NewsLens accepts an optional headline and article, then processes the first 256 tokenizer tokens. Longer inputs are truncated.

The classifier returns softmax scores for `REAL` and `FAKE`. These are model scores, not calibrated probabilities that a claim is true or false.

## Training and provenance

The checkpoint was reportedly initialized from `distilbert-base-uncased` and fine-tuned for two epochs with learning rate `2e-5`, batch size 16, and maximum length 256.

**Provenance limitation:** exact checkpoint-training provenance is not fully established. This card makes no unsupported claim about complete dataset lineage, licenses, trainer version, seed, hardware, or reproducibility.

## Evaluation

### Reported similarity-aware internal validation

The reported robust experiment began with 38,646 articles after exact-text deduplication and used an approximate similarity-aware grouped split.

| Metric | Result |
|---|---:|
| Validation articles | 7,727 |
| Accuracy | 99.92% |
| Weighted precision | 99.92% |
| Weighted recall | 99.92% |
| Weighted F1 | 99.92% |

| Actual label | Predicted REAL | Predicted FAKE |
|---|---:|---:|
| REAL | 4,236 | 5 |
| FAKE | 1 | 3,485 |

Grouping used normalized text, TF-IDF, nearest neighbors, and connected components, with a 0.95 similarity threshold and a maximum of 10 neighbors considered per article. It reduces some observed overlap but does not establish full source, event, topic, or writing-style independence.

### Reported external WELFake evaluation

On 27,196 reported exact-non-overlap articles at a 0.50 FAKE threshold:

| Metric | Result |
|---|---:|
| Accuracy | 65.35% |
| Weighted F1 | 61.53% |
| REAL recall | 33.84% |
| FAKE recall | 96.92% |

This result shows material asymmetric error: many REAL-class articles were predicted as FAKE at the default threshold. The external labels were not independently fact-checked. Do not select a production threshold from these reported test-set results without a separate validation protocol.

## Risks and limitations

- It learns correlations in labeled text rather than checking evidence.
- Data and labels may encode source, topic, temporal, stylistic, and annotation biases.
- Text beyond 256 tokens is discarded for model inference.
- External performance is lower and materially asymmetric versus internal validation.
- It is not established for non-English, adversarial, current-event, or high-stakes decisions.
- Softmax confidence may be poorly calibrated outside evaluated data.

## Verification evidence

See `results/robust_distilbert_metrics.json`, `reports/Phase_3_External_Evaluation_Report.md`, and `results/model_publication_verification.json` where present. These artifacts support the recorded checks; they do not establish factual accuracy, fairness, safety, or complete provenance.

## License

No code, model, or dataset license is asserted here. Confirm rights with the relevant rights holder before reuse or redistribution.
