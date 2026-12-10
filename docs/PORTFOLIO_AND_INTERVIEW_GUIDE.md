# NewsLens — Portfolio and Interview Guide

## Resume Entry

**NewsLens — DistilBERT News-Text Classification Research and Local Application**

- Fine-tuned and evaluated a DistilBERT binary text classifier, comparing it with a TF-IDF/Logistic Regression baseline and preserving a pinned, CPU-only inference pipeline with a 256-token input limit.
- Investigated generalization beyond high internal scores: the robust internal result was 99.9224% accuracy, while exact-non-overlap WELFake evaluation produced 65.35% accuracy and 61.53% weighted F1 across 27,196 articles.
- Performed duplicate, truncation, confidence, threshold-sensitivity, and class-specific error analyses; identified 33.84% REAL recall versus 96.92% FAKE recall as a major transfer limitation.
- Built a modular Gradio application with validation, immutable model loading, hardened local launch settings, CPU inference, and a 55-test automated regression suite.

## Portfolio Description

NewsLens studies a difficult distinction that is often hidden by headline accuracy: fitting a labeled news dataset is not the same as generalizing to unfamiliar sources. The project begins with a TF-IDF/Logistic Regression baseline, develops a DistilBERT sequence classifier, and then revisits the internal result with exact deduplication and approximate similarity grouping. The selected robust checkpoint recorded 99.9224% internal accuracy, but an exact-non-overlap evaluation on 27,196 WELFake articles reached 65.35% accuracy and 61.53% weighted F1. REAL recall fell to 33.84%, exposing substantial source and distribution sensitivity.

The application layer turns the research artifact into a private local demonstration. It uses a root launcher and separate configuration, preprocessing, model-loading, prediction, controller, and UI modules. The loader retrieves an immutable Hugging Face revision, requires safetensors, rejects remote code, validates model invariants, and keeps inference on CPU. The UI accepts an optional headline and article text, sanitizes HTML, enforces size limits, reports exact token and truncation information, and clearly separates dataset labels from factual verification.

The release includes automated tests for preprocessing boundaries, controller behavior, probability and label invariants, model truncation, and server safeguards. It is a private local release rather than a public deployment; Linux and hosted operation remain unverified, and dataset, checkpoint, provenance, and licensing limitations remain documented.

## Interview Preparation

### 1. Why did you choose DistilBERT?

DistilBERT retains much of BERT's contextual language capability with fewer parameters and lower inference cost. That made it suitable for a CPU-only portfolio application while still testing whether contextual representations outperform a sparse lexical baseline. The choice was about balancing model capacity, deployment cost, and reproducibility—not assuming a transformer would automatically generalize.

### 2. Why did you use Logistic Regression as a baseline?

TF-IDF with Logistic Regression is fast, strong for text classification, and easy to interpret. It establishes whether the transformer adds meaningful value over word-frequency patterns. Its very high score also helped reveal that this dataset was easy to separate internally and that high validation accuracy alone was not enough evidence of real-world robustness.

### 3. How did you preprocess the dataset?

I normalized the available news fields, handled missing values, combined title and article text for the transformer input, encoded the two labels consistently, and removed exact duplicate text for the robustness experiment. I also grouped approximate similarities for the robust split to reduce obvious near-duplicate leakage across training and validation. The application independently sanitizes HTML, collapses whitespace, validates types and lengths, and preserves the title-plus-article input convention.

### 4. What is data leakage?

Data leakage occurs when information unavailable at genuine prediction time influences training or evaluation. In text classification, near-identical articles split between training and validation can let the model recognize wording rather than learn transferable patterns. That produces an inflated validation score. Exact deduplication and similarity-aware grouping reduce this risk, although they do not prove independence by source, event, topic, or writing style.

### 5. Why did internal accuracy differ from external accuracy?

The internal and external data came from different distributions. Internal examples shared collection methods, sources, time periods, topics, and stylistic artifacts with the training set. Even after duplicate controls, those shared signals remained. WELFake introduced different source mixtures and labeling processes. The drop from 99.9224% robust internal accuracy to 65.35% external accuracy shows that the model learned dataset-specific signals that did not transfer reliably.

### 6. Why does the model misclassify many REAL articles?

The external confusion pattern suggests the model associates features common in unfamiliar REAL articles with the training set's FAKE class. Source style, vocabulary, formatting, topic mix, and truncation can all contribute. At the default threshold, REAL recall was 33.84% while FAKE recall was 96.92%, so the model was strongly biased toward predicting FAKE on the external set. This is a distribution-shift problem, not evidence that those articles were factually false.

### 7. What is token truncation?

A transformer accepts a fixed maximum sequence length. NewsLens uses 256 tokens including special tokens. If title-plus-article input is longer, tokens after that boundary are omitted from inference. Important evidence near the end of an article can therefore be lost. The application reports original token count, processed token count, and whether truncation occurred.

### 8. How does the prediction pipeline work?

The controller validates and preprocesses the headline and article, removes HTML, normalizes whitespace, and constructs the model text. The tokenizer computes exact input statistics and creates a padded/truncated tensor limited to 256 tokens. The DistilBERT classifier runs in evaluation mode on CPU. Softmax converts logits to class probabilities, the highest-scoring class maps to REAL or FAKE, and the UI formats the probabilities, confidence, token counts, truncation state, and warnings.

### 9. How did you test the application?

I used Python `unittest` across preprocessing, controller, prediction, and launcher behavior. Tests cover invalid types, empty and short inputs, exact size boundaries, HTML removal, optional headlines, combined-size limits, controlled failures, probability ranges and sums, label mapping, truncation, low-confidence warnings, local and hosted bind defaults, disabled analytics, and hardened launch settings. The final private-release run passed 55 of 55 tests, and `pip check` plus Git whitespace validation also passed.

### 10. What are the limitations?

The largest limitation is weak external generalization, especially REAL recall. The model sees only the first 256 tokens, does not retrieve evidence, and outputs dataset labels rather than factual truth. Exact training provenance remains incomplete. Dataset and checkpoint reuse rights remain unresolved, the repository has no assigned license, automated PyTorch CPU-wheel audit coverage is incomplete, and Linux or hosted deployment was not verified.

### 11. How did you improve application security?

I pinned dependencies and the model revision, required safetensors, disabled remote model code, validated model invariants, and forced CPU evaluation mode. Input validation limits article, headline, and combined payload sizes. The Gradio configuration disables analytics and monitoring, blocks working-directory file exposure, uses no allowed file paths, disables sharing, enables strict CORS, serializes inference, caps the queue, and avoids exposing detailed errors to callers. These controls support a local demo; they do not add authentication or platform-level abuse protection.

### 12. What would you improve in a future version?

I would first resolve dataset and checkpoint provenance and licensing, then rebuild the dataset with source-, publisher-, event-, and time-aware splits. I would evaluate calibrated thresholds per operating goal, add more diverse independently reviewed external datasets, study longer-context or hierarchical article models, and measure calibration rather than relying on raw softmax confidence. For public operation, I would add authenticated access, platform rate limits, monitoring, Linux verification, hosted smoke tests, and an explicit incident and rollback process.
