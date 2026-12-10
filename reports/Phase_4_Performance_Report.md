# NewsLens - Phase 4 Performance Evaluation

> **Historical pre-final evidence.** This report records the earlier Torch 2.14.0+cpu, Gradio 6.28.0, and 44-test runtime. It is retained for audit history and must not be read as final v1.0.0 runtime verification. Current release-candidate evidence is recorded in `FINAL_RELEASE_PROGRESS.md`.

> Local CPU Performance, Functional Reliability, Memory Stability and Offline Operation

**Application version:** 1.0.0
**Generated:** 2026-12-10T11:18:46.218555+00:00

---

## 1. Executive Summary

This report presents the local performance evaluation of NewsLens, an AI-powered news classification application based on DistilBERT.

The evaluation covers model loading, inference latency, input length sensitivity, repeated-request stability, offline operation and complete application startup.

| Key metric | Result |
|---|---:|
| Automated regression tests | 44/44 |
| Stability requests | 100/100 |
| Mean direct inference latency | 131.49 ms |
| Mean application startup | 22.03 s |
| Loaded application RSS | 679.55 MiB |
| External dataset accuracy | 65.35% |

---

## 2. Experimental Environment

| Component | Configuration |
|---|---|
| Operating system | Windows 11 |
| Architecture | AMD64 |
| Processor | AMD64 Family 25 Model 80 Stepping 0, AuthenticAMD |
| Physical CPU cores | 8 |
| Logical CPU cores | 16 |
| Total system RAM | 15.40 GiB |
| Python | 3.12.3 |
| PyTorch | 2.14.0+cpu |
| Transformers | 5.17.0 |
| Gradio | 6.28.0 |
| Hugging Face Hub | 1.33.0 |
| Execution device | cpu |
| PyTorch CPU threads | 8 |

The environment information represents the recorded system profile at the time of benchmarking.

## 3. Model Configuration

- Model repository: `sukh0i57/fake-news-distilbert-robust`
- Model revision: `6626e323e169a390330e29e9033fc97a0f5bf7c8`
- Architecture: DistilBERT sequence classification
- Model parameters: 66,955,010
- Maximum model input length: 256 tokens
- Class 0: REAL
- Class 1: FAKE
- Execution device: CPU
- Model loading strategy: Lazy initialization with caching

## 4. Functional Verification

| Verification category | Passed | Total |
|---|---:|---:|
| Automated regression tests | 44 | 44 |
| Manual UI acceptance tests | 15 | 15 |
| Mixed workload stability | 100 | 100 |
| Offline verification | 11 | 11 |
| Application startup | 3 | 3 |
| Inference consistency | 50 | 50 |
| Input length consistency | 140 | 140 |

Manual UI and offline results are user-confirmed. Automated regression test counts were recorded during previous local execution. These tests are not independent measurements of factual classification accuracy.

## 5. Model Loading Performance

| Measurement | Duration |
|---|---:|
| Dependency imports | 18.9688 s |
| Cached model loading | 1.3344 s |
| First prediction | 0.2676 s |
| Cached model retrieval | 4.20 µs |

Model download time was excluded. The benchmark used previously downloaded model files.

### Memory during model initialization

| Stage | Process RSS |
|---|---:|
| Initial Python process | 17.11 MiB |
| After dependency imports | 300.03 MiB |
| After model loading | 575.12 MiB |
| After first prediction | 599.42 MiB |

## 6. Inference Latency Performance

| Metric | Result |
|---|---:|
| Measured predictions | 50 |
| Minimum latency | 107.60 ms |
| Maximum latency | 157.19 ms |
| Mean latency | 131.49 ms |
| Median latency | 132.56 ms |
| P95 latency | 146.60 ms |
| P99 latency | 157.19 ms |
| Standard deviation | 10.56 ms |
| Sequential throughput | 7.60 predictions/s |
| Resident memory change | 0.00 MiB |

![Sequential inference latency](../results/phase4_inference_latency.png)

*Figure 1. Latency across measured sequential predictions.*

The benchmark measures the complete safe prediction function, including preprocessing, tokenization and model inference. Model loading is excluded.

## 7. Input Length Performance

| Original tokens | Processed tokens | Padding tokens | Mean latency | P95 latency | Truncated |
|---:|---:|---:|---:|---:|---|
| 32 | 32 | 224 | 136.14 ms | 142.74 ms | No |
| 64 | 64 | 192 | 127.81 ms | 133.50 ms | No |
| 128 | 128 | 128 | 141.17 ms | 154.43 ms | No |
| 256 | 256 | 0 | 131.13 ms | 137.64 ms | No |
| 512 | 256 | 0 | 150.29 ms | 173.54 ms | Yes |
| 1024 | 256 | 0 | 148.42 ms | 151.69 ms | Yes |
| 2048 | 256 | 0 | 163.21 ms | 167.20 ms | Yes |

![Input length performance](../results/phase4_input_length.png)

*Figure 2. Mean and P95 latency across input lengths.*

Total measured predictions: 140.

Prediction consistency: 100.00%.

All model input tensors have a fixed length of 256 tokens. Shorter inputs are padded and longer inputs are truncated. Original article length can still affect preprocessing and tokenization time.

## 8. Repeated-Request Stability

| Metric | Result |
|---|---:|
| Attempted requests | 100 |
| Passed requests | 100 |
| Accepted requests | 80 |
| Rejected requests | 20 |
| Failed requests | 0 |
| Unexpected errors | 0 |
| Total duration | 11.09 s |
| Mixed workload throughput | 9.01 requests/s |
| Initial RSS | 602.60 MiB |
| Final RSS | 602.79 MiB |
| RSS change | 0.19 MiB |
| Model cache hits | 80 |
| Additional cache misses | 0 |

### Request category results

| Category | Total | Passed | Failed |
|---|---:|---:|---:|
| Long | 20 | 20 | 0 |
| Non English | 5 | 5 | 0 |
| Standard | 30 | 30 | 0 |
| Html | 15 | 15 | 0 |
| Headline | 15 | 15 | 0 |
| Empty | 5 | 5 | 0 |
| Numeric | 5 | 5 | 0 |
| Short | 5 | 5 | 0 |

### Valid and invalid request latency

| Metric | Valid requests | Invalid requests |
|---|---:|---:|
| Minimum | 110.9984 ms | 0.0036 ms |
| Maximum | 195.3654 ms | 11.8946 ms |
| Mean | 138.4115 ms | 0.6299 ms |
| Median | 138.0273 ms | 0.0399 ms |
| P95 | 161.6464 ms | 0.0762 ms |

![Memory stability](../results/phase4_stability_memory.png)

*Figure 3. Resident memory across 100 requests. The vertical axis is magnified.*

The application demonstrated short-term memory stability under the tested sequential workload. The benchmark does not establish long-duration or concurrent-user capacity.

## 9. Offline Operation Verification

- Verification status: PASSED
- Passed tasks: 11/11
- Verification method: Manual end-to-end testing
- Evidence: User-confirmed manual verification

NewsLens was manually verified to operate locally without an active internet connection using cached model files and installed dependencies.

## 10. Application Startup Performance

| Metric | Mean result |
|---|---:|
| Startup time | 22.03 s |
| First API request | 1853.32 ms |
| Warm API request | 1041.58 ms |
| Startup aggregate RSS | 374.62 MiB |
| Loaded aggregate RSS | 679.55 MiB |
| Additional observed RSS | 304.93 MiB |
| Warm request latency reduction | 43.80% |

### Individual startup experiments

| Run | Startup | First request | Warm request | Initial RSS | Loaded RSS |
|---:|---:|---:|---:|---:|---:|
| 1 | 22.242 s | 1910.78 ms | 1053.92 ms | 374.09 MiB | 679.43 MiB |
| 2 | 21.651 s | 1849.84 ms | 1042.58 ms | 374.79 MiB | 678.95 MiB |
| 3 | 22.207 s | 1799.35 ms | 1028.26 ms | 374.97 MiB | 680.27 MiB |

![Application startup time](../results/phase4_startup_time.png)

*Figure 4. Startup time across three independent Python process launches.*

![API latency](../results/phase4_api_latency.png)

*Figure 5. First and warm API request latency.*

![Memory comparison](../results/phase4_memory_comparison.png)

*Figure 6. Resident memory measurements across different execution stages and experiments.*

### Memory measurement correction

The initial startup benchmark measured only the Windows Python parent process, producing an unrepresentative memory measurement of approximately 4 MiB.

The corrected benchmark includes the parent process and its descendants. The resulting measurements represent aggregate process-tree RSS, which may double-count shared memory pages.

The initial benchmark is excluded from the consolidated performance statistics.

## 11. External Model Evaluation

| Metric | Result |
|---|---:|
| Dataset | WELFake |
| Exact non-overlap samples | 27,196 |
| Accuracy | 65.35% |
| Weighted F1 | 61.53% |
| REAL-class recall | 33.84% |
| FAKE-class recall | 96.92% |

These values are previously recorded Phase 2 external evaluation results, not newly calculated Phase 4 metrics.

The model's functional reliability must not be confused with factual correctness. NewsLens is a text classifier and not an independent fact-checking system.

## 12. Limitations

- All performance experiments were conducted on a local CPU.
- Requests were sequential, not concurrent.
- Input length experiments used synthetic repeated text.
- The model uses fixed padding to 256 tokens.
- Articles exceeding 256 tokens are truncated.
- The stability benchmark was short-duration.
- Short-term memory stability does not prove absence of memory leaks.
- Offline operation requires previously downloaded model files and dependencies.
- Application startup measurements exclude browser rendering.
- Startup memory represents aggregate process-tree RSS.
- Shared memory pages may be counted more than once.
- Startup shutdown verification primarily monitors the launched process.
- Three startup experiments are insufficient to characterize all startup variability.
- Local API performance does not establish public deployment performance.
- Functional test success does not establish factual classification accuracy.
- External evaluation labels are not independently fact-checked.
- Exact checkpoint training provenance remains unresolved.

## 13. Conclusion

NewsLens demonstrated successful local CPU execution, consistent repeated predictions, correct input validation, short-term memory stability and offline functionality.

The results support progression to dependency configuration and deployment preparation. Additional security, concurrent-load and hosted-environment testing would be required before making production-readiness claims.

## 14. Reproducibility

The source benchmark reports are stored in `results/` and the benchmark scripts are stored in `benchmarks/`.

To regenerate the performance report and graphs:

```powershell
python -m benchmarks.performance_report
```

### Source benchmark reports

- [phase4_system_profile.json](../results/phase4_system_profile.json)
- [phase4_model_loading_benchmark.json](../results/phase4_model_loading_benchmark.json)
- [phase4_inference_latency_benchmark.json](../results/phase4_inference_latency_benchmark.json)
- [phase4_input_length_benchmark.json](../results/phase4_input_length_benchmark.json)
- [phase4_stability_benchmark.json](../results/phase4_stability_benchmark.json)
- [phase4_offline_verification.json](../results/phase4_offline_verification.json)
- [phase4_startup_benchmark.json](../results/phase4_startup_benchmark.json)

---

*NewsLens v1.0.0 - Phase 4 Performance Evaluation*
