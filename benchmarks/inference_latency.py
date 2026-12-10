import json
import math
import time
import statistics
import os

from datetime import datetime, timezone

import psutil


# ==========================================
# BENCHMARK CONFIGURATION
# ==========================================

WARMUP_RUNS = 5

BENCHMARK_RUNS = 50

MIN_AVAILABLE_GIB = 2.0

CONFIDENCE_TOLERANCE = 1e-6

PROCESS = psutil.Process(os.getpid())

ARTICLE = (
    "The government announced a new education "
    "policy following discussions with several "
    "education experts on Monday."
)


# ==========================================
# MEMORY MONITORING
# ==========================================

def get_memory_snapshot():

    memory = PROCESS.memory_info()

    system_memory = psutil.virtual_memory()

    return {
        "process_rss_mib": round(
            memory.rss / 1024**2, 2
        ),

        "peak_working_set_mib": round(
            getattr(memory, "peak_wset", memory.rss)
            / 1024**2, 2
        ),

        "system_available_mib": round(
            system_memory.available / 1024**2, 2
        ),

        "system_memory_percent": (
            system_memory.percent
        )
    }


def check_available_memory():

    available_gib = (
        psutil.virtual_memory().available
        / 1024**3
    )

    if available_gib < MIN_AVAILABLE_GIB:

        raise RuntimeError(
            f"Available RAM is only "
            f"{available_gib:.2f} GiB. "
            "Benchmark requires at least 2 GiB "
            "before model loading."
        )


# ==========================================
# PERCENTILE CALCULATION
# ==========================================

def calculate_percentile(values, percentile):

    sorted_values = sorted(values)

    index = math.ceil(
        percentile / 100 * len(sorted_values)
    ) - 1

    return sorted_values[index]


# ==========================================
# LATENCY BENCHMARK
# ==========================================

def run_benchmark():

    print("=" * 60)
    print("NEWSLENS INFERENCE LATENCY BENCHMARK")
    print("=" * 60)

    check_available_memory()

    from src.config import (
        PROJECT_ROOT,
        APP_NAME,
        APP_VERSION,
        MODEL_ID,
        MODEL_REVISION,
        DEVICE
    )

    from src.model_loader import load_model

    from src.predict import predict_news_safe

    import torch

    check_available_memory()

    print("\nLoading model...")

    load_model()


    # --------------------------------------
    # STAGE 1: WARM-UP
    # --------------------------------------

    print(
        f"\nExecuting {WARMUP_RUNS} warm-up runs..."
    )

    warmup_latencies = []

    for index in range(WARMUP_RUNS):

        start = time.perf_counter()

        reference_result = predict_news_safe(
            ARTICLE
        )

        elapsed_ms = (
            time.perf_counter() - start
        ) * 1000

        warmup_latencies.append(elapsed_ms)

        print(
            f"Warm-up {index + 1}/{WARMUP_RUNS}: "
            f"{elapsed_ms:.2f} ms"
        )


    # --------------------------------------
    # STAGE 2: INITIAL MEMORY
    # --------------------------------------

    before_benchmark = get_memory_snapshot()

    latencies = []

    consistent_predictions = 0

    maximum_confidence_difference = 0.0

    memory_samples = []


    # --------------------------------------
    # STAGE 3: MEASURED PREDICTIONS
    # --------------------------------------

    print(
        f"\nExecuting {BENCHMARK_RUNS} "
        "measured predictions..."
    )

    benchmark_start = time.perf_counter()

    for index in range(BENCHMARK_RUNS):

        start = time.perf_counter()

        result = predict_news_safe(ARTICLE)

        elapsed_ms = (
            time.perf_counter() - start
        ) * 1000

        latencies.append(elapsed_ms)

        confidence_difference = abs(
            result["confidence"]
            - reference_result["confidence"]
        )

        maximum_confidence_difference = max(
            maximum_confidence_difference,
            confidence_difference
        )

        if (
            result["prediction"]
            == reference_result["prediction"]

            and confidence_difference
            <= CONFIDENCE_TOLERANCE
        ):

            consistent_predictions += 1


        # Record progress every 10 predictions

        if (index + 1) % 10 == 0:

            memory = get_memory_snapshot()

            memory_samples.append({
                "completed_requests": index + 1,
                **memory
            })

            print(
                f"Completed {index + 1}/"
                f"{BENCHMARK_RUNS} | "
                f"Latest latency: {elapsed_ms:.2f} ms | "
                f"RAM: {memory['process_rss_mib']} MiB"
            )

    total_duration = (
        time.perf_counter() - benchmark_start
    )

    after_benchmark = get_memory_snapshot()


    # --------------------------------------
    # STAGE 4: STATISTICAL ANALYSIS
    # --------------------------------------

    mean_latency = statistics.mean(latencies)

    median_latency = statistics.median(latencies)

    standard_deviation = statistics.stdev(
        latencies
    )

    p95_latency = calculate_percentile(
        latencies, 95
    )

    p99_latency = calculate_percentile(
        latencies, 99
    )

    throughput = (
        BENCHMARK_RUNS / total_duration
    )

    memory_change = (
        after_benchmark["process_rss_mib"]
        - before_benchmark["process_rss_mib"]
    )


    # --------------------------------------
    # STAGE 5: GENERATE REPORT
    # --------------------------------------

    report = {

        "application": APP_NAME,

        "version": APP_VERSION,

        "timestamp_utc": (
            datetime.now(timezone.utc).isoformat()
        ),

        "model": {
            "repository": MODEL_ID,
            "revision": MODEL_REVISION,
            "device": DEVICE
        },

        "benchmark_configuration": {
            "warmup_runs": WARMUP_RUNS,

            "measured_runs": BENCHMARK_RUNS,

            "offline_mode": (
                os.environ.get("HF_HUB_OFFLINE")
                == "1"
            ),

            "pytorch_cpu_threads": (
                torch.get_num_threads()
            ),

            "pytorch_interop_threads": (
                torch.get_num_interop_threads()
            ),

            "concurrent_requests": 1,

            "percentile_method": "nearest_rank",

            "timed_function": "predict_news_safe"
        },

        "article": {
            "text": ARTICLE,

            "word_count": (
                reference_result["word_count"]
            ),

            "original_tokens": (
                reference_result["original_token_count"]
            ),

            "processed_tokens": (
                reference_result["processed_token_count"]
            ),

            "truncated": (
                reference_result["truncated"]
            )
        },

        "latency_ms": {

            "minimum": round(min(latencies), 4),

            "maximum": round(max(latencies), 4),

            "mean": round(mean_latency, 4),

            "median_p50": round(median_latency, 4),

            "p95": round(p95_latency, 4),

            "p99": round(p99_latency, 4),

            "standard_deviation": round(
                standard_deviation, 4
            )
        },

        "throughput": {

            "total_duration_seconds": round(
                total_duration, 4
            ),

            "predictions_per_second": round(
                throughput, 4
            )
        },

        "consistency": {

            "reference_prediction": (
                reference_result["prediction"]
            ),

            "reference_confidence": (
                reference_result["confidence"]
            ),

            "consistent_predictions": (
                consistent_predictions
            ),

            "total_predictions": BENCHMARK_RUNS,

            "consistency_percent": round(
                consistent_predictions
                / BENCHMARK_RUNS * 100,
                2
            ),

            "maximum_confidence_difference": (
                maximum_confidence_difference
            ),

            "confidence_tolerance": (
                CONFIDENCE_TOLERANCE
            )
        },

        "memory": {

            "before_benchmark": before_benchmark,

            "after_benchmark": after_benchmark,

            "rss_change_mib": round(
                memory_change, 2
            ),

            "samples": memory_samples
        },

        "raw_measurements": {

            "warmup_latencies_ms": [
                round(value, 4)
                for value in warmup_latencies
            ],

            "prediction_latencies_ms": [
                round(value, 4)
                for value in latencies
            ]
        }
    }


    # --------------------------------------
    # STAGE 6: SAVE REPORT
    # --------------------------------------

    report_path = (
        PROJECT_ROOT
        / "results"
        / "phase4_inference_latency_benchmark.json"
    )

    report_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with report_path.open(
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(report, file, indent=4)


    # --------------------------------------
    # FINAL SUMMARY
    # --------------------------------------

    print("\n" + "=" * 60)
    print("INFERENCE BENCHMARK SUMMARY")
    print("=" * 60)

    print(json.dumps(report, indent=4))

    print("=" * 60)
    print("Report saved:", report_path)
    print("INFERENCE LATENCY BENCHMARK COMPLETED")
    print("=" * 60)


if __name__ == "__main__":

    run_benchmark()