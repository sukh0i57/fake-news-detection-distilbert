import json
import math
import os
import time
import statistics
import random

from datetime import datetime, timezone

import psutil


# ==========================================
# BENCHMARK CONFIGURATION
# ==========================================

TARGET_LENGTHS = [
    32, 64, 128, 256, 512, 1024, 2048
]

WARMUP_RUNS = 3

MEASURED_RUNS = 20

MIN_AVAILABLE_GIB = 2.0

RANDOM_SEED = 42

PROCESS = psutil.Process(os.getpid())

BASE_TEXT = (
    "The government announced a new education "
    "policy following discussions with several "
    "education experts on Monday. "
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

    available = (
        psutil.virtual_memory().available
        / 1024**3
    )

    if available < MIN_AVAILABLE_GIB:

        raise RuntimeError(
            f"Available RAM: {available:.2f} GiB. "
            "Insufficient memory for benchmarking."
        )


# ==========================================
# GENERATE CONTROLLED ARTICLE LENGTH
# ==========================================

def generate_article(tokenizer, target_tokens):

    special_tokens = (
        tokenizer.num_special_tokens_to_add(
            pair=False
        )
    )

    required_tokens = (
        target_tokens - special_tokens
    )

    source_text = BASE_TEXT * target_tokens

    token_ids = tokenizer(
        source_text,
        add_special_tokens=False,
        truncation=False,
        verbose=False
    )["input_ids"]

    selected_tokens = token_ids[:required_tokens]

    article = tokenizer.decode(
        selected_tokens,
        skip_special_tokens=True
    )

    actual_tokens = len(
        tokenizer(
            article,
            truncation=False,
            verbose=False
        )["input_ids"]
    )

    return article, actual_tokens


# ==========================================
# PERCENTILE CALCULATION
# ==========================================

def percentile(values, percentage):

    ordered = sorted(values)

    index = math.ceil(
        percentage / 100 * len(ordered)
    ) - 1

    return ordered[index]


# ==========================================
# MAIN BENCHMARK
# ==========================================

def run_benchmark():

    print("=" * 60)
    print("NEWSLENS INPUT LENGTH BENCHMARK")
    print("=" * 60)

    check_available_memory()

    from src.config import (
        PROJECT_ROOT,
        APP_NAME,
        APP_VERSION,
        MODEL_ID,
        MODEL_REVISION,
        DEVICE,
        MAX_LENGTH
    )

    from src.model_loader import load_model

    from src.predict import predict_news_safe

    import torch

    check_available_memory()

    tokenizer, model, device = load_model()

    initial_memory = get_memory_snapshot()

    results = []

    # Randomize the group order to reduce
    # systematic ordering effects.

    execution_order = TARGET_LENGTHS.copy()

    random.Random(RANDOM_SEED).shuffle(
        execution_order
    )

    print(
        "\nExecution order:",
        execution_order
    )


    # ======================================
    # TEST EACH ARTICLE LENGTH
    # ======================================

    for target_length in execution_order:

        print("\n" + "-" * 60)

        print(
            f"Target length: {target_length} tokens"
        )

        article, actual_tokens = generate_article(
            tokenizer,
            target_length
        )

        print(
            f"Actual length: {actual_tokens} tokens"
        )


        # ----------------------------------
        # WARM-UP
        # ----------------------------------

        for _ in range(WARMUP_RUNS):

            reference = predict_news_safe(
                article
            )


        # ----------------------------------
        # VERIFY TOKEN TENSOR
        # ----------------------------------

        encoded = tokenizer(
            article,
            truncation=True,
            padding="max_length",
            max_length=MAX_LENGTH,
            return_tensors="pt"
        )

        tensor_length = (
            encoded["input_ids"].shape[1]
        )

        assert tensor_length == MAX_LENGTH

        assert (
            reference["original_token_count"]
            == actual_tokens
        )

        assert (
            reference["processed_token_count"]
            == min(actual_tokens, MAX_LENGTH)
        )

        assert (
            reference["truncated"]
            == (actual_tokens > MAX_LENGTH)
        )


        # ----------------------------------
        # MEASURE PREDICTION LATENCY
        # ----------------------------------

        before_memory = get_memory_snapshot()

        latencies = []

        consistent_predictions = 0

        for _ in range(MEASURED_RUNS):

            start = time.perf_counter()

            result = predict_news_safe(article)

            elapsed_ms = (
                time.perf_counter() - start
            ) * 1000

            latencies.append(elapsed_ms)

            if (
                result["prediction"]
                == reference["prediction"]

                and abs(
                    result["confidence"]
                    - reference["confidence"]
                ) <= 1e-6
            ):

                consistent_predictions += 1

        after_memory = get_memory_snapshot()


        # ----------------------------------
        # BUILD LENGTH-SPECIFIC RESULT
        # ----------------------------------

        record = {

            "target_tokens": target_length,

            "actual_tokens": actual_tokens,

            "word_count": reference["word_count"],

            "character_count": len(article),

            "processed_tokens": (
                reference["processed_token_count"]
            ),

            "tensor_length": tensor_length,

            "padding_tokens": (
                tensor_length
                - reference["processed_token_count"]
            ),

            "truncated": reference["truncated"],

            "prediction": reference["prediction"],

            "confidence": reference["confidence"],

            "consistent_predictions": (
                consistent_predictions
            ),

            "measured_runs": MEASURED_RUNS,

            "latency_ms": {

                "minimum": round(
                    min(latencies), 4
                ),

                "maximum": round(
                    max(latencies), 4
                ),

                "mean": round(
                    statistics.mean(latencies), 4
                ),

                "median": round(
                    statistics.median(latencies), 4
                ),

                "p95": round(
                    percentile(latencies, 95), 4
                ),

                "standard_deviation": round(
                    statistics.stdev(latencies), 4
                )
            },

            "memory": {

                "before": before_memory,

                "after": after_memory,

                "rss_change_mib": round(
                    after_memory["process_rss_mib"]
                    - before_memory["process_rss_mib"],
                    2
                )
            },

            "raw_latencies_ms": [
                round(value, 4)
                for value in latencies
            ]
        }

        results.append(record)

        print(
            "Processed tokens:",
            record["processed_tokens"]
        )

        print(
            "Tensor length:",
            tensor_length
        )

        print(
            "Padding tokens:",
            record["padding_tokens"]
        )

        print(
            "Truncated:",
            record["truncated"]
        )

        print(
            f"Mean latency: "
            f"{record['latency_ms']['mean']:.2f} ms"
        )

        print(
            f"P95 latency: "
            f"{record['latency_ms']['p95']:.2f} ms"
        )

        print(
            f"Consistency: "
            f"{consistent_predictions}/{MEASURED_RUNS}"
        )

        print(
            "Process RAM:",
            after_memory["process_rss_mib"],
            "MiB"
        )


    # ======================================
    # SORT RESULTS BY INPUT LENGTH
    # ======================================

    results.sort(
        key=lambda item: item["target_tokens"]
    )

    final_memory = get_memory_snapshot()

    total_predictions = (
        len(TARGET_LENGTHS) * MEASURED_RUNS
    )

    total_consistent = sum(
        item["consistent_predictions"]
        for item in results
    )


    # ======================================
    # GENERATE FINAL REPORT
    # ======================================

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

        "configuration": {

            "target_lengths": TARGET_LENGTHS,

            "execution_order": execution_order,

            "random_seed": RANDOM_SEED,

            "warmup_runs_per_length": WARMUP_RUNS,

            "measured_runs_per_length": MEASURED_RUNS,

            "maximum_model_length": MAX_LENGTH,

            "padding_strategy": "max_length",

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

            "timed_function": "predict_news_safe",

            "percentile_method": "nearest_rank"
        },

        "summary": {

            "total_measured_predictions": (
                total_predictions
            ),

            "total_consistent_predictions": (
                total_consistent
            ),

            "consistency_percent": round(
                total_consistent
                / total_predictions * 100,
                2
            ),

            "initial_memory": initial_memory,

            "final_memory": final_memory,

            "rss_change_mib": round(
                final_memory["process_rss_mib"]
                - initial_memory["process_rss_mib"],
                2
            )
        },

        "results": results
    }


    # ======================================
    # SAVE REPORT
    # ======================================

    report_path = (
        PROJECT_ROOT
        / "results"
        / "phase4_input_length_benchmark.json"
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


    # ======================================
    # PRINT SUMMARY TABLE
    # ======================================

    print("\n" + "=" * 75)
    print("INPUT LENGTH BENCHMARK SUMMARY")
    print("=" * 75)

    print(
        f"{'Target':>8}"
        f"{'Actual':>8}"
        f"{'Used':>8}"
        f"{'Padding':>10}"
        f"{'Mean ms':>12}"
        f"{'P95 ms':>12}"
        f"{'Truncated':>12}"
    )

    for item in results:

        print(
            f"{item['target_tokens']:>8}"
            f"{item['actual_tokens']:>8}"
            f"{item['processed_tokens']:>8}"
            f"{item['padding_tokens']:>10}"
            f"{item['latency_ms']['mean']:>12.2f}"
            f"{item['latency_ms']['p95']:>12.2f}"
            f"{str(item['truncated']):>12}"
        )

    print("\nTotal predictions:", total_predictions)

    print("Consistent predictions:", total_consistent)

    print("Report saved:", report_path)

    print("INPUT LENGTH BENCHMARK COMPLETED")


if __name__ == "__main__":

    run_benchmark()