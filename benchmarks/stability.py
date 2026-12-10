import json
import math
import os
import random
import time
import statistics

from datetime import datetime, timezone

import psutil


# ==========================================
# BENCHMARK CONFIGURATION
# ==========================================

RANDOM_SEED = 42

WARMUP_RUNS = 5

MIN_AVAILABLE_GIB = 2.0

PROCESS = psutil.Process(os.getpid())


ARTICLES = [
    (
        "The government announced a new education "
        "policy following discussions with several "
        "education experts on Monday."
    ),

    (
        "Researchers published a scientific study "
        "examining the effects of air pollution "
        "on public health in major cities."
    ),

    (
        "The company announced plans to expand its "
        "manufacturing facilities and recruit "
        "additional employees next year."
    ),

    (
        "Local authorities issued a weather advisory "
        "following reports of heavy rainfall "
        "across several districts."
    ),

    (
        "The university introduced a new scholarship "
        "programme to support students from "
        "economically disadvantaged backgrounds."
    ),

    (
        "An online report claimed that scientists "
        "had discovered a substance capable of "
        "making humans completely invisible."
    )
]


# ==========================================
# MEMORY MONITORING
# ==========================================

def memory_snapshot():

    memory = PROCESS.memory_info()

    system = psutil.virtual_memory()

    return {
        "rss_mib": round(
            memory.rss / 1024**2, 2
        ),

        "peak_working_set_mib": round(
            getattr(memory, "peak_wset", memory.rss)
            / 1024**2, 2
        ),

        "available_system_mib": round(
            system.available / 1024**2, 2
        ),

        "system_memory_percent": system.percent
    }


def check_memory():

    available = (
        psutil.virtual_memory().available
        / 1024**3
    )

    if available < MIN_AVAILABLE_GIB:

        raise RuntimeError(
            f"Insufficient available RAM: "
            f"{available:.2f} GiB"
        )


# ==========================================
# GENERATE TEST REQUESTS
# ==========================================

def generate_requests():

    requests = []

    def add_request(
        category,
        headline,
        article,
        expected_valid
    ):

        requests.append({
            "category": category,
            "headline": headline,
            "article": article,
            "expected_valid": expected_valid
        })


    # 30 standard articles

    for index in range(30):

        add_request(
            "standard",
            "",
            ARTICLES[index % len(ARTICLES)],
            True
        )


    # 20 long articles

    for index in range(20):

        article = (
            ARTICLES[index % len(ARTICLES)] + " "
        ) * (30 + index)

        add_request(
            "long",
            "",
            article,
            True
        )


    # 15 articles with headlines

    for index in range(15):

        add_request(
            "headline",
            "Latest News Report",
            ARTICLES[index % len(ARTICLES)],
            True
        )


    # 15 HTML articles

    for index in range(15):

        article = (
            "<article><p>"
            + ARTICLES[index % len(ARTICLES)]
            + "</p></article>"
        )

        add_request(
            "html",
            "",
            article,
            True
        )


    # 20 invalid requests

    for _ in range(5):

        add_request(
            "empty", "", "", False
        )

        add_request(
            "short", "", "Breaking news", False
        )

        add_request(
            "numeric", "", "1234567890", False
        )

        add_request(
            "non_english",
            "",
            "यह एक समाचार लेख है जिसमें "
            "महत्वपूर्ण जानकारी दी गई है।",
            False
        )


    # Randomize request execution order

    random.Random(RANDOM_SEED).shuffle(
        requests
    )

    assert len(requests) == 100

    return requests


# ==========================================
# LATENCY STATISTICS
# ==========================================

def latency_statistics(values):

    if not values:
        return None

    ordered = sorted(values)

    p95_index = math.ceil(
        0.95 * len(ordered)
    ) - 1

    return {
        "count": len(values),

        "minimum_ms": round(
            min(values), 4
        ),

        "maximum_ms": round(
            max(values), 4
        ),

        "mean_ms": round(
            statistics.mean(values), 4
        ),

        "median_ms": round(
            statistics.median(values), 4
        ),

        "p95_ms": round(
            ordered[p95_index], 4
        )
    }


# ==========================================
# VALIDATE CONTROLLER RESPONSE
# ==========================================

def validate_response(request, response):

    summary, probabilities, stats, warnings = (
        response
    )

    expected_valid = request["expected_valid"]

    if not expected_valid:

        return (
            probabilities is None
            and summary == "## Input rejected"
            and stats == {}
            and bool(warnings)
        )


    if not isinstance(probabilities, dict):
        return False

    if set(probabilities) != {"REAL", "FAKE"}:
        return False

    if not all(
        0 <= value <= 1
        for value in probabilities.values()
    ):
        return False

    if abs(
        sum(probabilities.values()) - 1
    ) > 1e-6:
        return False

    if "Model prediction" not in summary:
        return False

    if not isinstance(stats, dict):
        return False

    if not (
        0 < stats.get("Processed tokens", 0) <= 256
    ):
        return False

    if "not independent fact-checking" not in warnings:
        return False


    # Category-specific validation

    if request["category"] == "long":

        if not stats.get("Truncated", False):
            return False

        if "Only the first portion" not in warnings:
            return False


    if request["category"] == "html":

        if "HTML markup was removed." not in warnings:
            return False


    return True


# ==========================================
# MAIN BENCHMARK
# ==========================================

def run_benchmark():

    print("=" * 60)
    print("NEWSLENS STABILITY BENCHMARK")
    print("=" * 60)

    check_memory()

    from src.config import (
        PROJECT_ROOT,
        APP_NAME,
        APP_VERSION,
        MODEL_ID,
        MODEL_REVISION,
        DEVICE
    )

    from src.model_loader import load_model

    from src.controller import analyse_article

    import torch

    check_memory()

    print("\nLoading model...")

    load_model()


    # --------------------------------------
    # WARM-UP
    # --------------------------------------

    print("\nExecuting warm-up requests...")

    for _ in range(WARMUP_RUNS):

        analyse_article("", ARTICLES[0])


    initial_memory = memory_snapshot()

    cache_before = load_model.cache_info()

    requests = generate_requests()

    records = []

    memory_samples = [{
        "completed_requests": 0,
        **initial_memory
    }]

    unexpected_errors = []

    passed_requests = 0

    accepted_requests = 0

    rejected_requests = 0

    valid_latencies = []

    invalid_latencies = []

    category_results = {}

    completed = True


    # ======================================
    # EXECUTE REQUESTS
    # ======================================

    benchmark_start = time.perf_counter()

    for index, request in enumerate(
        requests, start=1
    ):

        category = request["category"]

        if category not in category_results:

            category_results[category] = {
                "total": 0,
                "passed": 0,
                "failed": 0
            }

        category_results[category]["total"] += 1

        start = time.perf_counter()

        try:

            response = analyse_article(
                request["headline"],
                request["article"]
            )

            elapsed_ms = (
                time.perf_counter() - start
            ) * 1000

            passed = validate_response(
                request, response
            )

            accepted = response[1] is not None

            if accepted:

                accepted_requests += 1

            else:

                rejected_requests += 1


            if request["expected_valid"]:

                valid_latencies.append(
                    elapsed_ms
                )

            else:

                invalid_latencies.append(
                    elapsed_ms
                )


            records.append({
                "request_id": index,

                "category": category,

                "expected_valid": (
                    request["expected_valid"]
                ),

                "accepted": accepted,

                "passed": passed,

                "latency_ms": round(
                    elapsed_ms, 4
                ),

                "article_characters": len(
                    request["article"]
                )
            })


        except Exception as error:

            passed = False

            unexpected_errors.append({
                "request_id": index,

                "category": category,

                "error_type": type(error).__name__,

                "message": str(error)
            })

            records.append({
                "request_id": index,

                "category": category,

                "passed": False,

                "exception": type(error).__name__
            })


        if passed:

            passed_requests += 1

            category_results[category]["passed"] += 1

        else:

            category_results[category]["failed"] += 1


        # ----------------------------------
        # MONITOR MEMORY EVERY 10 REQUESTS
        # ----------------------------------

        if index % 10 == 0:

            memory = memory_snapshot()

            memory_samples.append({
                "completed_requests": index,
                **memory
            })

            print(
                f"Completed {index}/100 | "
                f"Passed: {passed_requests} | "
                f"RSS: {memory['rss_mib']} MiB"
            )

            # Emergency memory guard

            if memory["available_system_mib"] < 512:

                print(
                    "Benchmark stopped due to "
                    "critical memory pressure."
                )

                completed = False

                break


    total_duration = (
        time.perf_counter() - benchmark_start
    )

    final_memory = memory_snapshot()

    cache_after = load_model.cache_info()

    attempted_requests = len(records)

    failed_requests = (
        attempted_requests - passed_requests
    )

    rss_change = (
        final_memory["rss_mib"]
        - initial_memory["rss_mib"]
    )

    cache_hits = (
        cache_after.hits - cache_before.hits
    )

    cache_misses = (
        cache_after.misses - cache_before.misses
    )


    # ======================================
    # GENERATE REPORT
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

            "planned_requests": 100,

            "warmup_runs": WARMUP_RUNS,

            "random_seed": RANDOM_SEED,

            "concurrent_requests": 1,

            "timed_function": "analyse_article",

            "offline_mode": (
                os.environ.get("HF_HUB_OFFLINE")
                == "1"
            ),

            "pytorch_cpu_threads": (
                torch.get_num_threads()
            ),

            "pytorch_interop_threads": (
                torch.get_num_interop_threads()
            )
        },

        "summary": {

            "completed": completed,

            "attempted_requests": attempted_requests,

            "passed_requests": passed_requests,

            "failed_requests": failed_requests,

            "accepted_requests": accepted_requests,

            "rejected_requests": rejected_requests,

            "unexpected_errors": len(
                unexpected_errors
            ),

            "success_rate_percent": round(
                passed_requests
                / attempted_requests * 100,
                2
            ),

            "total_duration_seconds": round(
                total_duration, 4
            ),

            "requests_per_second": round(
                attempted_requests
                / total_duration, 4
            ),

            "benchmark_passed": (
                completed
                and attempted_requests == 100
                and passed_requests == 100
                and accepted_requests == 80
                and rejected_requests == 20
                and len(unexpected_errors) == 0
                and cache_hits == 80
                and cache_misses == 0
            )
        },

        "category_results": category_results,

        "latency": {

            "expected_valid_requests": (
                latency_statistics(valid_latencies)
            ),

            "expected_invalid_requests": (
                latency_statistics(invalid_latencies)
            )
        },

        "memory": {

            "initial": initial_memory,

            "final": final_memory,

            "rss_change_mib": round(
                rss_change, 2
            ),

            "samples": memory_samples
        },

        "cache": {

            "hits_during_benchmark": cache_hits,

            "misses_during_benchmark": cache_misses,

            "current_size": cache_after.currsize
        },

        "unexpected_errors": unexpected_errors,

        "request_records": records
    }


    # ======================================
    # SAVE REPORT
    # ======================================

    report_path = (
        PROJECT_ROOT
        / "results"
        / "phase4_stability_benchmark.json"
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
    # PRINT FINAL SUMMARY
    # ======================================

    print("\n" + "=" * 60)
    print("STABILITY BENCHMARK SUMMARY")
    print("=" * 60)

    print(
        json.dumps(
            report["summary"],
            indent=4
        )
    )

    print("\nCategory results:")

    print(
        json.dumps(
            category_results,
            indent=4
        )
    )

    print("\nLatency statistics:")

    print(
        json.dumps(
            report["latency"],
            indent=4
        )
    )

    print("\nMemory statistics:")

    print(
        json.dumps(
            report["memory"],
            indent=4
        )
    )

    print("\nCache statistics:")

    print(
        json.dumps(
            report["cache"],
            indent=4
        )
    )

    print("\nUnexpected errors:")

    print(
        json.dumps(
            unexpected_errors,
            indent=4
        )
    )

    print("\nReport saved:", report_path)

    print(
        "Benchmark passed:",
        report["summary"]["benchmark_passed"]
    )

    print("=" * 60)


if __name__ == "__main__":

    run_benchmark()