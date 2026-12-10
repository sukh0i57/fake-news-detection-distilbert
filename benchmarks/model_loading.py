import json
import time
import os
from datetime import datetime, timezone

import psutil


# ==========================================
# PROCESS MONITORING
# ==========================================

PROCESS = psutil.Process(os.getpid())

MIN_AVAILABLE_GIB = 2.0


def bytes_to_mib(value):

    return round(value / (1024 ** 2), 2)


def get_memory_snapshot():

    process_memory = PROCESS.memory_info()

    system_memory = psutil.virtual_memory()

    peak_working_set = getattr(
        process_memory,
        "peak_wset",
        None
    )

    return {
        "process_rss_mib": bytes_to_mib(
            process_memory.rss
        ),

        "process_vms_mib": bytes_to_mib(
            process_memory.vms
        ),

        "peak_working_set_mib": (
            bytes_to_mib(peak_working_set)
            if peak_working_set is not None
            else None
        ),

        "system_available_mib": bytes_to_mib(
            system_memory.available
        ),

        "system_memory_percent": (
            system_memory.percent
        )
    }


# ==========================================
# BENCHMARK EXECUTION
# ==========================================

def run_benchmark():

    print("=" * 60)
    print("NEWSLENS MODEL LOADING BENCHMARK")
    print("=" * 60)

    # --------------------------------------
    # STAGE 1: INITIAL MEMORY
    # --------------------------------------

    initial_memory = get_memory_snapshot()

    print(
        "Initial process memory:",
        initial_memory["process_rss_mib"],
        "MiB"
    )

    if (
        initial_memory["system_available_mib"]
        < MIN_AVAILABLE_GIB * 1024
    ):

        raise RuntimeError(
            "Insufficient available RAM for "
            "controlled benchmarking."
        )


    # --------------------------------------
    # STAGE 2: IMPORT APPLICATION MODULES
    # --------------------------------------

    print("\nImporting application modules...")

    import_start = time.perf_counter()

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

    import_end = time.perf_counter()

    import_time = import_end - import_start

    after_import_memory = get_memory_snapshot()

    print(
        f"Import time: {import_time:.4f} seconds"
    )

    print(
        "Memory after imports:",
        after_import_memory["process_rss_mib"],
        "MiB"
    )


    # --------------------------------------
    # STAGE 3: LOAD MODEL
    # --------------------------------------

    if (
        after_import_memory["system_available_mib"]
        < MIN_AVAILABLE_GIB * 1024
    ):

        raise RuntimeError(
            "Available RAM dropped below the "
            "benchmark threshold after imports."
        )

    print("\nLoading model...")

    loading_start = time.perf_counter()

    tokenizer, model, device = load_model()

    loading_end = time.perf_counter()

    loading_time = loading_end - loading_start

    after_loading_memory = get_memory_snapshot()

    print(
        f"Model loading time: "
        f"{loading_time:.4f} seconds"
    )

    print(
        "Memory after loading:",
        after_loading_memory["process_rss_mib"],
        "MiB"
    )


    # --------------------------------------
    # STAGE 4: FIRST PREDICTION
    # --------------------------------------

    article = (
        "The government announced a new education "
        "policy following discussions with several "
        "education experts on Monday."
    )

    print("\nExecuting first prediction...")

    prediction_start = time.perf_counter()

    result = predict_news_safe(article)

    prediction_end = time.perf_counter()

    first_prediction_time = (
        prediction_end - prediction_start
    )

    after_prediction_memory = get_memory_snapshot()

    print(
        f"First prediction time: "
        f"{first_prediction_time:.4f} seconds"
    )

    print(
        "Memory after prediction:",
        after_prediction_memory["process_rss_mib"],
        "MiB"
    )


    # --------------------------------------
    # STAGE 5: CACHE PERFORMANCE
    # --------------------------------------

    print("\nTesting in-memory model cache...")

    cache_start = time.perf_counter()

    cached_tokenizer, cached_model, cached_device = (
        load_model()
    )

    cache_end = time.perf_counter()

    cache_time = cache_end - cache_start

    same_tokenizer = tokenizer is cached_tokenizer

    same_model = model is cached_model

    cache_info = load_model.cache_info()

    print(
        f"Cached retrieval time: "
        f"{cache_time:.8f} seconds"
    )

    print("Same tokenizer:", same_tokenizer)

    print("Same model:", same_model)


    # --------------------------------------
    # STAGE 6: MEMORY DIFFERENCES
    # --------------------------------------

    import_memory_increase = (
        after_import_memory["process_rss_mib"]
        - initial_memory["process_rss_mib"]
    )

    model_memory_increase = (
        after_loading_memory["process_rss_mib"]
        - after_import_memory["process_rss_mib"]
    )

    prediction_memory_increase = (
        after_prediction_memory["process_rss_mib"]
        - after_loading_memory["process_rss_mib"]
    )

    total_memory_increase = (
        after_prediction_memory["process_rss_mib"]
        - initial_memory["process_rss_mib"]
    )


    # --------------------------------------
    # STAGE 7: BUILD REPORT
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

        "timing_seconds": {
            "module_import": round(import_time, 6),

            "model_loading": round(loading_time, 6),

            "first_prediction": round(
                first_prediction_time, 6
            ),

            "cached_model_retrieval": round(
                cache_time, 9
            )
        },

        "memory_snapshots": {
            "initial": initial_memory,

            "after_imports": after_import_memory,

            "after_model_loading": (
                after_loading_memory
            ),

            "after_first_prediction": (
                after_prediction_memory
            )
        },

        "memory_increase_mib": {
            "module_imports": round(
                import_memory_increase, 2
            ),

            "model_loading": round(
                model_memory_increase, 2
            ),

            "first_prediction": round(
                prediction_memory_increase, 2
            ),

            "total": round(
                total_memory_increase, 2
            )
        },

        "cache_verification": {
            "same_tokenizer": same_tokenizer,

            "same_model": same_model,

            "hits": cache_info.hits,

            "misses": cache_info.misses,

            "current_size": cache_info.currsize
        },

        "prediction": result,

        "benchmark_conditions": {
            "model_download_excluded": True,

            "local_model_cache_expected": True,

            "offline_mode": (
                os.environ.get("HF_HUB_OFFLINE")
                == "1"
            ),

            "fresh_python_process": True,

            "minimum_available_gib": (
                MIN_AVAILABLE_GIB
            )
        }
    }


    # --------------------------------------
    # STAGE 8: SAVE REPORT
    # --------------------------------------

    report_path = (
        PROJECT_ROOT
        / "results"
        / "phase4_model_loading_benchmark.json"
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
    print("BENCHMARK SUMMARY")
    print("=" * 60)

    print(json.dumps(report, indent=4))

    print("=" * 60)

    print("Report saved:", report_path)

    print("MODEL LOADING BENCHMARK COMPLETED")

    print("=" * 60)


if __name__ == "__main__":

    run_benchmark()