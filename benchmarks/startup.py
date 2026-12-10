import json
import os
import sys
import time
import statistics
import subprocess

from datetime import datetime, timezone
from pathlib import Path
from urllib.request import urlopen

import psutil


PROJECT_ROOT = Path(__file__).resolve().parent.parent

APP_URL = "http://127.0.0.1:7860"

STARTUP_RUNS = 3

STARTUP_TIMEOUT = 120

ARTICLE = (
    "The government announced a new education "
    "policy following discussions with several "
    "education experts on Monday."
)


def server_ready():

    try:

        with urlopen(APP_URL, timeout=1) as response:

            return response.status == 200

    except Exception:

        return False


def wait_for_server(process):

    start = time.perf_counter()

    while time.perf_counter() - start < STARTUP_TIMEOUT:

        if process.poll() is not None:

            raise RuntimeError(
                "Application terminated during startup."
            )

        if server_ready():

            return time.perf_counter() - start

        time.sleep(0.1)

    raise TimeoutError(
        "Application startup exceeded timeout."
    )


def get_memory(process):

    root = psutil.Process(process.pid)

    processes = [
        root,
        *root.children(recursive=True)
    ]

    total_rss = 0

    print("\nProcess tree memory:")

    for child in processes:

        try:

            rss = child.memory_info().rss

            total_rss += rss

            print(
                f"PID: {child.pid} | "
                f"Name: {child.name()} | "
                f"RSS: {rss / 1024**2:.2f} MiB"
            )

        except (
            psutil.NoSuchProcess,
            psutil.AccessDenied
        ) as error:

            print(
                f"Could not inspect PID "
                f"{child.pid}: {error}"
            )

            raise

    total_mib = round(
        total_rss / 1024**2,
        2
    )

    print(
        f"Total process tree RSS: "
        f"{total_mib:.2f} MiB"
    )

    return total_mib


def stop_server(process):

    if process.poll() is None:

        process.terminate()

        try:

            process.wait(timeout=10)

        except subprocess.TimeoutExpired:

            process.kill()

            process.wait(timeout=10)

    return process.poll() is not None


def run_benchmark():

    print("=" * 60)
    print("NEWSLENS APPLICATION STARTUP BENCHMARK")
    print("=" * 60)

    if server_ready():

        raise RuntimeError(
            "Stop the existing NewsLens server first."
        )

    from gradio_client import Client

    environment = os.environ.copy()

    environment["HF_HUB_OFFLINE"] = "1"

    environment["TRANSFORMERS_OFFLINE"] = "1"

    environment["GRADIO_ANALYTICS_ENABLED"] = "False"

    results = []

    for index in range(STARTUP_RUNS):

        print(f"\nStartup run {index + 1}/{STARTUP_RUNS}")

        available = psutil.virtual_memory().available / 1024**3

        if available < 2:

            raise RuntimeError(
                "Insufficient available RAM."
            )

        log_path = (
            PROJECT_ROOT
            / "results"
            / f"startup_run_{index + 1}.log"
        )

        with log_path.open("w", encoding="utf-8") as log:

            start = time.perf_counter()

            process = subprocess.Popen(
                [sys.executable, "app.py"],
                cwd=PROJECT_ROOT,
                env=environment,
                stdout=log,
                stderr=subprocess.STDOUT
            )

            try:

                wait_for_server(process)

                startup_seconds = (
                    time.perf_counter() - start
                )

                startup_memory = get_memory(process)

                print(
                    f"Startup: {startup_seconds:.3f} s"
                )

                client = Client(
                    APP_URL,
                    verbose=False
                )

                start = time.perf_counter()

                first_result = client.predict(
                    "",
                    ARTICLE,
                    api_name="/analyse_article_final"
                )

                first_request_ms = (
                    time.perf_counter() - start
                ) * 1000

                start = time.perf_counter()

                warm_result = client.predict(
                    "",
                    ARTICLE,
                    api_name="/analyse_article_final"
                )

                warm_request_ms = (
                    time.perf_counter() - start
                ) * 1000

                final_memory = get_memory(process)

                record = {

                    "run": index + 1,

                    "startup_seconds": round(
                        startup_seconds, 4
                    ),

                    "first_request_ms": round(
                        first_request_ms, 4
                    ),

                    "warm_request_ms": round(
                        warm_request_ms, 4
                    ),

                    "startup_rss_mib": startup_memory,

                    "after_prediction_rss_mib": (
                        final_memory
                    ),

                    "prediction_consistent": (
                        first_result == warm_result
                    ),

                    "prediction_valid": (
                        "Model prediction: REAL"
                        in str(first_result[0])
                    )
                }

                print(json.dumps(record, indent=4))

            finally:

                shutdown_success = stop_server(process)

            record["shutdown_success"] = shutdown_success

            results.append(record)

        time.sleep(2)

    report = {

        "application": "NewsLens",

        "version": "1.0.0",

        "timestamp_utc": (
            datetime.now(timezone.utc).isoformat()
        ),

        "configuration": {

            "startup_runs": STARTUP_RUNS,

            "startup_timeout_seconds": STARTUP_TIMEOUT,

            "offline_mode": True,

            "device": "cpu"
        },

        "summary": {

            "mean_startup_seconds": round(
                statistics.mean(
                    r["startup_seconds"]
                    for r in results
                ), 4
            ),

            "mean_first_request_ms": round(
                statistics.mean(
                    r["first_request_ms"]
                    for r in results
                ), 4
            ),

            "mean_warm_request_ms": round(
                statistics.mean(
                    r["warm_request_ms"]
                    for r in results
                ), 4
            ),

            "mean_startup_rss_mib": round(
                statistics.mean(
                    r["startup_rss_mib"]
                    for r in results
                ), 2
            ),

            "mean_loaded_rss_mib": round(
                statistics.mean(
                    r["after_prediction_rss_mib"]
                    for r in results
                ), 2
            ),

            "benchmark_passed": all(
                r["prediction_consistent"]
                and r["prediction_valid"]
                and r["shutdown_success"]
                for r in results
            )
        },

        "runs": results
    }

    report_path = (
        PROJECT_ROOT
        / "results"
        / "phase4_startup_benchmark.json"
    )

    with report_path.open("w", encoding="utf-8") as file:

        json.dump(report, file, indent=4)

    print("\n" + "=" * 60)
    print("STARTUP BENCHMARK SUMMARY")
    print("=" * 60)

    print(json.dumps(report, indent=4))

    print("\nReport saved:", report_path)


if __name__ == "__main__":

    run_benchmark()