
import json
import math
import statistics

from pathlib import Path
from datetime import datetime, timezone

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt


# ==========================================================
# 1. CONFIGURATION
# ==========================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

RESULTS_DIR = PROJECT_ROOT / "results"
REPORTS_DIR = PROJECT_ROOT / "reports"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

APP_NAME = "NewsLens"
APP_VERSION = "1.0.0"

MODEL_ID = "sukh0i57/fake-news-distilbert-robust"

MODEL_REVISION = (
    "6626e323e169a390330e29e9033fc97a0f5bf7c8"
)

MODEL_PARAMETERS = 66_955_010
MAX_LENGTH = 256

SOURCE_FILES = {
    "system": "phase4_system_profile.json",
    "loading": "phase4_model_loading_benchmark.json",
    "inference": "phase4_inference_latency_benchmark.json",
    "length": "phase4_input_length_benchmark.json",
    "stability": "phase4_stability_benchmark.json",
    "offline": "phase4_offline_verification.json",
    "startup": "phase4_startup_benchmark.json"
}

GRAPH_FILES = [
    "phase4_inference_latency.png",
    "phase4_input_length.png",
    "phase4_stability_memory.png",
    "phase4_startup_time.png",
    "phase4_api_latency.png",
    "phase4_memory_comparison.png"
]

SUMMARY_PATH = (
    RESULTS_DIR / "phase4_performance_summary.json"
)

REPORT_PATH = (
    REPORTS_DIR / "Phase_4_Performance_Report.md"
)

COLORS = {
    "primary": "#2563EB",
    "secondary": "#14B8A6",
    "accent": "#F59E0B",
    "dark": "#1E293B",
    "muted": "#64748B",
    "grid": "#CBD5E1"
}

LIMITATIONS = [
    "All performance experiments were conducted on a local CPU.",
    "Requests were sequential, not concurrent.",
    "Input length experiments used synthetic repeated text.",
    "The model uses fixed padding to 256 tokens.",
    "Articles exceeding 256 tokens are truncated.",
    "The stability benchmark was short-duration.",
    "Short-term memory stability does not prove absence of memory leaks.",
    "Offline operation requires previously downloaded model files and dependencies.",
    "Application startup measurements exclude browser rendering.",
    "Startup memory represents aggregate process-tree RSS.",
    "Shared memory pages may be counted more than once.",
    "Startup shutdown verification primarily monitors the launched process.",
    "Three startup experiments are insufficient to characterize all startup variability.",
    "Local API performance does not establish public deployment performance.",
    "Functional test success does not establish factual classification accuracy.",
    "External evaluation labels are not independently fact-checked.",
    "Exact checkpoint training provenance remains unresolved."
]


# ==========================================================
# 2. LOAD SOURCE REPORTS
# ==========================================================

def load_reports():

    reports = {}

    print("\nLoading source benchmark reports...\n")

    for name, filename in SOURCE_FILES.items():

        path = RESULTS_DIR / filename

        if not path.is_file():

            raise FileNotFoundError(
                f"Required benchmark report missing: {filename}"
            )

        with path.open(
            "r",
            encoding="utf-8-sig"
        ) as file:

            reports[name] = json.load(file)

        print(f"Loaded: {filename}")

    return reports


# ==========================================================
# 3. VALIDATION HELPERS
# ==========================================================

def require(condition, message):

    if not condition:

        raise ValueError(message)


def validate_numeric_list(values, expected_count, name):

    require(
        isinstance(values, list),
        f"{name} must be a list."
    )

    require(
        len(values) == expected_count,
        f"{name}: expected {expected_count} values, "
        f"received {len(values)}."
    )

    require(
        all(
            isinstance(value, (int, float))
            and not isinstance(value, bool)
            and math.isfinite(value)
            and value >= 0
            for value in values
        ),
        f"{name} contains invalid numerical values."
    )


def percentile_nearest_rank(values, percentile):

    require(
        len(values) > 0,
        "Cannot calculate percentile for an empty list."
    )

    require(
        0 < percentile <= 100,
        "Percentile must be between 0 and 100."
    )

    ordered = sorted(values)

    index = math.ceil(
        percentile / 100 * len(ordered)
    ) - 1

    return ordered[index]


# ==========================================================
# 4. VALIDATE SOURCE REPORTS
# ==========================================================

def validate_reports(reports):

    print("\nValidating benchmark reports...\n")

    # ------------------------------------------------------
    # System profile
    # ------------------------------------------------------

    system = reports["system"]

    require(
        system["execution"]["configured_device"] == "cpu",
        "Unexpected configured execution device."
    )

    require(
        system["memory"]["total_gib"] > 0,
        "Invalid system memory measurement."
    )

    require(
        system["processor"]["logical_cores"] > 0,
        "Invalid processor core count."
    )

    print("PASS: System profile")

    # ------------------------------------------------------
    # Model loading
    # ------------------------------------------------------

    loading = reports["loading"]

    require(
        loading["cache_verification"]["same_model"],
        "Model cache verification failed."
    )

    require(
        loading["cache_verification"]["same_tokenizer"],
        "Tokenizer cache verification failed."
    )

    require(
        loading["timing_seconds"]["model_loading"] > 0,
        "Invalid model loading time."
    )

    print("PASS: Model loading benchmark")

    # ------------------------------------------------------
    # Inference latency
    # ------------------------------------------------------

    inference = reports["inference"]

    latencies = inference[
        "raw_measurements"
    ]["prediction_latencies_ms"]

    expected_runs = inference[
        "benchmark_configuration"
    ]["measured_runs"]

    validate_numeric_list(
        latencies,
        expected_runs,
        "Inference latency measurements"
    )

    require(
        expected_runs == 50,
        "Expected 50 measured inference requests."
    )

    require(
        inference["consistency"]["consistent_predictions"]
        == expected_runs,
        "Inference consistency verification failed."
    )

    require(
        math.isclose(
            statistics.mean(latencies),
            inference["latency_ms"]["mean"],
            abs_tol=0.001
        ),
        "Recorded inference mean does not match raw measurements."
    )

    print("PASS: Inference latency benchmark")

    # ------------------------------------------------------
    # Input length
    # ------------------------------------------------------

    length = reports["length"]

    records = length["results"]

    require(
        len(records) == 7,
        "Expected seven input length groups."
    )

    require(
        length["summary"]["total_measured_predictions"] == 140,
        "Expected 140 measured input length predictions."
    )

    require(
        length["summary"]["total_consistent_predictions"] == 140,
        "Input length consistency verification failed."
    )

    require(
        sorted(record["target_tokens"] for record in records)
        == sorted(length["configuration"]["target_lengths"]),
        "Input length groups do not match configuration."
    )

    for record in records:

        validate_numeric_list(
            record["raw_latencies_ms"],
            record["measured_runs"],
            f"Input length {record['target_tokens']}"
        )

        require(
            record["processed_tokens"]
            == min(record["actual_tokens"], MAX_LENGTH),
            "Unexpected processed token count."
        )

        require(
            record["tensor_length"] == MAX_LENGTH,
            "Unexpected model tensor length."
        )

        require(
            record["truncated"]
            == (record["actual_tokens"] > MAX_LENGTH),
            "Incorrect truncation status."
        )

        require(
            record["consistent_predictions"]
            == record["measured_runs"],
            "Input length group consistency failed."
        )

    require(
        sum(record["measured_runs"] for record in records)
        == length["summary"]["total_measured_predictions"],
        "Input length measurement count mismatch."
    )

    print("PASS: Input length benchmark")

    # ------------------------------------------------------
    # Stability
    # ------------------------------------------------------

    stability = reports["stability"]

    stability_summary = stability["summary"]

    require(
        stability_summary["benchmark_passed"],
        "Stability benchmark did not pass."
    )

    require(
        stability_summary["attempted_requests"] == 100,
        "Expected 100 stability requests."
    )

    require(
        stability_summary["passed_requests"] == 100,
        "Not all stability requests passed."
    )

    require(
        stability_summary["failed_requests"] == 0,
        "Failed stability requests detected."
    )

    require(
        stability_summary["accepted_requests"] == 80,
        "Expected 80 accepted requests."
    )

    require(
        stability_summary["rejected_requests"] == 20,
        "Expected 20 rejected requests."
    )

    require(
        stability_summary["unexpected_errors"] == 0,
        "Unexpected stability errors detected."
    )

    require(
        stability["cache"]["hits_during_benchmark"] == 80,
        "Unexpected model cache hit count."
    )

    require(
        stability["cache"]["misses_during_benchmark"] == 0,
        "Unexpected model cache misses."
    )

    require(
        len(stability["request_records"]) == 100,
        "Missing stability request records."
    )

    print("PASS: Stability benchmark")

    # ------------------------------------------------------
    # Offline verification
    # ------------------------------------------------------

    offline = reports["offline"]

    require(
        offline["status"] == "PASSED",
        "Offline verification failed."
    )

    require(
        offline["passed_tasks"]
        == offline["verification_tasks"]
        == 11,
        "Offline verification tasks incomplete."
    )

    require(
        offline["model_revision"] == MODEL_REVISION,
        "Offline model revision mismatch."
    )

    require(
        offline["model_repository"] == MODEL_ID,
        "Offline model repository mismatch."
    )

    print("PASS: Offline verification")

    # ------------------------------------------------------
    # Application startup
    # ------------------------------------------------------

    startup = reports["startup"]

    require(
        startup["summary"]["benchmark_passed"],
        "Startup benchmark did not pass."
    )

    require(
        len(startup["runs"]) == 3,
        "Expected three startup experiments."
    )

    require(
        startup["summary"]["mean_loaded_rss_mib"] > 250,
        "Startup memory appears incorrect. "
        "Use the corrected process-tree benchmark."
    )

    for record in startup["runs"]:

        require(
            record["prediction_consistent"],
            "Startup prediction consistency failed."
        )

        require(
            record["prediction_valid"],
            "Startup prediction validation failed."
        )

        require(
            record["shutdown_success"],
            "Startup shutdown verification failed."
        )

    print("PASS: Application startup benchmark")

    # ------------------------------------------------------
    # Model identity verification
    # ------------------------------------------------------

    for name in [
        "system",
        "loading",
        "inference",
        "length",
        "stability"
    ]:

        model = reports[name]["model"]

        require(
            model["repository"] == MODEL_ID,
            f"Model repository mismatch in {name} report."
        )

        require(
            model["revision"] == MODEL_REVISION,
            f"Model revision mismatch in {name} report."
        )

    print("PASS: Model repository and revision consistency")

    print("\nAll source report validations passed.")


# ==========================================================
# 5. GRAPH FORMATTING
# ==========================================================

def create_figure(title, xlabel, ylabel):

    fig, ax = plt.subplots(
        figsize=(10, 5.5),
        facecolor="white"
    )

    ax.set_facecolor("white")

    ax.set_title(
        title,
        fontsize=16,
        fontweight="bold",
        color=COLORS["dark"],
        pad=20
    )

    ax.set_xlabel(
        xlabel,
        fontsize=11,
        color=COLORS["dark"]
    )

    ax.set_ylabel(
        ylabel,
        fontsize=11,
        color=COLORS["dark"]
    )

    ax.grid(
        axis="y",
        color=COLORS["grid"],
        alpha=0.5,
        linestyle="--"
    )

    ax.set_axisbelow(True)

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax.spines["left"].set_color(COLORS["grid"])
    ax.spines["bottom"].set_color(COLORS["grid"])

    ax.tick_params(
        axis="both",
        colors=COLORS["muted"],
        labelsize=10
    )

    return fig, ax


def save_figure(fig, filename):

    path = RESULTS_DIR / filename

    fig.tight_layout()

    fig.savefig(
        path,
        dpi=300,
        bbox_inches="tight",
        facecolor="white"
    )

    plt.close(fig)

    print(f"Graph saved: {filename}")


# ==========================================================
# 6. GRAPH 1 — INFERENCE LATENCY
# ==========================================================

def graph_inference(reports):

    # Corrected using the verified JSON schema.

    values = reports["inference"][
        "raw_measurements"
    ]["prediction_latencies_ms"]

    mean = statistics.mean(values)

    p95 = percentile_nearest_rank(values, 95)

    fig, ax = create_figure(
        "NewsLens - Sequential Inference Latency",
        "Prediction number",
        "Latency (ms)"
    )

    ax.plot(
        range(1, len(values) + 1),
        values,
        color=COLORS["primary"],
        marker="o",
        markersize=3.5,
        linewidth=1.6,
        label="Measured latency"
    )

    ax.axhline(
        mean,
        color=COLORS["secondary"],
        linestyle="--",
        linewidth=2,
        label=f"Mean: {mean:.2f} ms"
    )

    ax.axhline(
        p95,
        color=COLORS["accent"],
        linestyle=":",
        linewidth=2,
        label=f"P95: {p95:.2f} ms"
    )

    ax.set_xlim(1, len(values))

    ax.legend(
        loc="best",
        frameon=False
    )

    save_figure(
        fig,
        "phase4_inference_latency.png"
    )

    return values


# ==========================================================
# 7. GRAPH 2 — INPUT LENGTH
# ==========================================================

def graph_input_length(reports):

    records = sorted(
        reports["length"]["results"],
        key=lambda record: record["actual_tokens"]
    )

    tokens = [
        record["actual_tokens"]
        for record in records
    ]

    means = [
        record["latency_ms"]["mean"]
        for record in records
    ]

    p95_values = [
        record["latency_ms"]["p95"]
        for record in records
    ]

    fig, ax = create_figure(
        "NewsLens - Input Length Performance",
        "Original input tokens (logarithmic scale)",
        "Latency (ms)"
    )

    ax.plot(
        tokens,
        means,
        color=COLORS["primary"],
        marker="o",
        linewidth=2,
        markersize=6,
        label="Mean latency"
    )

    ax.plot(
        tokens,
        p95_values,
        color=COLORS["accent"],
        marker="s",
        linewidth=1.8,
        linestyle="--",
        markersize=5,
        label="P95 latency"
    )

    ax.axvline(
        MAX_LENGTH,
        color=COLORS["muted"],
        linestyle=":",
        linewidth=2,
        label="256-token model limit"
    )

    ax.set_xscale("log", base=2)

    ax.set_xticks(
        tokens,
        [str(value) for value in tokens]
    )

    ax.legend(
        loc="best",
        frameon=False
    )

    save_figure(
        fig,
        "phase4_input_length.png"
    )


# ==========================================================
# 8. GRAPH 3 — MEMORY STABILITY
# ==========================================================

def graph_stability(reports):

    memory = reports["stability"]["memory"]

    samples = memory["samples"]

    requests = [
        sample["completed_requests"]
        for sample in samples
    ]

    values = [
        sample["rss_mib"]
        for sample in samples
    ]

    fig, ax = create_figure(
        "NewsLens - Memory Stability Across 100 Requests",
        "Completed requests",
        "Process RSS (MiB)"
    )

    ax.plot(
        requests,
        values,
        color=COLORS["primary"],
        marker="o",
        markersize=6,
        linewidth=2
    )

    ax.fill_between(
        requests,
        min(values) - 0.5,
        values,
        color=COLORS["primary"],
        alpha=0.08
    )

    ax.set_ylim(
        min(values) - 0.5,
        max(values) + 0.5
    )

    ax.set_xticks(requests)

    ax.text(
        0.02,
        0.95,
        "Magnified vertical axis",
        transform=ax.transAxes,
        va="top",
        fontsize=9,
        color=COLORS["muted"]
    )

    ax.text(
        0.98,
        0.05,
        f"Net RSS change: "
        f"{memory['rss_change_mib']:.2f} MiB",
        transform=ax.transAxes,
        ha="right",
        fontsize=10,
        color=COLORS["dark"]
    )

    save_figure(
        fig,
        "phase4_stability_memory.png"
    )


# ==========================================================
# 9. GRAPH 4 — APPLICATION STARTUP
# ==========================================================

def graph_startup(reports):

    records = reports["startup"]["runs"]

    labels = [
        f"Run {record['run']}"
        for record in records
    ]

    values = [
        record["startup_seconds"]
        for record in records
    ]

    mean = statistics.mean(values)

    fig, ax = create_figure(
        "NewsLens - Application Startup Time",
        "Independent process launch",
        "Startup time (seconds)"
    )

    bars = ax.bar(
        labels,
        values,
        width=0.5,
        color=COLORS["primary"]
    )

    ax.bar_label(
        bars,
        fmt="%.2f s",
        padding=5,
        fontsize=11
    )

    ax.axhline(
        mean,
        color=COLORS["accent"],
        linestyle="--",
        linewidth=2,
        label=f"Mean: {mean:.2f} s"
    )

    ax.set_ylim(
        0,
        max(values) * 1.25
    )

    ax.legend(frameon=False)

    save_figure(
        fig,
        "phase4_startup_time.png"
    )


# ==========================================================
# 10. GRAPH 5 — API LATENCY
# ==========================================================

def graph_api_latency(reports):

    records = reports["startup"]["runs"]

    positions = list(range(len(records)))

    first = [
        record["first_request_ms"]
        for record in records
    ]

    warm = [
        record["warm_request_ms"]
        for record in records
    ]

    fig, ax = create_figure(
        "NewsLens - First vs Warm API Request",
        "Independent application launch",
        "Request latency (ms)"
    )

    width = 0.35

    first_bars = ax.bar(
        [x - width / 2 for x in positions],
        first,
        width,
        color=COLORS["primary"],
        label="First request"
    )

    warm_bars = ax.bar(
        [x + width / 2 for x in positions],
        warm,
        width,
        color=COLORS["secondary"],
        label="Warm request"
    )

    ax.bar_label(
        first_bars,
        fmt="%.0f",
        padding=4,
        fontsize=10
    )

    ax.bar_label(
        warm_bars,
        fmt="%.0f",
        padding=4,
        fontsize=10
    )

    ax.set_xticks(
        positions,
        [
            f"Run {record['run']}"
            for record in records
        ]
    )

    ax.set_ylim(
        0,
        max(first) * 1.25
    )

    ax.legend(frameon=False)

    save_figure(
        fig,
        "phase4_api_latency.png"
    )


# ==========================================================
# 11. GRAPH 6 — MEMORY COMPARISON
# ==========================================================

def graph_memory_comparison(reports):

    startup = reports["startup"]["summary"]

    stability = reports["stability"]["memory"]

    loading = reports["loading"]["memory_snapshots"]

    labels = [
        "Application before inference",
        "Standalone model after loading",
        "Controller after 100 requests",
        "Application after inference"
    ]

    values = [
        startup["mean_startup_rss_mib"],
        loading["after_model_loading"]["process_rss_mib"],
        stability["final"]["rss_mib"],
        startup["mean_loaded_rss_mib"]
    ]

    fig, ax = create_figure(
        "NewsLens - Memory Consumption Comparison",
        "Resident memory (MiB)",
        "Execution stage"
    )

    bars = ax.barh(
        labels,
        values,
        color=[
            COLORS["muted"],
            COLORS["primary"],
            COLORS["secondary"],
            COLORS["dark"]
        ]
    )

    ax.bar_label(
        bars,
        fmt="%.2f MiB",
        padding=5,
        fontsize=10
    )

    ax.grid(axis="y", visible=False)

    ax.grid(
        axis="x",
        linestyle="--",
        alpha=0.25
    )

    ax.set_xlim(
        0,
        max(values) * 1.25
    )

    ax.invert_yaxis()

    fig.text(
        0.5,
        0.01,
        "Separate experiments; application RSS includes the process tree.",
        ha="center",
        fontsize=9,
        color=COLORS["muted"]
    )

    fig.subplots_adjust(bottom=0.15)

    save_figure(
        fig,
        "phase4_memory_comparison.png"
    )


# ==========================================================
# 12. GENERATE CONSOLIDATED JSON SUMMARY
# ==========================================================

def generate_summary(reports, latencies):

    system = reports["system"]

    loading = reports["loading"]

    inference = reports["inference"]

    length = reports["length"]

    stability = reports["stability"]

    offline = reports["offline"]

    startup = reports["startup"]

    startup_summary = startup["summary"]

    first_ms = startup_summary["mean_first_request_ms"]

    warm_ms = startup_summary["mean_warm_request_ms"]

    warm_reduction = (
        (first_ms - warm_ms) / first_ms * 100
    )

    # Explicitly select public system fields.
    # Do not include the personal Python executable path.

    system_summary = {

        "operating_system": system["operating_system"],

        "processor": system["processor"],

        "memory": system["memory"],

        "software": system["software"],

        "execution": {

            "configured_device":
                system["execution"]["configured_device"],

            "cuda_available":
                system["execution"]["cuda_available"],

            "pytorch_cpu_threads":
                system["execution"]["pytorch_cpu_threads"],

            "pytorch_interop_threads":
                system["execution"]["pytorch_interop_threads"]
        }
    }

    summary = {

        "application": APP_NAME,

        "version": APP_VERSION,

        "timestamp_utc": (
            datetime.now(timezone.utc).isoformat()
        ),

        "model": {

            "repository": MODEL_ID,

            "revision": MODEL_REVISION,

            "architecture": "DistilBERT",

            "parameters": MODEL_PARAMETERS,

            "maximum_input_tokens": MAX_LENGTH,

            "device": "cpu"
        },

        "system_profile": system_summary,

        "functional_verification": {

            "automated_tests": {

                "passed": 44,

                "total": 44,

                "evidence": "Previously recorded local test execution"
            },

            "manual_ui_tests": {

                "passed": 15,

                "total": 15,

                "evidence": "User-confirmed manual verification"
            },

            "stability_requests": {

                "passed":
                    stability["summary"]["passed_requests"],

                "total":
                    stability["summary"]["attempted_requests"]
            },

            "offline_verification": {

                "passed": offline["passed_tasks"],

                "total": offline["verification_tasks"],

                "evidence": offline["evidence"]
            },

            "startup_experiments": {

                "passed": sum(

                    record["prediction_valid"]

                    and record["prediction_consistent"]

                    and record["shutdown_success"]

                    for record in startup["runs"]
                ),

                "total": len(startup["runs"])
            },

            "inference_consistency": {

                "passed":
                    inference["consistency"]["consistent_predictions"],

                "total":
                    inference["consistency"]["total_predictions"]
            },

            "input_length_consistency": {

                "passed":
                    length["summary"]["total_consistent_predictions"],

                "total":
                    length["summary"]["total_measured_predictions"]
            }
        },

        "model_loading": {

            "timing_seconds": loading["timing_seconds"],

            "memory_snapshots": loading["memory_snapshots"],

            "memory_increase_mib": loading["memory_increase_mib"],

            "cache_verification": loading["cache_verification"],

            "benchmark_conditions": loading["benchmark_conditions"]
        },

        "inference_performance": {

            "measured_predictions": len(latencies),

            "mean_latency_ms": round(
                statistics.mean(latencies), 4
            ),

            "median_latency_ms": round(
                statistics.median(latencies), 4
            ),

            "minimum_latency_ms": min(latencies),

            "maximum_latency_ms": max(latencies),

            "p95_latency_ms":
                percentile_nearest_rank(latencies, 95),

            "p99_latency_ms":
                percentile_nearest_rank(latencies, 99),

            "standard_deviation_ms":
                inference["latency_ms"]["standard_deviation"],

            "total_duration_seconds":
                inference["throughput"]["total_duration_seconds"],

            "predictions_per_second":
                inference["throughput"]["predictions_per_second"],

            "consistency": inference["consistency"],

            "rss_change_mib":
                inference["memory"]["rss_change_mib"]
        },

        "input_length": {

            "configuration": length["configuration"],

            "summary": length["summary"],

            "results": length["results"]
        },

        "stability": {

            "summary": stability["summary"],

            "category_results": stability["category_results"],

            "latency": stability["latency"],

            "memory": stability["memory"],

            "cache": stability["cache"]
        },

        "offline_verification": {

            "status": offline["status"],

            "passed_tasks": offline["passed_tasks"],

            "verification_tasks": offline["verification_tasks"],

            "verification_method": offline["verification_method"],

            "evidence": offline["evidence"]
        },

        "application_startup": {

            **startup_summary,

            "runs": startup["runs"],

            "warm_request_latency_reduction_percent":
                round(warm_reduction, 4),

            "observed_first_to_warm_speed_ratio":
                round(first_ms / warm_ms, 4),

            "additional_observed_rss_mib": round(

                startup_summary["mean_loaded_rss_mib"]

                - startup_summary["mean_startup_rss_mib"],

                2
            ),

            "memory_measurement_method":
                "Aggregate process-tree RSS"
        },

        "external_evaluation": {

            "dataset": "WELFake",

            "exact_non_overlap_samples": 27196,

            "accuracy": 0.6535,

            "weighted_f1": 0.6153,

            "real_class_recall": 0.3384,

            "fake_class_recall": 0.9692,

            "evidence":
                "Previously recorded Phase 2 external evaluation"
        },

        "source_reports": SOURCE_FILES,

        "generated_graphs": GRAPH_FILES,

        "limitations": LIMITATIONS
    }

    with SUMMARY_PATH.open(
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            summary,
            file,
            indent=4,
            ensure_ascii=False,
            allow_nan=False
        )

    print(f"\nSummary saved: {SUMMARY_PATH.name}")

    return summary


# ==========================================================
# 13. GENERATE MARKDOWN RESEARCH REPORT
# ==========================================================

def generate_markdown(reports, summary):

    system = summary["system_profile"]

    verification = summary["functional_verification"]

    loading = summary["model_loading"]

    timing = loading["timing_seconds"]

    inference = summary["inference_performance"]

    length = summary["input_length"]

    stability = summary["stability"]

    startup = summary["application_startup"]

    external = summary["external_evaluation"]

    lines = [

        "# NewsLens - Phase 4 Performance Evaluation",

        "",

        "> Local CPU Performance, Functional Reliability, "
        "Memory Stability and Offline Operation",

        "",

        f"**Application version:** {APP_VERSION}",

        f"**Generated:** {summary['timestamp_utc']}",

        "",

        "---",

        "",

        "## 1. Executive Summary",

        "",

        "This report presents the local performance evaluation "
        "of NewsLens, an AI-powered news classification "
        "application based on DistilBERT.",

        "",

        "The evaluation covers model loading, inference latency, "
        "input length sensitivity, repeated-request stability, "
        "offline operation and complete application startup.",

        "",

        "| Key metric | Result |",

        "|---|---:|",

        f"| Automated regression tests | "
        f"{verification['automated_tests']['passed']}/"
        f"{verification['automated_tests']['total']} |",

        f"| Stability requests | "
        f"{verification['stability_requests']['passed']}/"
        f"{verification['stability_requests']['total']} |",

        f"| Mean direct inference latency | "
        f"{inference['mean_latency_ms']:.2f} ms |",

        f"| Mean application startup | "
        f"{startup['mean_startup_seconds']:.2f} s |",

        f"| Loaded application RSS | "
        f"{startup['mean_loaded_rss_mib']:.2f} MiB |",

        f"| External dataset accuracy | "
        f"{external['accuracy']:.2%} |",

        "",

        "---",

        "",

        "## 2. Experimental Environment",

        "",

        "| Component | Configuration |",

        "|---|---|",

        f"| Operating system | "
        f"{system['operating_system']['system']} "
        f"{system['operating_system']['release']} |",

        f"| Architecture | "
        f"{system['operating_system']['architecture']} |",

        f"| Processor | "
        f"{system['processor']['description']} |",

        f"| Physical CPU cores | "
        f"{system['processor']['physical_cores']} |",

        f"| Logical CPU cores | "
        f"{system['processor']['logical_cores']} |",

        f"| Total system RAM | "
        f"{system['memory']['total_gib']:.2f} GiB |",

        f"| Python | {system['software']['python']} |",

        f"| PyTorch | {system['software']['pytorch']} |",

        f"| Transformers | "
        f"{system['software']['transformers']} |",

        f"| Gradio | {system['software']['gradio']} |",

        f"| Hugging Face Hub | "
        f"{system['software']['huggingface_hub']} |",

        f"| Execution device | "
        f"{system['execution']['configured_device']} |",

        f"| PyTorch CPU threads | "
        f"{system['execution']['pytorch_cpu_threads']} |",

        "",

        "The environment information represents the recorded "
        "system profile at the time of benchmarking.",

        "",

        "## 3. Model Configuration",

        "",

        f"- Model repository: `{MODEL_ID}`",

        f"- Model revision: `{MODEL_REVISION}`",

        "- Architecture: DistilBERT sequence classification",

        f"- Model parameters: {MODEL_PARAMETERS:,}",

        f"- Maximum model input length: {MAX_LENGTH} tokens",

        "- Class 0: REAL",

        "- Class 1: FAKE",

        "- Execution device: CPU",

        "- Model loading strategy: Lazy initialization with caching",

        "",

        "## 4. Functional Verification",

        "",

        "| Verification category | Passed | Total |",

        "|---|---:|---:|"
    ]

    verification_labels = {

        "automated_tests": "Automated regression tests",

        "manual_ui_tests": "Manual UI acceptance tests",

        "stability_requests": "Mixed workload stability",

        "offline_verification": "Offline verification",

        "startup_experiments": "Application startup",

        "inference_consistency": "Inference consistency",

        "input_length_consistency": "Input length consistency"
    }

    for key, label in verification_labels.items():

        record = verification[key]

        lines.append(

            f"| {label} "

            f"| {record['passed']} "

            f"| {record['total']} |"
        )

    lines.extend([

        "",

        "Manual UI and offline results are user-confirmed. "
        "Automated regression test counts were recorded during "
        "previous local execution. These tests are not independent "
        "measurements of factual classification accuracy.",

        "",

        "## 5. Model Loading Performance",

        "",

        "| Measurement | Duration |",

        "|---|---:|",

        f"| Dependency imports | "
        f"{timing['module_import']:.4f} s |",

        f"| Cached model loading | "
        f"{timing['model_loading']:.4f} s |",

        f"| First prediction | "
        f"{timing['first_prediction']:.4f} s |",

        f"| Cached model retrieval | "
        f"{timing['cached_model_retrieval'] * 1_000_000:.2f} µs |",

        "",

        "Model download time was excluded. The benchmark "
        "used previously downloaded model files.",

        "",

        "### Memory during model initialization",

        "",

        "| Stage | Process RSS |",

        "|---|---:|"
    ])

    memory_labels = {

        "initial": "Initial Python process",

        "after_imports": "After dependency imports",

        "after_model_loading": "After model loading",

        "after_first_prediction": "After first prediction"
    }

    for key, label in memory_labels.items():

        memory = loading["memory_snapshots"][key]

        lines.append(

            f"| {label} "

            f"| {memory['process_rss_mib']:.2f} MiB |"
        )

    lines.extend([

        "",

        "## 6. Inference Latency Performance",

        "",

        "| Metric | Result |",

        "|---|---:|",

        f"| Measured predictions | "
        f"{inference['measured_predictions']} |",

        f"| Minimum latency | "
        f"{inference['minimum_latency_ms']:.2f} ms |",

        f"| Maximum latency | "
        f"{inference['maximum_latency_ms']:.2f} ms |",

        f"| Mean latency | "
        f"{inference['mean_latency_ms']:.2f} ms |",

        f"| Median latency | "
        f"{inference['median_latency_ms']:.2f} ms |",

        f"| P95 latency | "
        f"{inference['p95_latency_ms']:.2f} ms |",

        f"| P99 latency | "
        f"{inference['p99_latency_ms']:.2f} ms |",

        f"| Standard deviation | "
        f"{inference['standard_deviation_ms']:.2f} ms |",

        f"| Sequential throughput | "
        f"{inference['predictions_per_second']:.2f} predictions/s |",

        f"| Resident memory change | "
        f"{inference['rss_change_mib']:.2f} MiB |",

        "",

        "![Sequential inference latency]"
        "(../results/phase4_inference_latency.png)",

        "",

        "*Figure 1. Latency across measured sequential predictions.*",

        "",

        "The benchmark measures the complete safe prediction "
        "function, including preprocessing, tokenization and "
        "model inference. Model loading is excluded.",

        "",

        "## 7. Input Length Performance",

        "",

        "| Original tokens | Processed tokens | Padding tokens "
        "| Mean latency | P95 latency | Truncated |",

        "|---:|---:|---:|---:|---:|---|"
    ])

    for record in sorted(
        length["results"],
        key=lambda item: item["actual_tokens"]
    ):

        truncated = (
            "Yes" if record["truncated"] else "No"
        )

        lines.append(

            f"| {record['actual_tokens']} "

            f"| {record['processed_tokens']} "

            f"| {record['padding_tokens']} "

            f"| {record['latency_ms']['mean']:.2f} ms "

            f"| {record['latency_ms']['p95']:.2f} ms "

            f"| {truncated} |"
        )

    lines.extend([

        "",

        "![Input length performance]"
        "(../results/phase4_input_length.png)",

        "",

        "*Figure 2. Mean and P95 latency across input lengths.*",

        "",

        f"Total measured predictions: "
        f"{length['summary']['total_measured_predictions']}.",

        "",

        f"Prediction consistency: "
        f"{length['summary']['consistency_percent']:.2f}%.",

        "",

        "All model input tensors have a fixed length of 256 tokens. "
        "Shorter inputs are padded and longer inputs are truncated. "
        "Original article length can still affect preprocessing "
        "and tokenization time.",

        "",

        "## 8. Repeated-Request Stability",

        "",

        "| Metric | Result |",

        "|---|---:|",

        f"| Attempted requests | "
        f"{stability['summary']['attempted_requests']} |",

        f"| Passed requests | "
        f"{stability['summary']['passed_requests']} |",

        f"| Accepted requests | "
        f"{stability['summary']['accepted_requests']} |",

        f"| Rejected requests | "
        f"{stability['summary']['rejected_requests']} |",

        f"| Failed requests | "
        f"{stability['summary']['failed_requests']} |",

        f"| Unexpected errors | "
        f"{stability['summary']['unexpected_errors']} |",

        f"| Total duration | "
        f"{stability['summary']['total_duration_seconds']:.2f} s |",

        f"| Mixed workload throughput | "
        f"{stability['summary']['requests_per_second']:.2f} requests/s |",

        f"| Initial RSS | "
        f"{stability['memory']['initial']['rss_mib']:.2f} MiB |",

        f"| Final RSS | "
        f"{stability['memory']['final']['rss_mib']:.2f} MiB |",

        f"| RSS change | "
        f"{stability['memory']['rss_change_mib']:.2f} MiB |",

        f"| Model cache hits | "
        f"{stability['cache']['hits_during_benchmark']} |",

        f"| Additional cache misses | "
        f"{stability['cache']['misses_during_benchmark']} |",

        "",

        "### Request category results",

        "",

        "| Category | Total | Passed | Failed |",

        "|---|---:|---:|---:|"
    ])

    for category, record in stability["category_results"].items():

        lines.append(

            f"| {category.replace('_', ' ').title()} "

            f"| {record['total']} "

            f"| {record['passed']} "

            f"| {record['failed']} |"
        )

    lines.extend([

        "",

        "### Valid and invalid request latency",

        "",

        "| Metric | Valid requests | Invalid requests |",

        "|---|---:|---:|"
    ])

    valid = stability["latency"]["expected_valid_requests"]

    invalid = stability["latency"]["expected_invalid_requests"]

    latency_labels = {

        "minimum_ms": "Minimum",

        "maximum_ms": "Maximum",

        "mean_ms": "Mean",

        "median_ms": "Median",

        "p95_ms": "P95"
    }

    for key, label in latency_labels.items():

        lines.append(

            f"| {label} "

            f"| {valid[key]:.4f} ms "

            f"| {invalid[key]:.4f} ms |"
        )

    lines.extend([

        "",

        "![Memory stability]"
        "(../results/phase4_stability_memory.png)",

        "",

        "*Figure 3. Resident memory across 100 requests. "
        "The vertical axis is magnified.*",

        "",

        "The application demonstrated short-term memory stability "
        "under the tested sequential workload. The benchmark "
        "does not establish long-duration or concurrent-user capacity.",

        "",

        "## 9. Offline Operation Verification",

        "",

        f"- Verification status: "
        f"{summary['offline_verification']['status']}",

        f"- Passed tasks: "
        f"{summary['offline_verification']['passed_tasks']}/"
        f"{summary['offline_verification']['verification_tasks']}",

        f"- Verification method: "
        f"{summary['offline_verification']['verification_method']}",

        f"- Evidence: "
        f"{summary['offline_verification']['evidence']}",

        "",

        "NewsLens was manually verified to operate locally "
        "without an active internet connection using cached "
        "model files and installed dependencies.",

        "",

        "## 10. Application Startup Performance",

        "",

        "| Metric | Mean result |",

        "|---|---:|",

        f"| Startup time | "
        f"{startup['mean_startup_seconds']:.2f} s |",

        f"| First API request | "
        f"{startup['mean_first_request_ms']:.2f} ms |",

        f"| Warm API request | "
        f"{startup['mean_warm_request_ms']:.2f} ms |",

        f"| Startup aggregate RSS | "
        f"{startup['mean_startup_rss_mib']:.2f} MiB |",

        f"| Loaded aggregate RSS | "
        f"{startup['mean_loaded_rss_mib']:.2f} MiB |",

        f"| Additional observed RSS | "
        f"{startup['additional_observed_rss_mib']:.2f} MiB |",

        f"| Warm request latency reduction | "
        f"{startup['warm_request_latency_reduction_percent']:.2f}% |",

        "",

        "### Individual startup experiments",

        "",

        "| Run | Startup | First request | Warm request "
        "| Initial RSS | Loaded RSS |",

        "|---:|---:|---:|---:|---:|---:|"
    ])

    for record in startup["runs"]:

        lines.append(

            f"| {record['run']} "

            f"| {record['startup_seconds']:.3f} s "

            f"| {record['first_request_ms']:.2f} ms "

            f"| {record['warm_request_ms']:.2f} ms "

            f"| {record['startup_rss_mib']:.2f} MiB "

            f"| {record['after_prediction_rss_mib']:.2f} MiB |"
        )

    lines.extend([

        "",

        "![Application startup time]"
        "(../results/phase4_startup_time.png)",

        "",

        "*Figure 4. Startup time across three independent "
        "Python process launches.*",

        "",

        "![API latency]"
        "(../results/phase4_api_latency.png)",

        "",

        "*Figure 5. First and warm API request latency.*",

        "",

        "![Memory comparison]"
        "(../results/phase4_memory_comparison.png)",

        "",

        "*Figure 6. Resident memory measurements across "
        "different execution stages and experiments.*",

        "",

        "### Memory measurement correction",

        "",

        "The initial startup benchmark measured only the "
        "Windows Python parent process, producing an "
        "unrepresentative memory measurement of approximately "
        "4 MiB.",

        "",

        "The corrected benchmark includes the parent process "
        "and its descendants. The resulting measurements "
        "represent aggregate process-tree RSS, which may "
        "double-count shared memory pages.",

        "",

        "The initial benchmark is excluded from the consolidated "
        "performance statistics.",

        "",

        "## 11. External Model Evaluation",

        "",

        "| Metric | Result |",

        "|---|---:|",

        f"| Dataset | {external['dataset']} |",

        f"| Exact non-overlap samples | "
        f"{external['exact_non_overlap_samples']:,} |",

        f"| Accuracy | {external['accuracy']:.2%} |",

        f"| Weighted F1 | {external['weighted_f1']:.2%} |",

        f"| REAL-class recall | "
        f"{external['real_class_recall']:.2%} |",

        f"| FAKE-class recall | "
        f"{external['fake_class_recall']:.2%} |",

        "",

        "These values are previously recorded Phase 2 external "
        "evaluation results, not newly calculated Phase 4 metrics.",

        "",

        "The model's functional reliability must not be confused "
        "with factual correctness. NewsLens is a text classifier "
        "and not an independent fact-checking system.",

        "",

        "## 12. Limitations",

        ""
    ])

    for limitation in summary["limitations"]:

        lines.append(f"- {limitation}")

    lines.extend([

        "",

        "## 13. Conclusion",

        "",

        "NewsLens demonstrated successful local CPU execution, "
        "consistent repeated predictions, correct input "
        "validation, short-term memory stability and offline "
        "functionality.",

        "",

        "The results support progression to dependency "
        "configuration and deployment preparation. Additional "
        "security, concurrent-load and hosted-environment "
        "testing would be required before making "
        "production-readiness claims.",

        "",

        "## 14. Reproducibility",

        "",

        "The source benchmark reports are stored in `results/` "
        "and the benchmark scripts are stored in `benchmarks/`.",

        "",

        "To regenerate the performance report and graphs:",

        "",

        "```powershell",

        "python -m benchmarks.performance_report",

        "```",

        "",

        "### Source benchmark reports",

        ""
    ])

    for filename in SOURCE_FILES.values():

        lines.append(

            f"- [{filename}](../results/{filename})"
        )

    lines.extend([

        "",

        "---",

        "",

        "*NewsLens v1.0.0 - Phase 4 Performance Evaluation*",

        ""
    ])

    REPORT_PATH.write_text(
        "\n".join(lines),
        encoding="utf-8"
    )

    print(f"Markdown report saved: {REPORT_PATH.name}")


# ==========================================================
# 14. VERIFY GENERATED OUTPUTS
# ==========================================================

def verify_outputs():

    print("\nVerifying generated files...\n")

    output_paths = [

        RESULTS_DIR / filename

        for filename in GRAPH_FILES
    ]

    output_paths.extend([
        SUMMARY_PATH,
        REPORT_PATH
    ])

    for path in output_paths:

        require(
            path.is_file(),
            f"Output file missing: {path.name}"
        )

        require(
            path.stat().st_size > 0,
            f"Output file is empty: {path.name}"
        )

        size_kib = path.stat().st_size / 1024

        print(
            f"PASS: {path.name} "
            f"({size_kib:.2f} KiB)"
        )

    with SUMMARY_PATH.open(
        "r",
        encoding="utf-8"
    ) as file:

        saved_summary = json.load(file)

    require(
        saved_summary["model"]["revision"] == MODEL_REVISION,
        "Generated summary model revision mismatch."
    )

    require(
        len(saved_summary["generated_graphs"]) == 6,
        "Generated summary graph count mismatch."
    )

    markdown = REPORT_PATH.read_text(
        encoding="utf-8"
    )

    for filename in GRAPH_FILES:

        require(
            f"../results/{filename}" in markdown,
            f"Markdown graph reference missing: {filename}"
        )

    print("\nAll generated output files verified.")

    return len(output_paths)


# ==========================================================
# 15. MAIN EXECUTION
# ==========================================================

def main():

    print("=" * 65)

    print("NEWSLENS PERFORMANCE REPORT GENERATOR")

    print("=" * 65)

    # Load all existing benchmark results.

    reports = load_reports()

    # Validate the recorded benchmark data.

    validate_reports(reports)

    # Generate six research graphs.

    print("\nGenerating research graphs...\n")

    latencies = graph_inference(reports)

    graph_input_length(reports)

    graph_stability(reports)

    graph_startup(reports)

    graph_api_latency(reports)

    graph_memory_comparison(reports)

    # Generate consolidated JSON.

    summary = generate_summary(
        reports,
        latencies
    )

    # Generate Markdown research report.

    generate_markdown(
        reports,
        summary
    )

    # Verify all generated output files.

    verified_files = verify_outputs()

    print("\n" + "=" * 65)

    print("PERFORMANCE REPORT GENERATION COMPLETE")

    print("=" * 65)

    print(f"Source benchmark reports: {len(SOURCE_FILES)}")

    print(f"Research graphs generated: {len(GRAPH_FILES)}")

    print("Consolidated JSON summaries: 1")

    print("Markdown research reports: 1")

    print(f"Output files verified: {verified_files}/8")

    print("\nStatus: PASSED")

    print("=" * 65)


if __name__ == "__main__":

    main()
