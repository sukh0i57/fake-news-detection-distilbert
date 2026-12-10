import json
import platform
import sys
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

import psutil
import torch

from src.config import (
    PROJECT_ROOT,
    APP_NAME,
    APP_VERSION,
    MODEL_ID,
    MODEL_REVISION,
    DEVICE
)


# ==========================================
# BYTE CONVERSION
# ==========================================

def bytes_to_gb(value):

    return round(
        value / (1024 ** 3),
        2
    )


# ==========================================
# SYSTEM INFORMATION
# ==========================================

def collect_system_profile():

    memory = psutil.virtual_memory()

    cpu_frequency = psutil.cpu_freq()

    profile = {

        "application": {
            "name": APP_NAME,
            "version": APP_VERSION
        },

        "timestamp_utc": (
            datetime.now(timezone.utc).isoformat()
        ),

        "operating_system": {
            "system": platform.system(),
            "release": platform.release(),
            "architecture": platform.machine()
        },

        "processor": {
            "description": platform.processor(),

            "physical_cores": psutil.cpu_count(
                logical=False
            ),

            "logical_cores": psutil.cpu_count(
                logical=True
            ),

            "current_frequency_mhz": (
                round(cpu_frequency.current, 2)
                if cpu_frequency else None
            )
        },

        "memory": {
            "total_gib": bytes_to_gb(
                memory.total
            ),

            "available_gib": bytes_to_gb(
                memory.available
            ),

            "used_gib": bytes_to_gb(
                memory.used
            ),

            "usage_percent": memory.percent
        },

        "software": {
            "python": platform.python_version(),
            "pytorch": torch.__version__,
            "transformers": version("transformers"),
            "gradio": version("gradio"),
            "huggingface_hub": version("huggingface-hub"),
            "psutil": version("psutil")
        },

        "execution": {
            "configured_device": DEVICE,

            "cuda_available": (
                torch.cuda.is_available()
            ),

            "pytorch_cpu_threads": (
                torch.get_num_threads()
            ),

            "pytorch_interop_threads": (
                torch.get_num_interop_threads()
            ),

            "python_executable": Path(sys.executable).name
        },

        "model": {
            "repository": MODEL_ID,
            "revision": MODEL_REVISION
        }
    }

    return profile


# ==========================================
# SAVE REPORT
# ==========================================

def save_system_profile(profile):

    results_directory = PROJECT_ROOT / "results"

    results_directory.mkdir(
        parents=True,
        exist_ok=True
    )

    report_path = (
        results_directory
        / "phase4_system_profile.json"
    )

    with report_path.open(
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            profile,
            file,
            indent=4
        )

    return report_path


# ==========================================
# ENTRY POINT
# ==========================================

def main():

    print("=" * 60)
    print("NEWSLENS SYSTEM PROFILE")
    print("=" * 60)

    profile = collect_system_profile()

    print(
        json.dumps(
            profile,
            indent=4
        )
    )

    report_path = save_system_profile(
        profile
    )

    print("=" * 60)
    print("System profile saved successfully.")
    print("Report:", report_path)
    print("=" * 60)


if __name__ == "__main__":

    main()