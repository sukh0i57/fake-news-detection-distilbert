
"""
NewsLens - Application Entry Point

Supports local execution and hosted deployment.
"""

import os

import gradio as gr

from src.config import APP_NAME, APP_VERSION
from src.ui import build_ui, load_css


# ==================================================
# 1. SERVER CONFIGURATION
# ==================================================

def get_server_configuration():

    # Hugging Face Spaces provides the SPACE_ID variable.
    is_huggingface_space = bool(
        os.environ.get("SPACE_ID")
    )

    default_host = (
        "0.0.0.0"
        if is_huggingface_space
        else "127.0.0.1"
    )

    server_name = os.environ.get(
        "GRADIO_SERVER_NAME",
        default_host
    )

    raw_port = os.environ.get(
        "GRADIO_SERVER_PORT",
        "7860"
    )

    try:
        server_port = int(raw_port)

    except ValueError as error:
        raise ValueError(
            "GRADIO_SERVER_PORT must be an integer."
        ) from error

    if not 1 <= server_port <= 65535:
        raise ValueError(
            "Server port must be between 1 and 65535."
        )

    return {
        "environment": (
            "Hugging Face Spaces"
            if is_huggingface_space
            else "Local"
        ),
        "server_name": server_name,
        "server_port": server_port
    }


# ==================================================
# 2. APPLICATION STARTUP
# ==================================================

def main():

    configuration = get_server_configuration()

    print("=" * 60)
    print(f"{APP_NAME} v{APP_VERSION}")
    print("=" * 60)

    print(
        "Environment:",
        configuration["environment"]
    )

    print(
        "Server address:",
        configuration["server_name"]
    )

    print(
        "Server port:",
        configuration["server_port"]
    )

    print("=" * 60)

    demo = build_ui()

    demo.queue(
        max_size=16,
        default_concurrency_limit=1
    )

    demo.launch(

        server_name=configuration["server_name"],

        server_port=configuration["server_port"],

        share=False,

        show_error=False,

        allowed_paths=[],

        blocked_paths=[os.getcwd()],

        enable_monitoring=False,

        strict_cors=True,

        css=load_css(),

        theme=gr.themes.Base(
            primary_hue="blue",
            neutral_hue="slate"
        )
    )


# ==================================================
# 3. ENTRY POINT
# ==================================================

if __name__ == "__main__":

    main()
