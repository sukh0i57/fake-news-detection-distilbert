import gradio as gr

from src.config import (
    APP_NAME,
    APP_VERSION,
    APP_DESCRIPTION,
    CSS_PATH,
    GITHUB_URL,
    HUGGING_FACE_URL,
    EXPECTED_PARAMETERS,
    MAX_LENGTH,
    MIN_WORDS,
    MAX_HEADLINE_CHARACTERS,
    EXTERNAL_ACCURACY,
    EXTERNAL_WEIGHTED_F1,
    EXTERNAL_TEST_SAMPLES,
    DISCLAIMER
)

from src.controller import analyse_article_final


# ==========================================
# DEFAULT OUTPUT VALUES
# ==========================================

DEFAULT_SUMMARY = "## Analysis results"

DEFAULT_STATISTICS = (
    "Article statistics will appear here."
)

DEFAULT_WARNINGS = ""


# ==========================================
# EXAMPLE ARTICLES
# ==========================================

EXAMPLES = [

    [
        "New Education Policy",
        (
            "The government announced a new education "
            "policy following discussions with several "
            "education experts on Monday."
        )
    ],

    [
        "Fabricated Scientific Claim",
        (
            "Scientists have discovered that humans "
            "can survive indefinitely without oxygen "
            "by drinking a special herbal solution."
        )
    ],

    [
        "Scientific Information",
        (
            "The Earth revolves around the Sun and "
            "completes one orbit approximately every "
            "365.25 days."
        )
    ],

    [
        "Long Article Truncation Test",
        (
            "The government announced a new policy. "
            * 100
        )
    ]

]


# ==========================================
# LOAD STYLESHEET
# ==========================================

def load_css():

    return CSS_PATH.read_text(
        encoding="utf-8"
    )


# ==========================================
# CLEAR APPLICATION
# ==========================================

def clear_application():

    return (
        "",
        "",
        DEFAULT_SUMMARY,
        None,
        DEFAULT_STATISTICS,
        DEFAULT_WARNINGS
    )


# ==========================================
# BUILD APPLICATION INTERFACE
# ==========================================

def build_ui():

    with gr.Blocks(
        title=f"{APP_NAME} | AI News Classification",
        analytics_enabled=False
    ) as demo:

        # ----------------------------------
        # HERO SECTION
        # ----------------------------------

        gr.HTML(
            f"""
            <div class="hero">

                <h1>{APP_NAME}</h1>

                <p>{APP_DESCRIPTION}</p>

                <p>Version {APP_VERSION}</p>

                <a href="{GITHUB_URL}"
                   target="_blank"
                   rel="noopener noreferrer">
                    GitHub Repository
                </a>

                &nbsp; | &nbsp;

                <a href="{HUGGING_FACE_URL}"
                   target="_blank"
                   rel="noopener noreferrer">
                    Hugging Face Model
                </a>

            </div>
            """
        )


        # ----------------------------------
        # RESEARCH METRICS
        # ----------------------------------

        with gr.Row():

            gr.HTML(
                f"""
                <div class="metric-card">
                    <h2>{EXTERNAL_ACCURACY:.2%}</h2>
                    <p>External Dataset Accuracy</p>
                </div>
                """
            )

            gr.HTML(
                f"""
                <div class="metric-card">
                    <h2>{EXTERNAL_TEST_SAMPLES:,}</h2>
                    <p>External Test Articles</p>
                </div>
                """
            )

            gr.HTML(
                f"""
                <div class="metric-card">
                    <h2>
                        {EXPECTED_PARAMETERS / 1_000_000:.2f}M
                    </h2>
                    <p>Model Parameters</p>
                </div>
                """
            )


        # ----------------------------------
        # MAIN APPLICATION
        # ----------------------------------

        with gr.Row():

            # INPUT PANEL

            with gr.Column(
                scale=1,
                elem_classes=["application-panel"]
            ):

                gr.Markdown("## Article Input")

                headline = gr.Textbox(
                    label="News Headline (Optional)",
                    placeholder="Enter the news headline...",
                    lines=2,
                    max_lines=3,
                    info=(
                        f"Maximum "
                        f"{MAX_HEADLINE_CHARACTERS} characters."
                    )
                )

                article = gr.Textbox(
                    label="News Article",
                    placeholder=(
                        "Paste the complete news article here..."
                    ),
                    lines=12,
                    max_lines=20,
                    info=(
                        f"Minimum {MIN_WORDS} words. "
                        "English text recommended."
                    )
                )

                with gr.Row():

                    analyse_button = gr.Button(
                        "Analyse Article",
                        variant="primary",
                        elem_id="analyse-button"
                    )

                    clear_button = gr.Button(
                        "Clear",
                        variant="secondary",
                        elem_id="clear-button"
                    )


            # OUTPUT PANEL

            with gr.Column(
                scale=1,
                elem_classes=["application-panel"]
            ):

                summary = gr.Markdown(
                    DEFAULT_SUMMARY
                )

                probabilities = gr.Label(
                    label="Classification Probabilities",
                    num_top_classes=2
                )

                statistics = gr.Markdown(
                    DEFAULT_STATISTICS
                )

                warnings = gr.Markdown(
                    DEFAULT_WARNINGS,
                    elem_classes=["warning-panel"]
                )


        # ----------------------------------
        # EXAMPLE ARTICLES
        # ----------------------------------

        gr.Markdown("## Example Articles")

        gr.Examples(
            examples=EXAMPLES,
            inputs=[headline, article],
            cache_examples=False
        )


        # ----------------------------------
        # RESEARCH PERFORMANCE
        # ----------------------------------

        with gr.Accordion(
            "Model Performance and Limitations",
            open=False
        ):

            gr.Markdown(
                f"""
### Research Performance

| Metric | Result |
|---|---:|
| Similarity-aware TF-IDF baseline accuracy | 98.32% |
| Similarity-aware DistilBERT accuracy | 99.92% |
| External exact-non-overlap accuracy | {EXTERNAL_ACCURACY:.2%} |
| External weighted F1 score | {EXTERNAL_WEIGHTED_F1:.2%} |
| External REAL recall | 33.84% |
| External FAKE recall | 96.92% |
| External test articles | {EXTERNAL_TEST_SAMPLES:,} |
| Model parameters | {EXPECTED_PARAMETERS:,} |

The internal split used approximate similarity grouping. The external result removes exact overlap only; it does not establish factual verification or full independence.

### Important Limitations

- The model learns statistical patterns from training data.
- Internal validation performance does not guarantee
  real-world reliability.
- External evaluation revealed substantial
  generalization limitations.
- Only the first {MAX_LENGTH} tokens are processed,
  including special tokens.
- Model confidence is not calibrated factual certainty.
- English-language screening is heuristic.
- Exact training provenance of the released checkpoint
  has not been fully established.
- The application does not verify claims against
  external evidence.

**Disclaimer:** {DISCLAIMER}
                """
            )


        # ----------------------------------
        # FOOTER
        # ----------------------------------

        gr.HTML(
            f"""
            <div class="app-footer">
                {APP_NAME} v{APP_VERSION}
                <br>
                DistilBERT Fake News Classification
                Research Project
                <br>
                Not an independent fact-checking service.
            </div>
            """
        )


        # ----------------------------------
        # BUTTON EVENTS
        # ----------------------------------

        analyse_button.click(
            fn=analyse_article_final,
            inputs=[
                headline,
                article
            ],
            outputs=[
                summary,
                probabilities,
                statistics,
                warnings
            ],
            concurrency_limit=1
        )

        clear_button.click(
            fn=clear_application,
            inputs=[],
            outputs=[
                headline,
                article,
                summary,
                probabilities,
                statistics,
                warnings
            ],
            queue=False
        )

    return demo