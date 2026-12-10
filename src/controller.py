from src.config import MAX_LENGTH, MAX_CHARACTERS

from src.preprocessing import (
    validate_news_input,
    validate_headline
)

from src.predict import predict_news_safe


# ==========================================
# ARTICLE STATISTICS FORMATTING
# ==========================================

def render_statistics(statistics):

    if not statistics:
        return "No article statistics available."

    truncated = (
        "Yes" if statistics["Truncated"] else "No"
    )

    return f"""
### Article Statistics

| Metric | Value |
|---|---:|
| Word count | {statistics['Word count']:,} |
| Original tokens | {statistics['Original tokens']:,} |
| Processed tokens | {statistics['Processed tokens']} |
| Maximum token limit | {MAX_LENGTH} |
| Truncated | {truncated} |
"""


# ==========================================
# APPLICATION CONTROLLER
# ==========================================

def analyse_article(headline, article):

    try:

        # Validate headline independently
        headline = validate_headline(headline)

        # Validate article independently
        validated_article = validate_news_input(
            article
        )

        # Combine the independently validated fields. The model receives the
        # combined payload, so it must remain inside the public input limit.
        combined_text = (
            headline + " " +
            validated_article["cleaned_text"]
        ).strip()

        if len(combined_text) > MAX_CHARACTERS:
            raise ValueError(
                "Headline and article together exceed the maximum size."
            )

        # Generate prediction. The article has already been validated above;
        # predict_news_safe preserves its own validation for direct callers.
        result = predict_news_safe(
            combined_text
        )

        # Prepare classification probabilities
        probabilities = {
            "REAL": result["real_probability"],
            "FAKE": result["fake_probability"]
        }

        # Prepare prediction summary
        summary = (
            f"## Model prediction: "
            f"{result['prediction']}\n\n"
            f"**Model confidence:** "
            f"{result['confidence']:.2%}"
        )

        # Prepare article statistics
        statistics = {
            "Word count": result["word_count"],
            "Original tokens": result[
                "original_token_count"
            ],
            "Processed tokens": result[
                "processed_token_count"
            ],
            "Truncated": result["truncated"]
        }

        # Combine and preserve warnings
        warnings = (
            validated_article["warnings"]
            + result["warnings"]
        )

        # Remove duplicate warnings
        warnings = list(dict.fromkeys(warnings))

        # Format warnings as Markdown
        formatted_warnings = "\n".join(
            f"- {warning}"
            for warning in warnings
        )

        return (
            summary,
            probabilities,
            statistics,
            formatted_warnings
        )

    except (TypeError, ValueError) as error:

        return (
            "## Input rejected",
            None,
            {},
            str(error)
        )

    except Exception:

        return (
            "## Analysis unavailable",
            None,
            {},
            "The model could not complete this analysis. Please try again."
        )


# ==========================================
# FRONTEND OUTPUT FORMATTER
# ==========================================

def analyse_article_final(headline, article):

    summary, probabilities, statistics, warnings = (
        analyse_article(headline, article)
    )

    formatted_statistics = render_statistics(
        statistics
    )

    if probabilities is None:

        formatted_warnings = (
            "### Input validation\n\n"
            + warnings
        )

    else:

        formatted_warnings = (
            "### Important information\n\n"
            + warnings
        )

    return (
        summary,
        probabilities,
        formatted_statistics,
        formatted_warnings
    )