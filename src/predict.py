import torch

from src.config import (
    MAX_LENGTH,
    DISCLAIMER,
    LOW_CONFIDENCE_THRESHOLD
)

from src.model_loader import load_model

from src.preprocessing import validate_news_input


# ==========================================
# CORE PREDICTION ENGINE
# ==========================================

def predict_news(text):

    # Basic input validation
    if not isinstance(text, str):
        raise TypeError("Input must be a string.")

    text = text.strip()

    if not text:
        raise ValueError("News article cannot be empty.")

    # Load cached tokenizer and model
    tokenizer, model, device = load_model()

    # Count tokens before truncation
    original_tokens = tokenizer(
        text,
        truncation=False,
        verbose=False
    )

    original_token_count = len(
        original_tokens["input_ids"]
    )

    # Prepare model input
    inputs = tokenizer(
        text,
        truncation=True,
        padding="max_length",
        max_length=MAX_LENGTH,
        return_tensors="pt"
    )

    # Move tensors to configured device
    inputs = {
        key: value.to(device)
        for key, value in inputs.items()
    }

    # Perform inference
    with torch.inference_mode():

        outputs = model(**inputs)

        logits = outputs.logits

        probabilities = torch.softmax(
            logits,
            dim=1
        )

    # Determine predicted class
    predicted_class = torch.argmax(
        probabilities,
        dim=1
    ).item()

    predicted_label = model.config.id2label[
        predicted_class
    ]

    # Extract class probabilities
    real_probability = probabilities[0][0].item()

    fake_probability = probabilities[0][1].item()

    confidence = probabilities[0][
        predicted_class
    ].item()

    # Count actual processed tokens
    processed_token_count = int(
        inputs["attention_mask"].sum().item()
    )

    # Detect truncation
    truncated = original_token_count > MAX_LENGTH

    # Return prediction results
    return {
        "prediction": predicted_label,
        "predicted_class": predicted_class,
        "confidence": confidence,
        "real_probability": real_probability,
        "fake_probability": fake_probability,
        "original_token_count": original_token_count,
        "processed_token_count": processed_token_count,
        "truncated": truncated
    }


# ==========================================
# VALIDATED PREDICTION PIPELINE
# ==========================================

def predict_news_safe(text):

    # Validate and preprocess article
    validated = validate_news_input(text)

    # Generate model prediction
    result = predict_news(
        validated["cleaned_text"]
    )

    # Preserve preprocessing warnings
    warnings = validated["warnings"].copy()

    # Add truncation warning
    if result["truncated"]:
        warnings.append(
            f"The article exceeded {MAX_LENGTH} tokens. "
            "Only the first portion was analysed."
        )

    # Add low confidence warning
    if result["confidence"] < LOW_CONFIDENCE_THRESHOLD:
        warnings.append(
            "Low model confidence. The classification "
            "is uncertain and should not be relied upon."
        )

    # Add reliability disclaimer
    warnings.append(DISCLAIMER)

    # Attach article statistics
    result["word_count"] = validated["word_count"]

    result["ascii_ratio"] = validated["ascii_ratio"]

    result["warnings"] = warnings

    return result