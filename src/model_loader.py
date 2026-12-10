from functools import lru_cache

import torch

from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification
)

from src.config import (
    MODEL_ID,
    MODEL_REVISION,
    MODEL_ARCHITECTURE,
    EXPECTED_PARAMETERS,
    EXPECTED_VOCAB_SIZE,
    NUM_LABELS,
    LABEL_MAPPING,
    DEVICE,
    MAX_LENGTH
)


# ==========================================
# MODEL VALIDATION
# ==========================================

def validate_model(tokenizer, model):

    if model.config.model_type != MODEL_ARCHITECTURE:
        raise RuntimeError("Unexpected model architecture.")

    if model.config.num_labels != NUM_LABELS:
        raise RuntimeError("Incorrect number of labels.")

    if model.config.id2label != LABEL_MAPPING:
        raise RuntimeError("Incorrect model label mapping.")

    if tokenizer.vocab_size != EXPECTED_VOCAB_SIZE:
        raise RuntimeError("Unexpected tokenizer vocabulary size.")

    parameter_count = sum(
        parameter.numel()
        for parameter in model.parameters()
    )

    if parameter_count != EXPECTED_PARAMETERS:
        raise RuntimeError("Unexpected model parameter count.")

    if model.config.max_position_embeddings < MAX_LENGTH:
        raise RuntimeError("Model token capacity is insufficient.")

    if next(model.parameters()).device.type != DEVICE:
        raise RuntimeError("Model loaded on an incorrect device.")

    if model.training:
        raise RuntimeError("Model is not in evaluation mode.")

    return True


# ==========================================
# MODEL LOADING
# ==========================================

@lru_cache(maxsize=1)
def load_model():

    device = torch.device(DEVICE)

    print("Loading NewsLens model...")
    print(f"Repository: {MODEL_ID}")
    print(f"Revision: {MODEL_REVISION}")
    print(f"Device: {device}")

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_ID,
        revision=MODEL_REVISION,
        token=False,
        trust_remote_code=False
    )

    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_ID,
        revision=MODEL_REVISION,
        token=False,
        trust_remote_code=False,
        use_safetensors=True
    )

    model = model.to(device)

    model.eval()

    validate_model(tokenizer, model)

    print("Model validation successful.")
    print("NewsLens model loaded successfully.")

    return tokenizer, model, device