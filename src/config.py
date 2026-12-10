from pathlib import Path


# ==========================================
# PROJECT CONFIGURATION
# ==========================================

APP_NAME = "NewsLens"

APP_VERSION = "1.0.0"

APP_DESCRIPTION = "AI-powered news classification using DistilBERT"


# ==========================================
# PROJECT PATHS
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

ASSETS_DIR = PROJECT_ROOT / "assets"

CSS_PATH = ASSETS_DIR / "style.css"


# ==========================================
# MODEL CONFIGURATION
# ==========================================

MODEL_ID = "sukh0i57/fake-news-distilbert-robust"

MODEL_REVISION = "6626e323e169a390330e29e9033fc97a0f5bf7c8"

MODEL_ARCHITECTURE = "distilbert"

EXPECTED_PARAMETERS = 66_955_010

EXPECTED_VOCAB_SIZE = 30_522

NUM_LABELS = 2

DEVICE = "cpu"

MAX_LENGTH = 256

LABEL_MAPPING = {
    0: "REAL",
    1: "FAKE"
}


# ==========================================
# INPUT VALIDATION
# ==========================================

MIN_WORDS = 10

MAX_CHARACTERS = 100_000

MAX_HEADLINE_CHARACTERS = 500

MIN_ASCII_RATIO = 0.90


# ==========================================
# PREDICTION CONFIGURATION
# ==========================================

LOW_CONFIDENCE_THRESHOLD = 0.70


# ==========================================
# APPLICATION INFORMATION
# ==========================================

GITHUB_URL = (
    "https://github.com/sukh0i57/"
    "fake-news-detection-distilbert"
)

HUGGING_FACE_URL = (
    f"https://huggingface.co/{MODEL_ID}"
)


# ==========================================
# RESEARCH METRICS
# ==========================================

BASELINE_ACCURACY = 0.9851

ORIGINAL_VALIDATION_ACCURACY = 0.999353

EXTERNAL_ACCURACY = 0.6535

EXTERNAL_WEIGHTED_F1 = 0.6153

EXTERNAL_TEST_SAMPLES = 27_196

COLAB_AUTOMATED_TESTS_PASSED = 36


# ==========================================
# RELIABILITY DISCLAIMER
# ==========================================

DISCLAIMER = (
    "This prediction is based on learned text patterns "
    "and is not independent fact-checking. "
    "Results should not be treated as proof that "
    "an article is factually true or false."
)