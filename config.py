"""
Central configuration for the AI Sign Language Interpreter.
All tuneable parameters live here so no magic numbers leak into business logic.
"""

import os

# ──────────────────────────────────────────────
# Paths
# ──────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "trained_model", "asl_model_final.keras")
TEMP_DIR = os.path.join(BASE_DIR, "temp")
ASSETS_DIR = os.path.join(BASE_DIR, "assets")
HAND_MODEL_PATH = os.path.join(ASSETS_DIR, "hand_landmarker.task")
CAPTURES_DIR = os.path.join(BASE_DIR, "captures")
VIDEOS_DIR = os.path.join(BASE_DIR, "videos")
EXPORTS_DIR = os.path.join(BASE_DIR, "exports")

# Ensure required directories exist
for _dir in [TEMP_DIR, CAPTURES_DIR, VIDEOS_DIR, EXPORTS_DIR]:
    os.makedirs(_dir, exist_ok=True)

# ──────────────────────────────────────────────
# Language Identifiers
# ──────────────────────────────────────────────
LANG_ASL = "ASL"
LANG_ISL = "ISL"

SUPPORTED_LANGUAGES = [LANG_ASL, LANG_ISL]

# ──────────────────────────────────────────────
# ASL Model Configuration
# ──────────────────────────────────────────────
ASL_MODEL_PATH = os.path.join(BASE_DIR, "trained_model", "asl_model_final.keras")
ASL_INPUT_SIZE = (224, 224)
ASL_BACKBONE = "MobileNetV3Large"
ASL_VALIDATION_ACCURACY = 93.4

# Standard ASL alphabet dataset label ordering:
# 0-25 → A-Z, 26 → del, 27 → nothing, 28 → space
ASL_CLASS_LABELS = [
    "A", "B", "C", "D", "E", "F", "G", "H", "I", "J",
    "K", "L", "M", "N", "O", "P", "Q", "R", "S", "T",
    "U", "V", "W", "X", "Y", "Z", "del", "nothing", "space",
]

# ──────────────────────────────────────────────
# ISL Model Configuration
# ──────────────────────────────────────────────
ISL_MODEL_PATH = os.path.join(BASE_DIR, "trained_model", "isl_model_final.keras")
ISL_INPUT_SIZE = (260, 260)
ISL_BACKBONE = "EfficientNetB2"
ISL_VALIDATION_ACCURACY = 97.5

# ISL class labels (A-Z)
ISL_CLASS_LABELS = [
    "A", "B", "C", "D", "E", "F", "G", "H", "I", "J",
    "K", "L", "M", "N", "O", "P", "Q", "R", "S", "T",
    "U", "V", "W", "X", "Y", "Z",
]

# ──────────────────────────────────────────────
# Language → Config Mapping (for extensibility)
# ──────────────────────────────────────────────
LANGUAGE_CONFIG = {
    LANG_ASL: {
        "model_path":          ASL_MODEL_PATH,
        "input_size":          ASL_INPUT_SIZE,
        "class_labels":        ASL_CLASS_LABELS,
        "backbone":            ASL_BACKBONE,
        "validation_accuracy": ASL_VALIDATION_ACCURACY,
        "preprocessing":       "mobilenet_v3",   # key consumed by preprocessing.py
        "max_hands":           1,
    },
    LANG_ISL: {
        "model_path":          ISL_MODEL_PATH,
        "input_size":          ISL_INPUT_SIZE,
        "class_labels":        ISL_CLASS_LABELS,
        "backbone":            ISL_BACKBONE,
        "validation_accuracy": ISL_VALIDATION_ACCURACY,
        "preprocessing":       "efficientnet",   # key consumed by preprocessing.py
        "max_hands":           2,
    },
}

# ──────────────────────────────────────────────
# Legacy aliases (keep backward compatibility)
# ──────────────────────────────────────────────
INPUT_SIZE = ASL_INPUT_SIZE
NUM_CLASSES = len(ASL_CLASS_LABELS)
CLASS_LABELS = ASL_CLASS_LABELS

# ──────────────────────────────────────────────
# Prediction
# ──────────────────────────────────────────────
DEFAULT_CONFIDENCE_THRESHOLD = 0.90
STABILIZATION_WINDOW = 5          # frames for majority voting
DUPLICATE_COOLDOWN_FRAMES = 10    # min frames before same letter re-appends

# ──────────────────────────────────────────────
# Hand Detection (MediaPipe)
# ──────────────────────────────────────────────
MAX_NUM_HANDS = 1
MIN_DETECTION_CONFIDENCE = 0.7
MIN_TRACKING_CONFIDENCE = 0.5
ROI_PADDING = 40                  # pixels around bounding box

# ──────────────────────────────────────────────
# Groq API  (LLM sentence correction)
# ──────────────────────────────────────────────
GROQ_API_KEY = os.environ.get("GROQ_API_KEY", "")      # ← set GROQ_API_KEY environment variable or paste your Groq API key here
GROQ_BASE_URL = "https://api.groq.com/openai/v1"
GROQ_MODEL = "llama-3.1-8b-instant"
GROQ_MAX_TOKENS = 256
GROQ_TIMEOUT = 15                 # seconds



# ──────────────────────────────────────────────
# Text-to-Speech
# ──────────────────────────────────────────────
TTS_RATE = 160                    # words per minute
TTS_VOLUME = 1.0                  # 0.0 – 1.0

# ──────────────────────────────────────────────
# UI
# ──────────────────────────────────────────────
APP_TITLE = "AI Sign Language Interpreter"
PAGE_ICON = "🤟"
CAMERA_INDEX = 0
