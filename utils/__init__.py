"""Utility package for the AI Sign Language Interpreter."""

from utils.hand_detector import HandDetector
from utils.predictor import ASLPredictor, SignLanguagePredictor
from utils.model_manager import ModelManager
from utils.model_evaluator import (
    get_model_metrics, 
    load_training_history,
    load_confusion_data,
    generate_confusion_data
)
from utils.sentence_builder import SentenceBuilder
from utils.llm import correct_sentence
from utils.tts import TextToSpeech
from utils.preprocessing import preprocess_for_model, preprocess_for_language
from utils.helper import PredictionStabilizer, FPSCounter, draw_hand_overlay

__all__ = [
    "HandDetector",
    # Predictors
    "SignLanguagePredictor",
    "ASLPredictor",          # backward-compat alias
    # Model registry
    "ModelManager",
    # Model evaluation
    "get_model_metrics",
    "load_training_history",
    "load_confusion_data",
    "generate_confusion_data",
    # Utilities
    "SentenceBuilder",
    "correct_sentence",
    "TextToSpeech",
    # Preprocessing
    "preprocess_for_model",          # legacy / ASL-specific
    "preprocess_for_language",       # language-aware (preferred)
    # Helpers
    "PredictionStabilizer",
    "FPSCounter",
    "draw_hand_overlay",
]
