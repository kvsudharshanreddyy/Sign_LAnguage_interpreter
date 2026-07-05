"""
Sign-language letter predictor.

Loads a Keras model *once* and exposes ``predict`` / ``predict_top_k`` methods
that return the top-1 and top-K class labels with confidences.

The class is language-agnostic: the same code handles both the ASL
(MobileNetV3Large) and ISL (EfficientNetB2) models.  The correct model and
class-label list are injected at construction time by ``ModelManager``.

Backward-compatibility alias
-----------------------------
``ASLPredictor`` is preserved as an alias for code that still references it
directly (e.g., legacy imports in app.py during transition).
"""

import logging
import os
from typing import Optional

import numpy as np
import tensorflow as tf

import config

logger = logging.getLogger(__name__)


class SignLanguagePredictor:
    """Wraps a pre-trained Keras sign-language model.

    The model is loaded at construction time and kept in memory for the
    lifetime of the application — no per-frame reloading.

    Parameters
    ----------
    model_path : str
        Path to the ``.keras`` saved model file.
    class_labels : list[str]
        Ordered list of class names matching the model's output indices.
    language : str
        Human-readable language tag (e.g. "ASL", "ISL") used only for logging.
    """

    def __init__(
        self,
        model_path: str = config.ASL_MODEL_PATH,
        class_labels: Optional[list[str]] = None,
        language: str = config.LANG_ASL,
    ):
        self.language = language
        self.class_labels = class_labels or config.ASL_CLASS_LABELS
        self.model: Optional[tf.keras.Model] = None
        self._load_model(model_path)

    def _load_model(self, model_path: str) -> None:
        """Load the Keras model from disk."""
        if not os.path.isfile(model_path):
            logger.error("Model file not found: %s", model_path)
            raise FileNotFoundError(
                f"Trained model not found at '{model_path}'. "
                "Ensure the file exists inside the trained_model/ directory."
            )
        logger.info("[%s] Loading model from %s …", self.language, model_path)
        self.model = tf.keras.models.load_model(model_path)
        logger.info(
            "[%s] Model loaded successfully. Output shape: %s",
            self.language,
            self.model.output_shape,
        )

    def predict(self, preprocessed: np.ndarray) -> tuple[str, float]:
        """Run inference on a single preprocessed image batch.

        Parameters
        ----------
        preprocessed : np.ndarray
            Array of shape ``(1, H, W, 3)`` produced by
            ``preprocessing.preprocess_for_model``.

        Returns
        -------
        tuple[str, float]
            ``(predicted_label, confidence)`` where *confidence* is in [0, 1].
        """
        predictions = self.model.predict(preprocessed, verbose=0)
        class_idx = int(np.argmax(predictions[0]))
        confidence = float(predictions[0][class_idx])

        if class_idx < len(self.class_labels):
            label = self.class_labels[class_idx]
        else:
            label = f"class_{class_idx}"
            logger.warning(
                "[%s] Predicted index %d exceeds label list length %d.",
                self.language,
                class_idx,
                len(self.class_labels),
            )

        return label, confidence

    def predict_top_k(self, preprocessed: np.ndarray, k: int = 5) -> list[tuple[str, float]]:
        """Run inference and return the top-K predictions.

        Parameters
        ----------
        preprocessed : np.ndarray
            Array of shape ``(1, H, W, 3)``.
        k : int
            Number of top predictions to return.

        Returns
        -------
        list[tuple[str, float]]
            List of ``(predicted_label, confidence)`` sorted by confidence descending.
        """
        predictions = self.model.predict(preprocessed, verbose=0)[0]
        # Clamp k so we never exceed the number of classes
        k = min(k, len(predictions))
        top_k_idx = np.argsort(predictions)[-k:][::-1]

        results = []
        for idx in top_k_idx:
            if idx < len(self.class_labels):
                label = self.class_labels[idx]
            else:
                label = f"class_{idx}"
            results.append((label, float(predictions[idx])))

        return results

    @property
    def is_loaded(self) -> bool:
        """Return True when the Keras model is ready for inference."""
        return self.model is not None


# ---------------------------------------------------------------------------
# Backward-compatibility alias
# ---------------------------------------------------------------------------
class ASLPredictor(SignLanguagePredictor):
    """Legacy alias for ``SignLanguagePredictor`` pre-configured for ASL.

    Existing code that imports ``ASLPredictor`` continues to work without
    modification.  New code should use ``ModelManager`` instead.
    """

    def __init__(
        self,
        model_path: str = config.ASL_MODEL_PATH,
        class_labels: Optional[list[str]] = None,
    ):
        super().__init__(
            model_path=model_path,
            class_labels=class_labels or config.ASL_CLASS_LABELS,
            language=config.LANG_ASL,
        )
