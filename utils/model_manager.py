"""
ModelManager — centralised, single-load model registry.

Loads *both* the ASL (MobileNetV3Large) and ISL (EfficientNetB2) Keras models
exactly once during application startup.  All prediction paths obtain the
correct model by calling ``ModelManager.get_predictor(language)``.

Design goals
------------
* No per-frame / per-request model reloading.
* Both models are kept alive in memory for the entire session.
* Adding a third language requires only a new ``LANGUAGE_CONFIG`` entry in
  ``config.py`` — no changes here.
"""

from __future__ import annotations

import logging
import os
from typing import Dict, Optional

import config
from utils.predictor import SignLanguagePredictor

logger = logging.getLogger(__name__)


class ModelManager:
    """Singleton-style registry that owns every loaded sign-language model.

    Usage
    -----
    >>> manager = ModelManager()          # loads both models once
    >>> predictor = manager.get_predictor("ASL")
    >>> top_k = predictor.predict_top_k(preprocessed_tensor, k=5)

    Parameters
    ----------
    languages : list[str] | None
        Subset of language keys to pre-load (default: all keys in
        ``config.LANGUAGE_CONFIG``).  Each key must exist in
        ``config.LANGUAGE_CONFIG``.
    """

    def __init__(self, languages: Optional[list[str]] = None) -> None:
        self._predictors: Dict[str, SignLanguagePredictor] = {}
        self._load_errors: Dict[str, str] = {}

        targets = languages or list(config.LANGUAGE_CONFIG.keys())
        for lang in targets:
            self._load(lang)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _load(self, language: str) -> None:
        """Load a single language model and store the predictor."""
        if language in self._predictors:
            logger.info("ModelManager: '%s' model already loaded — skipping.", language)
            return

        lang_cfg = config.LANGUAGE_CONFIG.get(language)
        if lang_cfg is None:
            msg = f"Unknown language '{language}'. Available: {list(config.LANGUAGE_CONFIG.keys())}"
            logger.error(msg)
            self._load_errors[language] = msg
            return

        model_path = lang_cfg["model_path"]
        if not os.path.isfile(model_path):
            msg = f"Model file not found for '{language}': {model_path}"
            logger.error(msg)
            self._load_errors[language] = msg
            return

        try:
            logger.info("ModelManager: Loading '%s' model from %s …", language, model_path)
            predictor = SignLanguagePredictor(
                model_path=model_path,
                class_labels=lang_cfg["class_labels"],
                language=language,
            )
            self._predictors[language] = predictor
            logger.info(
                "ModelManager: '%s' model ready.  Output classes: %d",
                language,
                len(lang_cfg["class_labels"]),
            )
        except Exception as exc:
            msg = f"Failed to load '{language}' model: {exc}"
            logger.exception(msg)
            self._load_errors[language] = msg

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def get_predictor(self, language: str) -> SignLanguagePredictor:
        """Return the predictor for *language*.

        Raises
        ------
        RuntimeError
            If the model for *language* could not be loaded at startup.
        KeyError
            If *language* is not a recognised key.
        """
        if language in self._predictors:
            return self._predictors[language]
        if language in self._load_errors:
            raise RuntimeError(self._load_errors[language])
        raise KeyError(
            f"No predictor registered for language '{language}'. "
            f"Available: {self.available_languages}"
        )

    @property
    def available_languages(self) -> list[str]:
        """Languages whose models loaded successfully."""
        return list(self._predictors.keys())

    @property
    def failed_languages(self) -> Dict[str, str]:
        """Languages that failed to load, mapped to their error messages."""
        return dict(self._load_errors)

    @property
    def all_loaded(self) -> bool:
        """True only when every configured language model is loaded."""
        return len(self._load_errors) == 0 and len(self._predictors) == len(
            config.LANGUAGE_CONFIG
        )

    def is_loaded(self, language: str) -> bool:
        """Return True if *language* model is ready for inference."""
        return language in self._predictors
