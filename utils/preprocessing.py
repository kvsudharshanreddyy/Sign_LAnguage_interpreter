"""
Image preprocessing pipelines for sign-language inference.

Each sign-language model requires its own preprocessing pipeline:

ASL  (MobileNetV3Large, 224×224)
    tf.keras.applications.mobilenet_v3.preprocess_input
    Scales pixel values to [-1, 1].

ISL  (EfficientNetB2, 260×260)
    tf.keras.applications.efficientnet.preprocess_input
    Scales pixel values to [-1, 1] using EfficientNet normalisation.

Public API
----------
preprocess_for_model(image, target_size)
    Legacy / ASL-specific entry point — uses MobileNetV3 preprocessing.
    Preserved for backward compatibility.

preprocess_for_language(image, language)
    Language-aware entry point — selects the correct pipeline automatically.
    This is the preferred function for all new call-sites.
"""

from __future__ import annotations

import logging

import cv2
import numpy as np
import tensorflow as tf

import config

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _resize(rgb: np.ndarray, target_size: tuple[int, int]) -> np.ndarray:
    """Resize *rgb* to *target_size* using the best interpolation method."""
    h, w = rgb.shape[:2]
    if (h, w) == target_size:
        return rgb
    interp = cv2.INTER_AREA if (h > target_size[0] or w > target_size[1]) else cv2.INTER_CUBIC
    return cv2.resize(rgb, target_size, interpolation=interp)


def _to_rgb(image: np.ndarray) -> np.ndarray:
    """Convert a BGR OpenCV image to RGB."""
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


# ---------------------------------------------------------------------------
# Language-aware preprocessing (preferred public API)
# ---------------------------------------------------------------------------

def preprocess_for_language(
    image: np.ndarray | list[np.ndarray],
    language: str,
) -> np.ndarray:
    """Convert a BGR OpenCV image to a batch-ready tensor for the given language model.

    The correct input size and normalisation function are looked up from
    ``config.LANGUAGE_CONFIG`` so this function never needs to be changed when
    a new language is added — only ``config.py`` does.

    Parameters
    ----------
    image : np.ndarray
        Raw BGR image (any resolution).
    language : str
        One of the keys in ``config.LANGUAGE_CONFIG`` (e.g. ``"ASL"``, ``"ISL"``).

    Returns
    -------
    np.ndarray
        Float32 array shaped ``(1, H, W, 3)`` ready for ``model.predict``.

    Raises
    ------
    ValueError
        If *image* is empty or *language* is unknown.
    """
    if isinstance(image, list):
        if len(image) == 0:
            raise ValueError("Cannot preprocess an empty image list.")
        elif len(image) == 1:
            img = image[0]
        else:
            # Combine the first two ROIs horizontally
            img1, img2 = image[0], image[1]
            h1, w1 = img1.shape[:2]
            h2, w2 = img2.shape[:2]
            target_h = max(h1, h2)
            
            # Pad images to have the same height
            if h1 < target_h:
                img1 = cv2.copyMakeBorder(img1, 0, target_h - h1, 0, 0, cv2.BORDER_CONSTANT, value=[0, 0, 0])
            if h2 < target_h:
                img2 = cv2.copyMakeBorder(img2, 0, target_h - h2, 0, 0, cv2.BORDER_CONSTANT, value=[0, 0, 0])
                
            img = np.concatenate((img1, img2), axis=1)
    else:
        img = image

    if img is None or img.size == 0:
        raise ValueError("Cannot preprocess an empty image.")

    lang_cfg = config.LANGUAGE_CONFIG.get(language)
    if lang_cfg is None:
        raise ValueError(
            f"Unknown language '{language}'. "
            f"Supported: {list(config.LANGUAGE_CONFIG.keys())}"
        )

    target_size: tuple[int, int] = lang_cfg["input_size"]
    preprocessing_key: str = lang_cfg["preprocessing"]

    rgb = _to_rgb(img)
    resized = _resize(rgb, target_size)
    img_float = resized.astype(np.float32)

    if preprocessing_key == "mobilenet_v3":
        preprocessed = tf.keras.applications.mobilenet_v3.preprocess_input(img_float)
    elif preprocessing_key == "efficientnet":
        preprocessed = tf.keras.applications.efficientnet.preprocess_input(img_float)
    else:
        raise ValueError(
            f"Unknown preprocessing key '{preprocessing_key}' for language '{language}'."
        )

    return np.expand_dims(preprocessed, axis=0)


# ---------------------------------------------------------------------------
# Legacy / ASL-specific entry point (backward compatibility)
# ---------------------------------------------------------------------------

def preprocess_for_model(
    image: np.ndarray,
    target_size: tuple[int, int] = (224, 224),
) -> np.ndarray:
    """Convert a BGR OpenCV image into a batch-ready tensor for MobileNetV3Large.

    .. deprecated::
        Prefer ``preprocess_for_language(image, language)`` for language-aware
        preprocessing.  This function always uses MobileNetV3 normalisation and
        is retained for backward compatibility with existing ASL code paths.

    Steps
    -----
    1. BGR → RGB.
    2. Resize to *target_size*.
    3. Cast to float32.
    4. Apply ``mobilenet_v3.preprocess_input`` (scales pixels to [-1, 1]).
    5. Expand to batch dimension ``(1, H, W, 3)``.

    Parameters
    ----------
    image : np.ndarray
        Raw BGR image (any resolution).
    target_size : tuple[int, int]
        Spatial dimensions the model expects, default ``(224, 224)``.

    Returns
    -------
    np.ndarray
        Float32 array shaped ``(1, target_size[0], target_size[1], 3)``.
    """
    if image is None or image.size == 0:
        logger.warning("preprocess_for_model received an empty image.")
        raise ValueError("Cannot preprocess an empty image.")

    rgb = _to_rgb(image)
    resized = _resize(rgb, target_size)
    img_float = resized.astype(np.float32)
    preprocessed = tf.keras.applications.mobilenet_v3.preprocess_input(img_float)
    return np.expand_dims(preprocessed, axis=0)
