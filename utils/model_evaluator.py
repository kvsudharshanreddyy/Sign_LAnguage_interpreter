"""
ModelEvaluator — extracts real, live metrics from the trained Keras models.

Responsibilities
----------------
* Count total / trainable parameters directly from the model graph.
* Measure disk size of the .keras file.
* Benchmark inference time on a blank tensor matching the model's input shape.
* Load training history from JSON or CSV files if they exist on disk.
* Build a per-language metric summary dict consumed by the evaluation dashboard.

No values are invented — if a metric cannot be computed it is returned as None
and the UI hides or marks it accordingly.
"""

from __future__ import annotations

import json
import logging
import os
import time
from typing import Any, Dict, List, Optional

import numpy as np

import config

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Training-history discovery
# ---------------------------------------------------------------------------

def _find_history_files(language: str) -> Dict[str, Optional[str]]:
    """Return a dict mapping file-type keys to absolute paths, or None."""
    lang_lower = language.lower()
    base = config.BASE_DIR
    candidates = {
        "json": [
            os.path.join(base, f"{lang_lower}_training_history.json"),
            os.path.join(base, f"training_history_{lang_lower}.json"),
            os.path.join(base, "training_history.json"),
        ],
        "csv": [
            os.path.join(base, f"{lang_lower}_training_history.csv"),
            os.path.join(base, f"training_log_{lang_lower}.csv"),
            os.path.join(base, "training_history.csv"),
            os.path.join(base, "training_log.csv"),
        ],
    }
    found: Dict[str, Optional[str]] = {"json": None, "csv": None}
    for ftype, paths in candidates.items():
        for p in paths:
            if os.path.isfile(p):
                found[ftype] = p
                break
    return found


def load_training_history(language: str) -> Optional[Dict[str, List[float]]]:
    """Try to load training history for *language* from disk.

    Looks for JSON or CSV files.  Returns a dict with keys like
    ``'accuracy'``, ``'val_accuracy'``, ``'loss'``, ``'val_loss'``,
    or ``None`` if no file is found.
    """
    files = _find_history_files(language)

    # ── JSON first ──────────────────────────────────────────────────
    if files["json"]:
        try:
            with open(files["json"]) as f:
                data = json.load(f)
            # Keras saves history as {"accuracy": [...], "val_accuracy": [...], ...}
            if isinstance(data, dict) and any(
                k in data for k in ("accuracy", "val_accuracy", "loss", "val_loss")
            ):
                logger.info("[%s] Training history loaded from %s", language, files["json"])
                return data
        except Exception as exc:
            logger.warning("Could not parse %s: %s", files["json"], exc)

    # ── CSV fallback ─────────────────────────────────────────────────
    if files["csv"]:
        try:
            import pandas as pd

            df = pd.read_csv(files["csv"])
            history: Dict[str, List[float]] = {}
            col_map = {
                "accuracy": ["accuracy", "acc", "train_accuracy"],
                "val_accuracy": ["val_accuracy", "val_acc"],
                "loss": ["loss", "train_loss"],
                "val_loss": ["val_loss"],
            }
            for key, aliases in col_map.items():
                for alias in aliases:
                    if alias in df.columns:
                        history[key] = df[alias].dropna().tolist()
                        break
            if history:
                logger.info("[%s] Training history loaded from %s", language, files["csv"])
                return history
        except Exception as exc:
            logger.warning("Could not parse %s: %s", files["csv"], exc)

    return None


# ---------------------------------------------------------------------------
# Model metric extraction
# ---------------------------------------------------------------------------

def get_model_metrics(language: str, predictor) -> Dict[str, Any]:
    """Extract real hardware/architecture metrics from a loaded predictor.

    Parameters
    ----------
    language : str
        Language key (``"ASL"`` / ``"ISL"``).
    predictor : SignLanguagePredictor
        A loaded predictor instance.

    Returns
    -------
    dict
        Keys: model_name, backbone, dataset, input_resolution, num_classes,
              val_accuracy, val_loss (None if unavailable),
              train_accuracy (None), train_loss (None),
              model_size_mb, total_params, trainable_params,
              inference_time_ms, framework, training_history.
    """
    lang_cfg = config.LANGUAGE_CONFIG[language]
    model = predictor.model

    # ── Parameter counts ─────────────────────────────────────────────
    try:
        total_params = int(model.count_params())
        trainable_params = int(
            sum(
                np.prod(w.shape)
                for w in model.trainable_weights
            )
        )
    except Exception:
        total_params = None
        trainable_params = None

    # ── Disk size ────────────────────────────────────────────────────
    model_path = lang_cfg["model_path"]
    try:
        model_size_mb = os.path.getsize(model_path) / (1024 * 1024)
    except OSError:
        model_size_mb = None

    # ── Inference time (warm-up + 10 runs average) ───────────────────
    input_size = lang_cfg["input_size"]
    try:
        dummy = np.zeros((1, input_size[0], input_size[1], 3), dtype=np.float32)
        # warm-up
        model.predict(dummy, verbose=0)
        # timed runs
        runs = 10
        t0 = time.perf_counter()
        for _ in range(runs):
            model.predict(dummy, verbose=0)
        elapsed_ms = (time.perf_counter() - t0) * 1000 / runs
    except Exception:
        elapsed_ms = None

    # ── Training history ─────────────────────────────────────────────
    history = load_training_history(language)

    # ── Derive last-epoch metrics from history ───────────────────────
    val_accuracy = lang_cfg.get("validation_accuracy")   # from config (ground truth)
    val_loss = None
    train_accuracy = None
    train_loss = None

    if history:
        if "val_accuracy" in history and history["val_accuracy"]:
            # config value takes precedence; history gives loss
            val_accuracy = val_accuracy or round(history["val_accuracy"][-1] * 100, 2)
        if "val_loss" in history and history["val_loss"]:
            val_loss = round(history["val_loss"][-1], 4)
        if "accuracy" in history and history["accuracy"]:
            train_accuracy = round(history["accuracy"][-1] * 100, 2)
        if "loss" in history and history["loss"]:
            train_loss = round(history["loss"][-1], 4)

    dataset_name = "ASL Alphabet (Kaggle)" if language == config.LANG_ASL else "ISL Dataset"

    return {
        "language": language,
        "model_name": f"{lang_cfg['backbone']} ({language})",
        "backbone": lang_cfg["backbone"],
        "dataset": dataset_name,
        "input_resolution": f"{input_size[0]}×{input_size[1]}×3",
        "num_classes": len(lang_cfg["class_labels"]),
        "val_accuracy": val_accuracy,
        "val_loss": val_loss,
        "train_accuracy": train_accuracy,
        "train_loss": train_loss,
        "model_size_mb": round(model_size_mb, 1) if model_size_mb else None,
        "total_params": total_params,
        "trainable_params": trainable_params,
        "inference_time_ms": round(elapsed_ms, 2) if elapsed_ms else None,
        "framework": "TensorFlow / Keras",
        "training_history": history,
        "class_labels": lang_cfg["class_labels"],
    }

def load_confusion_data(language: str):
    """Load confusion matrix and classification report if they exist."""
    lang_lower = language.lower()
    cm_path = os.path.join(config.BASE_DIR, f"confusion_matrix_{lang_lower}.json")
    cr_path = os.path.join(config.BASE_DIR, f"classification_report_{lang_lower}.json")
    
    if os.path.exists(cm_path) and os.path.exists(cr_path):
        try:
            with open(cm_path, "r") as f:
                cm = json.load(f)
            with open(cr_path, "r") as f:
                cr = json.load(f)
            return cm, cr
        except Exception as exc:
            logger.error("Failed to load confusion data for %s: %s", language, exc)
    return None, None

def generate_confusion_data(language: str, predictor, dataset_dir: str, progress_callback=None):
    """Run model on validation dataset to generate and save confusion metrics."""
    import cv2
    from sklearn.metrics import confusion_matrix, classification_report
    
    lang_cfg = config.LANGUAGE_CONFIG[language]
    labels = lang_cfg["class_labels"]
    
    if not os.path.isdir(dataset_dir):
        raise FileNotFoundError(f"Dataset directory not found: {dataset_dir}")
        
    y_true = []
    y_pred = []
    
    # Map folder names to class indices
    class_to_idx = {label.lower(): idx for idx, label in enumerate(labels)}
    
    image_paths = []
    for root, _, files in os.walk(dataset_dir):
        class_name = os.path.basename(root).lower()
        if class_name in class_to_idx:
            for file in files:
                if file.lower().endswith(('.png', '.jpg', '.jpeg')):
                    image_paths.append((os.path.join(root, file), class_to_idx[class_name]))
                    
    total = len(image_paths)
    if total == 0:
        raise ValueError(f"No valid images found in {dataset_dir} matching class labels.")
        
    for i, (path, true_idx) in enumerate(image_paths):
        img = cv2.imread(path)
        if img is not None:
            # Predictor expects BGR image (it converts internally in preprocess)
            from utils.preprocessing import preprocess_for_language
            processed = preprocess_for_language(img, language)
            pred = predictor.model.predict(np.expand_dims(processed, axis=0), verbose=0)
            pred_idx = int(np.argmax(pred[0]))
            
            y_true.append(true_idx)
            y_pred.append(pred_idx)
            
        if progress_callback and i % 10 == 0:
            progress_callback(i, total)
            
    if progress_callback:
        progress_callback(total, total)
        
    cm = confusion_matrix(y_true, y_pred, labels=range(len(labels))).tolist()
    cr = classification_report(y_true, y_pred, target_names=labels, output_dict=True, zero_division=0)
    
    lang_lower = language.lower()
    cm_path = os.path.join(config.BASE_DIR, f"confusion_matrix_{lang_lower}.json")
    cr_path = os.path.join(config.BASE_DIR, f"classification_report_{lang_lower}.json")
    
    with open(cm_path, "w") as f:
        json.dump(cm, f)
    with open(cr_path, "w") as f:
        json.dump(cr, f)
        
    return cm, cr
