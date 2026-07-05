"""
Helper utilities shared across modules.

* **PredictionStabilizer** – majority-vote filter over a sliding window.
* **FPSCounter** – lightweight rolling FPS tracker.
* **draw_hand_overlay** – renders bounding box + landmarks on a frame.
"""

import logging
import time
from collections import Counter, deque
from typing import Optional

import cv2
import numpy as np

import config

logger = logging.getLogger(__name__)

# ────────────────────────────────────────────────────────────────────
#  Prediction Stabilizer
# ────────────────────────────────────────────────────────────────────


class PredictionStabilizer:
    """Majority-vote filter that smooths jittery per-frame predictions.

    The stabilizer maintains a fixed-size sliding window of recent
    predictions.  A letter is returned only when it holds a strict
    majority within that window; otherwise ``None`` signals that the
    prediction is still unstable.

    Parameters
    ----------
    window_size : int
        Number of frames to consider for the majority vote.
    """

    def __init__(self, window_size: int = config.STABILIZATION_WINDOW):
        self._window: deque[str] = deque(maxlen=window_size)
        self._window_size = window_size

    def add_prediction(self, letter: str) -> Optional[str]:
        """Push a new prediction and return the stable letter (or None).

        A letter is considered *stable* when it appears in more than half
        of the sliding window.
        """
        self._window.append(letter)
        if len(self._window) < self._window_size:
            return None

        counter = Counter(self._window)
        most_common_letter, count = counter.most_common(1)[0]

        if count > self._window_size // 2:
            return most_common_letter
        return None

    def clear(self) -> None:
        """Reset the sliding window."""
        self._window.clear()

    @property
    def history(self) -> list[str]:
        """Return the current window contents as a plain list."""
        return list(self._window)


# ────────────────────────────────────────────────────────────────────
#  FPS Counter
# ────────────────────────────────────────────────────────────────────


class FPSCounter:
    """Simple rolling-average FPS tracker.

    Parameters
    ----------
    avg_over : int
        Number of recent frame timestamps to average.
    """

    def __init__(self, avg_over: int = 30):
        self._timestamps: deque[float] = deque(maxlen=avg_over)

    def tick(self) -> float:
        """Record a frame tick and return the current FPS."""
        now = time.perf_counter()
        self._timestamps.append(now)
        if len(self._timestamps) < 2:
            return 0.0
        elapsed = self._timestamps[-1] - self._timestamps[0]
        if elapsed <= 0:
            return 0.0
        return (len(self._timestamps) - 1) / elapsed


# ────────────────────────────────────────────────────────────────────
#  Drawing helpers
# ────────────────────────────────────────────────────────────────────

# MediaPipe hand connections (pairs of landmark indices to draw lines between)
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),          # Thumb
    (0, 5), (5, 6), (6, 7), (7, 8),          # Index
    (0, 9), (9, 10), (10, 11), (11, 12),     # Middle
    (0, 13), (13, 14), (14, 15), (15, 16),   # Ring
    (0, 17), (17, 18), (18, 19), (19, 20),   # Pinky
    (5, 9), (9, 13), (13, 17),               # Palm
]

# Colour palette (BGR)
BBOX_COLOR = (0, 255, 128)         # bright green
LANDMARK_COLOR = (255, 100, 50)    # coral-blue
CONNECTION_COLOR = (200, 200, 0)   # cyan-ish
TEXT_BG_COLOR = (30, 30, 30)       # near-black
TEXT_FG_COLOR = (0, 255, 200)      # mint


def draw_hand_overlay(
    frame: np.ndarray,
    bbox: tuple[int, int, int, int],
    landmark_pixels: list[tuple[int, int]],
    label: str = "",
    confidence: float = 0.0,
    handedness: str = "",
) -> np.ndarray:
    """Draw bounding box, landmarks, connections, and prediction text.

    Modifies *frame* **in place** and also returns it for convenience.
    """
    x, y, w, h = bbox

    # Base Glow (thick, slightly darker)
    cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 150, 80), 6)
    # Core Bounding box
    cv2.rectangle(frame, (x, y), (x + w, y + h), BBOX_COLOR, 2)

    # Connections with soft glow
    for i, j in HAND_CONNECTIONS:
        if i < len(landmark_pixels) and j < len(landmark_pixels):
            cv2.line(frame, landmark_pixels[i], landmark_pixels[j], (100, 100, 0), 4) # Glow
            cv2.line(frame, landmark_pixels[i], landmark_pixels[j], CONNECTION_COLOR, 2) # Core

    # Landmark dots (premium look with glow)
    for px, py in landmark_pixels:
        cv2.circle(frame, (px, py), 7, (150, 50, 20), -1) # Glow
        cv2.circle(frame, (px, py), 4, LANDMARK_COLOR, -1)
        cv2.circle(frame, (px, py), 4, (255, 255, 255), 1)

    # Prediction label
    if label or handedness:
        parts = []
        if handedness:
            parts.append(f"[{handedness}]")
        if label:
            parts.append(f"{label} {confidence * 100:.1f}%")
        text = " ".join(parts)
        
        font = cv2.FONT_HERSHEY_SIMPLEX
        scale = 0.7
        thickness = 2
        (tw, th), baseline = cv2.getTextSize(text, font, scale, thickness)
        tx, ty = x, y - 12
        if ty - th < 0:
            ty = y + h + th + 12

        cv2.rectangle(frame, (tx - 4, ty - th - 8), (tx + tw + 4, ty + 4), TEXT_BG_COLOR, -1)
        cv2.putText(frame, text, (tx, ty - 4), font, scale, TEXT_FG_COLOR, thickness, cv2.LINE_AA)

    return frame

# ────────────────────────────────────────────────────────────────────
#  System Monitor
# ────────────────────────────────────────────────────────────────────

try:
    import psutil
except ImportError:
    psutil = None

class SystemMonitor:
    """Tracks CPU and RAM usage for analytics dashboard."""
    
    @staticmethod
    def get_metrics() -> dict:
        if not psutil:
            return {"cpu_percent": 0.0, "ram_percent": 0.0, "ram_used_gb": 0.0}
            
        return {
            "cpu_percent": psutil.cpu_percent(interval=None),
            "ram_percent": psutil.virtual_memory().percent,
            "ram_used_gb": psutil.virtual_memory().used / (1024**3),
        }
