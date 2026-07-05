"""
Hand detection using MediaPipe Hand Landmarker (Tasks API).

Provides bounding-box extraction, ROI cropping with safe padding,
and 21-landmark coordinate retrieval for a single hand.
"""

import logging
import os
from dataclasses import dataclass
from typing import Optional

import cv2
import mediapipe as mp
import numpy as np

import config

logger = logging.getLogger(__name__)

# Path to the bundled hand_landmarker.task model
_HAND_MODEL_PATH = os.path.join(config.ASSETS_DIR, "hand_landmarker.task")


@dataclass
class HandResult:
    """Container for a single hand-detection result."""

    landmarks: list                 # list of 21 NormalizedLandmark objects
    bbox: tuple[int, int, int, int] # (x, y, w, h) in pixel coordinates
    roi: np.ndarray                 # cropped hand region (BGR)
    landmark_pixels: list[tuple[int, int]]  # 21 (x, y) pairs in pixel space
    handedness: str                 # "Left" or "Right"


class HandDetector:
    """Wrapper around MediaPipe Hand Landmarker Tasks API (loaded once, reused).

    Parameters
    ----------
    max_num_hands : int
        Maximum hands to detect (default from config).
    min_detection_confidence : float
        MediaPipe detection threshold.
    min_tracking_confidence : float
        MediaPipe tracking threshold.
    roi_padding : int
        Extra pixels around the tight bounding box when cropping the ROI.
    """

    def __init__(
        self,
        max_num_hands: int = config.MAX_NUM_HANDS,
        min_detection_confidence: float = config.MIN_DETECTION_CONFIDENCE,
        min_tracking_confidence: float = config.MIN_TRACKING_CONFIDENCE,
        roi_padding: int = config.ROI_PADDING,
    ):
        if not os.path.isfile(_HAND_MODEL_PATH):
            raise FileNotFoundError(
                f"Hand landmarker model not found at '{_HAND_MODEL_PATH}'. "
                "Download it from: https://storage.googleapis.com/mediapipe-models/"
                "hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task"
            )

        BaseOptions = mp.tasks.BaseOptions
        HandLandmarker = mp.tasks.vision.HandLandmarker
        HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
        RunningMode = mp.tasks.vision.RunningMode

        options = HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=_HAND_MODEL_PATH),
            running_mode=RunningMode.IMAGE,
            num_hands=max_num_hands,
            min_hand_detection_confidence=min_detection_confidence,
            min_hand_presence_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )

        self._landmarker = HandLandmarker.create_from_options(options)
        self._roi_padding = roi_padding
        logger.info(
            "HandDetector initialised  (max_hands=%d, det_conf=%.2f, track_conf=%.2f)",
            max_num_hands,
            min_detection_confidence,
            min_tracking_confidence,
        )
        self._max_num_hands = max_num_hands
        self._min_detection_confidence = min_detection_confidence
        self._min_tracking_confidence = min_tracking_confidence

    def update_max_hands(self, max_num_hands: int) -> None:
        """Reinitialize landmarker if the requested max_num_hands differs."""
        if max_num_hands == self._max_num_hands:
            return
            
        self.release()
        self._max_num_hands = max_num_hands
        
        BaseOptions = mp.tasks.BaseOptions
        HandLandmarker = mp.tasks.vision.HandLandmarker
        HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
        RunningMode = mp.tasks.vision.RunningMode

        options = HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=_HAND_MODEL_PATH),
            running_mode=RunningMode.IMAGE,
            num_hands=max_num_hands,
            min_hand_detection_confidence=self._min_detection_confidence,
            min_hand_presence_confidence=self._min_detection_confidence,
            min_tracking_confidence=self._min_tracking_confidence,
        )
        self._landmarker = HandLandmarker.create_from_options(options)
        logger.info("HandDetector max_hands updated to %d", max_num_hands)

    def detect(self, frame: np.ndarray) -> list[HandResult]:
        """Run detection on a single BGR frame.

        Returns
        -------
        list[HandResult]
            Empty list if no hands are found.
        """
        h, w, _ = frame.shape

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        result = self._landmarker.detect(mp_image)

        if not result.hand_landmarks:
            return []

        results = []
        for hand_lms, handedness_info in zip(result.hand_landmarks, result.handedness):
            xs = [lm.x for lm in hand_lms]
            ys = [lm.y for lm in hand_lms]

            x_min = max(int(min(xs) * w) - self._roi_padding, 0)
            y_min = max(int(min(ys) * h) - self._roi_padding, 0)
            x_max = min(int(max(xs) * w) + self._roi_padding, w)
            y_max = min(int(max(ys) * h) + self._roi_padding, h)

            bbox_w = x_max - x_min
            bbox_h = y_max - y_min

            if bbox_w < 10 or bbox_h < 10:
                logger.debug("Detected hand bounding box too small — skipping.")
                continue

            roi = frame[y_min:y_max, x_min:x_max].copy()

            landmark_pixels = [
                (int(lm.x * w), int(lm.y * h)) for lm in hand_lms
            ]
            
            # MediaPipe categorizes handedness; category_name is usually 'Left' or 'Right'.
            category = handedness_info[0].category_name if handedness_info else "Unknown"

            results.append(
                HandResult(
                    landmarks=hand_lms,
                    bbox=(x_min, y_min, bbox_w, bbox_h),
                    roi=roi,
                    landmark_pixels=landmark_pixels,
                    handedness=category,
                )
            )

        return results

    def release(self) -> None:
        """Free MediaPipe resources."""
        self._landmarker.close()
        logger.info("HandDetector released.")
