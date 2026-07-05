"""
Video Processing Module for AI Sign Language Interpreter.
Handles offline video file processing, frame extraction, inference, and video encoding.
Supports both ASL (MobileNetV3Large) and ISL (EfficientNetB2) pipelines.
"""

import logging
import os

import cv2
import numpy as np

import config
from utils.preprocessing import preprocess_for_language
from utils.helper import draw_hand_overlay

logger = logging.getLogger(__name__)


class VideoProcessor:
    """Processes video files, runs sign-language inference per frame,
    and outputs a processed video.

    Parameters
    ----------
    detector : HandDetector
        MediaPipe-based hand detector.
    predictor : SignLanguagePredictor
        Language-specific Keras model predictor.
    sentence_builder : SentenceBuilder
        Accumulates predicted letters into a sentence.
    language : str
        Active sign language (``"ASL"`` or ``"ISL"``).  Controls which
        preprocessing pipeline is applied to every frame.
    confidence_threshold : float
        Minimum confidence to accept a prediction.
    """

    def __init__(
        self,
        detector,
        predictor,
        sentence_builder,
        language: str = config.LANG_ASL,
        confidence_threshold: float = config.DEFAULT_CONFIDENCE_THRESHOLD,
    ):
        self.detector = detector
        self.predictor = predictor
        self.builder = sentence_builder
        self.language = language
        self.confidence_threshold = confidence_threshold

    def process_video(self, input_path: str, progress_callback=None) -> str:
        """Read *input_path*, run inference on every frame, and write an output video.

        Parameters
        ----------
        input_path : str
            Path to the input video file.
        progress_callback : callable, optional
            ``callback(current_frame, total_frames, current_sentence)`` called
            after each frame to report progress to the UI.

        Returns
        -------
        str
            Path to the processed output video file.
        """
        cap = cv2.VideoCapture(input_path)
        if not cap.isOpened():
            raise ValueError(f"Could not open video file: {input_path}")

        fps = cap.get(cv2.CAP_PROP_FPS)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        output_filename = os.path.basename(input_path).replace(".", "_processed.")
        if not output_filename.endswith(".mp4"):
            output_filename += ".mp4"

        output_path = os.path.join(config.VIDEOS_DIR, output_filename)

        # Use mp4v codec for widely supported MP4 encoding in OpenCV
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

        self.builder.clear()

        # Keep track of last predicted stable letter to avoid duplicate spamming
        last_added_letter = ""
        frames_since_last_add = 0

        current_frame = 0
        # Ensure hand detector max hands is correct
        lang_cfg = config.LANGUAGE_CONFIG.get(self.language, {})
        max_hands = lang_cfg.get("max_hands", 1)
        self.detector.update_max_hands(max_hands)
        
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            current_frame += 1
            display_frame = frame.copy()

            try:
                # 1. Detect Hand
                hands = self.detector.detect(frame)
                
                hands_to_predict = []
                if self.language == config.LANG_ISL:
                    if len(hands) == 1:
                        cv2.putText(display_frame, "Please show both hands.", (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
                        display_frame = draw_hand_overlay(display_frame, hands[0].bbox, hands[0].landmark_pixels, handedness=hands[0].handedness)
                    elif len(hands) >= 2:
                        hands.sort(key=lambda h: h.bbox[0])
                        hands_to_predict = hands[:2]
                else:
                    if hands:
                        hands_to_predict = [hands[0]]

                if hands_to_predict:
                    # 2. Language-aware preprocessing & predict
                    roi_input = hands_to_predict[0].roi if len(hands_to_predict) == 1 else [h.roi for h in hands_to_predict]
                    preprocessed = preprocess_for_language(roi_input, self.language)
                    letter, confidence = self.predictor.predict(preprocessed)

                    if letter and confidence >= self.confidence_threshold:
                        for h in hands_to_predict:
                            display_frame = draw_hand_overlay(
                                display_frame,
                                h.bbox,
                                h.landmark_pixels,
                                label=letter,
                                confidence=confidence,
                                handedness=h.handedness,
                            )
                    # 3. Add to Sentence (rudimentary stabilization for video)
                    frames_since_last_add += 1
                    if (
                        letter != last_added_letter
                        or frames_since_last_add > config.DUPLICATE_COOLDOWN_FRAMES
                    ):
                        self.builder.add_letter(letter)
                        last_added_letter = letter
                        frames_since_last_add = 0
            except Exception as e:
                logger.error(f"Error processing frame {current_frame}: {e}")
                cv2.putText(display_frame, "Processing Error", (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

            # Draw current sentence on video frame
            current_sentence = self.builder.get_sentence()
            if current_sentence:
                cv2.putText(
                    display_frame,
                    current_sentence,
                    (20, height - 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1.0,
                    (0, 255, 0),
                    2,
                    cv2.LINE_AA,
                )

            out.write(display_frame)

            if progress_callback:
                progress_callback(current_frame, total_frames, current_sentence)

        cap.release()
        out.release()

        logger.info("Video processing complete. Saved to %s", output_path)
        return output_path
