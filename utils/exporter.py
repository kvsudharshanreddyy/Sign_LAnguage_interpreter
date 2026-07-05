"""
Export utility for AI Sign Language Interpreter.
Handles capturing screenshots and generating downloadable bytes for CSV/TXT files.
"""

import logging
import os
import time
from io import BytesIO
import cv2
import pandas as pd
import numpy as np

import config

logger = logging.getLogger(__name__)

class Exporter:
    """Handles saving images and generating exports."""

    @staticmethod
    def capture_frame(frame: np.ndarray, prefix: str = "capture") -> str:
        """
        Saves a BGR frame to the CAPTURES_DIR.
        
        Returns the absolute path to the saved image.
        """
        timestamp = time.strftime("%Y%m%d-%H%M%S")
        filename = f"{prefix}_{timestamp}.jpg"
        filepath = os.path.join(config.CAPTURES_DIR, filename)
        
        cv2.imwrite(filepath, frame)
        logger.info(f"Screenshot saved: {filepath}")
        return filepath

    @staticmethod
    def get_csv_download_bytes(history: list[str]) -> bytes:
        """
        Converts a list of predictions into a CSV byte stream for downloading.
        """
        if not history:
            return b"Prediction\n"
            
        df = pd.DataFrame(history, columns=["Prediction"])
        return df.to_csv(index=False).encode('utf-8')

    @staticmethod
    def get_txt_download_bytes(sentence: str) -> bytes:
        """
        Converts a sentence string into a TXT byte stream for downloading.
        """
        return sentence.encode('utf-8')
