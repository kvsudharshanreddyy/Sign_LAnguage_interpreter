import os
import cv2
import numpy as np
import time

from utils.model_manager import ModelManager
from utils.preprocessing import preprocess_for_language
import config

def test_models():
    print("Loading models...")
    manager = ModelManager()
    
    # Create a synthetic hand ROI (e.g., 200x200 BGR)
    synthetic_roi_1 = np.ones((200, 200, 3), dtype=np.uint8) * 100
    synthetic_roi_2 = np.ones((220, 180, 3), dtype=np.uint8) * 150
    
    for lang in config.SUPPORTED_LANGUAGES:
        print(f"\n--- Testing {lang} Model ---")
        predictor = manager.get_predictor(lang)
        
        try:
            if lang == config.LANG_ASL:
                # ASL uses 1 hand
                roi_input = synthetic_roi_1
                print("ASL input: 1 synthetic hand ROI")
            else:
                # ISL uses 2 hands
                roi_input = [synthetic_roi_1, synthetic_roi_2]
                print("ISL input: 2 synthetic hand ROIs")
                
            t0 = time.perf_counter()
            preprocessed = preprocess_for_language(roi_input, lang)
            prep_time = (time.perf_counter() - t0) * 1000
            
            print(f"Preprocessed shape: {preprocessed.shape} (took {prep_time:.2f}ms)")
            
            t1 = time.perf_counter()
            top_k = predictor.predict_top_k(preprocessed, k=3)
            pred_time = (time.perf_counter() - t1) * 1000
            
            print(f"Prediction took {pred_time:.2f}ms")
            print("Top 3 Predictions:")
            for letter, conf in top_k:
                print(f"  {letter}: {conf*100:.2f}%")
                
        except Exception as e:
            print(f"Error testing {lang}: {e}")

if __name__ == "__main__":
    test_models()
