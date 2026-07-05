# 🤟 AI Sign Language Interpreter

A production-quality, real-time **American Sign Language (ASL)** alphabet interpreter. It recognises hand signs through your webcam, assembles them into sentences, corrects grammar using Claude AI, and speaks the result aloud.

![Python 3.12+](https://img.shields.io/badge/Python-3.12%2B-blue?logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.15%2B-orange?logo=tensorflow&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.30%2B-red?logo=streamlit&logoColor=white)
![MediaPipe](https://img.shields.io/badge/MediaPipe-0.10%2B-green?logo=google&logoColor=white)

---

## ✨ Features

| Feature | Description |
|---|---|
| 📷 Live Webcam | Real-time camera feed with mirror view |
| 🖐 Hand Detection | MediaPipe 21-landmark hand tracking |
| 🔲 Bounding Box | Visual bounding box around detected hand |
| 🤖 ASL Prediction | MobileNetV3Large model (29 classes: A-Z + del/nothing/space) |
| 📊 Confidence Filter | Adjustable threshold (default 90%) |
| 🔄 Stabilization | Majority-vote filter to prevent flickering |
| 📝 Sentence Builder | Auto-append letters with Space / Delete / Undo / Clear |
| 🧠 Claude AI | Grammar & spelling correction via Claude API |
| 🔊 Text-to-Speech | Speak corrected sentences with pyttsx3 |
| 🌙 Dark Theme | Premium glassmorphism dark UI |
| 📱 Responsive | Adaptive layout for different screen sizes |

---

## 🏗 Architecture

```
Webcam → MediaPipe Hands → Crop ROI → MobileNetV3 Preprocess
  → Model Predict → Confidence Filter → Stabilizer (Majority Vote)
  → Sentence Builder → Claude API (Correct) → TTS (Speak)
```

---

## 📂 Project Structure

```
SignLanguageInterpreter/
├── app.py                  # Streamlit application
├── config.py               # Central configuration
├── requirements.txt        # Python dependencies
├── README.md
├── trained_model/
│   └── asl_model_final.keras
├── utils/
│   ├── __init__.py
│   ├── hand_detector.py    # MediaPipe hand detection
│   ├── predictor.py        # ASL model inference
│   ├── preprocessing.py    # Image preprocessing pipeline
│   ├── sentence_builder.py # Sentence assembly + undo
│   ├── llm.py              # Claude API integration
│   ├── tts.py              # Text-to-speech engine
│   └── helper.py           # Stabilizer, FPS, drawing utils
├── assets/
├── temp/
└── screenshots/
```

---

## 🚀 Quick Start

### 1. Install Dependencies

```bash
cd SignLanguageInterpreter
pip install -r requirements.txt
```

### 2. Configure API Key (Optional)

Open `config.py` and set your Anthropic API key:

```python
CLAUDE_API_KEY = "sk-ant-..."
```

> The app works without an API key — only the "Correct Sentence" feature requires it.

### 3. Run

```bash
streamlit run app.py
```

The app opens at `http://localhost:8501`.

---

## 🎛 Configuration

All settings are in `config.py`:

| Setting | Default | Description |
|---|---|---|
| `DEFAULT_CONFIDENCE_THRESHOLD` | `0.90` | Minimum prediction confidence |
| `STABILIZATION_WINDOW` | `5` | Frames for majority voting |
| `ROI_PADDING` | `40` | Extra pixels around hand crop |
| `CLAUDE_MODEL` | `claude-sonnet-4-20250514` | Claude model for corrections |
| `TTS_RATE` | `160` | Speech rate (words/min) |
| `CAMERA_INDEX` | `0` | OpenCV camera index |

---

## 🧠 Model

- **Architecture**: MobileNetV3Large (fine-tuned)
- **Input**: 224 × 224 × 3 (RGB)
- **Output**: 29 classes — A through Z, `del`, `nothing`, `space`
- **Preprocessing**: `tf.keras.applications.mobilenet_v3.preprocess_input`

The model file must be placed at `trained_model/asl_model_final.keras`.

---

## 📜 License

This project is provided for educational and research purposes.
