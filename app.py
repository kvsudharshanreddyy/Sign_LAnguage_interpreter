"""
AI Sign Language Interpreter — Premium Dashboard Edition
=====================================================

Commercial-grade ASL + ISL interpreter with Vision Pro / Arc Browser aesthetics.
Includes Live Camera, Image Upload, Video Processing, and Live Analytics.
Supports: American Sign Language (ASL) · Indian Sign Language (ISL)
"""

import logging
import sys
import os
import time
import tempfile
from io import BytesIO

import cv2
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

# ── Make sure project root is on sys.path ──
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import config
from utils.hand_detector import HandDetector
from utils.model_manager import ModelManager
from utils.preprocessing import preprocess_for_language
from utils.sentence_builder import SentenceBuilder
from utils.llm import correct_sentence
from utils.tts import TextToSpeech
from utils.helper import PredictionStabilizer, FPSCounter, draw_hand_overlay, SystemMonitor
from utils.video_processor import VideoProcessor
from utils.exporter import Exporter
from pages.evaluation_dashboard import render_evaluation_dashboard

# ──────────────────────────────────────────────
# Logging
# ──────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(name)-24s  %(levelname)-8s  %(message)s",
)
logger = logging.getLogger(__name__)

# ──────────────────────────────────────────────
# Page config
# ──────────────────────────────────────────────
st.set_page_config(
    page_title="Vision AI Sign Language",
    page_icon="💠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ──────────────────────────────────────────────
# Premium CSS Injection (Ultra-Dark Cyber Aesthetic)
# ──────────────────────────────────────────────
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&family=JetBrains+Mono:wght@400;700&display=swap');

    :root {
        --bg-color: #0b0f19;
        --card-bg: rgba(16, 24, 39, 0.75);
        --card-border: rgba(100, 255, 218, 0.15);
        --accent-primary: #64ffda;
        --accent-secondary: #00b4d8;
        --accent-glow: rgba(100, 255, 218, 0.2);
        --accent-isl: #f97316;
        --accent-isl-glow: rgba(249, 115, 22, 0.2);
        --text-main: #f8f9fa;
        --text-muted: #94a3b8;
        --success: #64ffda;
        --warning: #fbbf24;
        --danger: #ef4444;
        --header-height: 60px;
    }

    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif !important;
        background-color: var(--bg-color);
        color: var(--text-main);
    }

    /* Premium Animated Background */
    .stApp {
        background-color: var(--bg-color);
        background-image: 
            radial-gradient(circle at 15% 50%, rgba(100, 255, 218, 0.08) 0%, transparent 50%),
            radial-gradient(circle at 85% 30%, rgba(0, 180, 216, 0.08) 0%, transparent 50%),
            radial-gradient(circle at 50% 100%, rgba(112, 0, 255, 0.06) 0%, transparent 50%);
        animation: pulse-bg 15s ease-in-out infinite alternate;
    }

    @keyframes pulse-bg {
        0% { background-position: 0% 0%; }
        100% { background-position: 100% 100%; }
    }
    
    /* Grid overlay for cyber aesthetic */
    .stApp::before {
        content: '';
        position: fixed;
        top: 0; left: 0; width: 100vw; height: 100vh;
        background-image: 
            linear-gradient(rgba(255,255,255,0.015) 1px, transparent 1px),
            linear-gradient(90deg, rgba(255,255,255,0.015) 1px, transparent 1px);
        background-size: 40px 40px;
        z-index: -1;
        pointer-events: none;
        mask-image: radial-gradient(ellipse at center, transparent 30%, black 100%);
        -webkit-mask-image: radial-gradient(ellipse at center, transparent 30%, black 100%);
    }

    /* Sticky Top Header */
    .sticky-header {
        position: fixed;
        top: 0;
        left: 0;
        right: 0;
        height: var(--header-height);
        background: rgba(11, 15, 25, 0.85);
        backdrop-filter: blur(20px);
        -webkit-backdrop-filter: blur(20px);
        border-bottom: 1px solid var(--card-border);
        z-index: 999999;
        display: flex;
        justify-content: space-between;
        align-items: center;
        padding: 0 24px;
        box-shadow: 0 4px 30px rgba(0, 0, 0, 0.5);
    }
    .header-left, .header-right {
        display: flex;
        align-items: center;
        gap: 16px;
    }
    .header-brand {
        font-weight: 800;
        font-size: 1.2rem;
        background: linear-gradient(90deg, var(--accent-primary), var(--accent-secondary));
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        letter-spacing: -0.5px;
    }
    
    /* Offset main content so it is not hidden under the sticky header */
    .main .block-container {
        padding-top: calc(var(--header-height) + 20px) !important;
    }

    /* Sidebar Premium Glassmorphism */
    section[data-testid="stSidebar"] {
        background: rgba(5, 5, 5, 0.85) !important;
        backdrop-filter: blur(24px) saturate(150%);
        -webkit-backdrop-filter: blur(24px) saturate(150%);
        border-right: 1px solid var(--card-border);
    }

    /* Cards */
    .vision-card {
        background: var(--card-bg);
        backdrop-filter: blur(20px);
        -webkit-backdrop-filter: blur(20px);
        border: 1px solid var(--card-border);
        border-radius: 16px;
        padding: 24px;
        margin-bottom: 20px;
        transition: transform 0.4s cubic-bezier(0.16, 1, 0.3, 1), box-shadow 0.4s ease, border-color 0.4s ease;
        box-shadow: 0 4px 24px rgba(0, 0, 0, 0.4);
    }
    .vision-card:hover {
        transform: translateY(-4px);
        border-color: rgba(255, 255, 255, 0.15);
        box-shadow: 0 12px 40px rgba(0, 0, 0, 0.6), 0 0 30px var(--accent-glow);
    }

    /* Language pill badges */
    .lang-badge-asl {
        display: inline-flex;
        align-items: center;
        gap: 6px;
        padding: 4px 14px;
        border-radius: 20px;
        font-size: 0.72rem;
        font-weight: 700;
        letter-spacing: 1.5px;
        background: rgba(100, 255, 218, 0.08);
        color: var(--accent-primary);
        border: 1px solid rgba(100, 255, 218, 0.25);
    }
    .lang-badge-isl {
        display: inline-flex;
        align-items: center;
        gap: 6px;
        padding: 4px 14px;
        border-radius: 20px;
        font-size: 0.72rem;
        font-weight: 700;
        letter-spacing: 1.5px;
        background: rgba(249, 115, 22, 0.08);
        color: var(--accent-isl);
        border: 1px solid rgba(249, 115, 22, 0.25);
    }

    /* Typography inside cards */
    .card-title {
        font-size: 0.8rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 2.5px;
        color: var(--text-muted);
        margin-bottom: 16px;
        display: flex;
        align-items: center;
        gap: 8px;
    }
    
    .card-value {
        font-size: 2.8rem;
        font-weight: 800;
        background: linear-gradient(135deg, #ffffff, #a0a0a0);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        line-height: 1.1;
        letter-spacing: -1px;
    }

    /* Animated Gradient Text */
    .gradient-text {
        font-size: 3.2rem;
        font-weight: 800;
        letter-spacing: -1.5px;
        background: linear-gradient(300deg, var(--accent-primary), var(--accent-secondary), #ec4899);
        background-size: 200% 200%;
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        animation: gradient-shift 6s ease infinite;
        margin-bottom: 12px;
    }

    @keyframes gradient-shift {
        0% { background-position: 0% 50%; }
        50% { background-position: 100% 50%; }
        100% { background-position: 0% 50%; }
    }

    /* Custom Progress Bars (Top-5) */
    .top5-container {
        display: flex;
        align-items: center;
        margin-bottom: 14px;
        font-family: 'JetBrains Mono', monospace;
    }
    .top5-label {
        width: 32px;
        font-weight: 800;
        font-size: 1.2rem;
        color: #fff;
    }
    .top5-bar-bg {
        flex-grow: 1;
        background: rgba(255,255,255,0.03);
        border: 1px solid rgba(255,255,255,0.04);
        border-radius: 6px;
        height: 10px;
        margin: 0 16px;
        overflow: hidden;
    }
    .top5-bar-fill {
        height: 100%;
        background: linear-gradient(90deg, var(--accent-secondary), var(--accent-primary));
        border-radius: 6px;
        transition: width 0.4s cubic-bezier(0.16, 1, 0.3, 1);
    }
    .top5-bar-fill-isl {
        height: 100%;
        background: linear-gradient(90deg, #ef4444, var(--accent-isl));
        border-radius: 6px;
        transition: width 0.4s cubic-bezier(0.16, 1, 0.3, 1);
    }
    .top5-conf {
        width: 45px;
        text-align: right;
        font-size: 0.85rem;
        color: var(--text-muted);
    }

    /* Buttons */
    .stButton > button {
        background: rgba(255, 255, 255, 0.03);
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 8px;
        color: var(--text-main);
        font-family: 'Inter', sans-serif;
        font-weight: 500;
        padding: 10px 20px;
        transition: all 0.2s ease;
        width: 100%;
    }
    .stButton > button:hover {
        background: rgba(255, 255, 255, 0.08);
        border-color: rgba(255, 255, 255, 0.2);
        transform: scale(1.02);
    }
    .stButton > button:active {
        transform: scale(0.98);
    }
    
    /* Primary Button override */
    button[kind="primary"] {
        background: linear-gradient(135deg, var(--accent-secondary), var(--accent-primary)) !important;
        border: none !important;
        color: #fff !important;
        box-shadow: 0 4px 20px rgba(0, 229, 255, 0.3) !important;
    }
    button[kind="primary"]:hover {
        box-shadow: 0 8px 30px rgba(0, 229, 255, 0.5) !important;
    }

    /* Status Badges */
    .badge {
        display: inline-flex;
        align-items: center;
        gap: 8px;
        padding: 4px 12px;
        border-radius: 20px;
        font-size: 0.7rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 1.5px;
    }
    .badge-ok { background: rgba(0, 255, 170, 0.05); color: var(--success); border: 1px solid rgba(0, 255, 170, 0.15); }
    .badge-err { background: rgba(255, 51, 102, 0.05); color: var(--danger); border: 1px solid rgba(255, 51, 102, 0.15); }
    .badge-warn { background: rgba(255, 208, 0, 0.05); color: var(--warning); border: 1px solid rgba(255, 208, 0, 0.15); }

    /* Sentence Display */
    .sentence-box {
        background: rgba(0, 0, 0, 0.6);
        border: 1px solid rgba(255,255,255,0.08);
        border-radius: 12px;
        padding: 24px;
        font-size: 1.4rem;
        font-weight: 400;
        min-height: 80px;
        color: #e0e0e0;
        box-shadow: inset 0 2px 10px rgba(0,0,0,0.5);
    }
    
    .ai-sentence-box {
        background: rgba(112, 0, 255, 0.05);
        border: 1px solid rgba(112, 0, 255, 0.2);
        border-radius: 12px;
        padding: 24px;
        font-size: 1.4rem;
        font-weight: 400;
        min-height: 80px;
        color: var(--accent-primary);
        box-shadow: inset 0 2px 15px rgba(0, 229, 255, 0.05);
    }

    /* Model info table */
    .model-info-table {
        width: 100%;
        border-collapse: collapse;
        font-size: 0.9rem;
    }
    .model-info-table td {
        padding: 10px 14px;
        border-bottom: 1px solid rgba(255,255,255,0.05);
        color: var(--text-muted);
    }
    .model-info-table td:first-child {
        color: var(--text-main);
        font-weight: 600;
        white-space: nowrap;
    }
    .model-info-table tr:last-child td {
        border-bottom: none;
    }

    /* Hide default elements */
    #MainMenu {visibility: hidden;}
    header[data-testid="stHeader"] {visibility: hidden;} /* Hide native header */
    footer {visibility: hidden;}
    
    /* Scrollbar */
    ::-webkit-scrollbar {
        width: 8px;
        height: 8px;
    }
    ::-webkit-scrollbar-track {
        background: transparent;
    }
    ::-webkit-scrollbar-thumb {
        background: rgba(255, 255, 255, 0.2);
        border-radius: 4px;
    }
    ::-webkit-scrollbar-thumb:hover {
        background: rgba(255, 255, 255, 0.3);
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ──────────────────────────────────────────────
# Session-state initialisation
# ──────────────────────────────────────────────
if "init_time" not in st.session_state:
    st.session_state.init_time = time.time()

_DEFAULTS = {
    "camera_running": False,
    "sentence_builder": SentenceBuilder(),
    "stabilizer": PredictionStabilizer(),
    "fps_counter": FPSCounter(),
    "tts": TextToSpeech(),
    "corrected_sentence": "",
    "prediction_history": [],
    "top_k_history": [],
    "frame_count": 0,
    "fps": 0.0,
    "model_loaded": False,
    "model_manager": None,
    "hand_detector": None,
    "llm_status": "",
    "app_mode": "Live Camera",
    "last_uploaded_file": None,
    "total_predictions": 0,
    "sum_confidence": 0.0,
    # Language selection — defaults to ASL
    "selected_language": config.LANG_ASL,
    # Live analytics
    "last_prediction": "-",
    "last_confidence": 0.0,
    "last_pred_time_ms": 0.0,
}

for key, default in _DEFAULTS.items():
    if key not in st.session_state:
        st.session_state[key] = default

# ──────────────────────────────────────────────
# Caching Heavy Resources — load BOTH models once
# ──────────────────────────────────────────────
@st.cache_resource(show_spinner="Loading Vision Models (ASL + ISL)...")
def load_resources():
    manager = ModelManager()          # loads ASL + ISL at startup
    detector = HandDetector()
    return manager, detector

try:
    if st.session_state.model_manager is None:
        st.session_state.model_manager, st.session_state.hand_detector = load_resources()
        st.session_state.model_loaded = True
    res_ok = True
    res_msg = "Models Online"
except Exception as exc:
    res_ok = False
    res_msg = f"Model Error: {exc}"
    logger.exception("Failed to load models")


# ──────────────────────────────────────────────
# Convenience: active predictor & language config
# ──────────────────────────────────────────────
def get_active_predictor():
    """Return the predictor for the currently selected language."""
    return st.session_state.model_manager.get_predictor(st.session_state.selected_language)

def get_active_lang_config() -> dict:
    """Return the config dict for the currently selected language."""
    return config.LANGUAGE_CONFIG[st.session_state.selected_language]

def get_active_input_size() -> tuple[int, int]:
    return get_active_lang_config()["input_size"]


# ──────────────────────────────────────────────
# Sticky Top Header
# ──────────────────────────────────────────────
import datetime
current_time = datetime.datetime.now().strftime("%I:%M %p")
model_status_dot = "🟢" if res_ok else "🔴"
current_model_txt = config.LANGUAGE_CONFIG[st.session_state.selected_language]["backbone"]

st.markdown(
    f"""
    <div class="sticky-header">
        <div class="header-left">
            <div class="header-brand">VISIONSL</div>
            <div style="color: var(--text-muted); font-size: 0.9rem;">|</div>
            <div style="font-weight: 500; font-size: 0.9rem;">{st.session_state.selected_language} Recognition</div>
        </div>
        <div class="header-right">
            <div style="font-size: 0.85rem; color: var(--text-muted);">{current_model_txt}</div>
            <div style="font-size: 0.85rem; color: var(--text-muted);">{current_time}</div>
            <div>{model_status_dot} Live</div>
            <div style="cursor: pointer; opacity: 0.8;">🔔</div>
            <div style="cursor: pointer; opacity: 0.8;">⚙️</div>
            <div style="width: 32px; height: 32px; border-radius: 50%; background: var(--accent-primary); color: #000; display: flex; align-items: center; justify-content: center; font-weight: bold; cursor: pointer;">S</div>
        </div>
    </div>
    """,
    unsafe_allow_html=True
)

# ──────────────────────────────────────────────
# Sidebar Navigation & Status
# ──────────────────────────────────────────────
with st.sidebar:
    c1, c2, c3 = st.columns([1, 2, 1])
    with c2:
        st.image(os.path.join(config.ASSETS_DIR, "logo.png"), use_container_width=True)

    st.markdown(
        """
        <div style="text-align: center; margin-bottom: 1.5rem;">
            <h2 style="margin:0; font-weight: 800; letter-spacing: -1px; margin-top: 10px;">Vision<span style="color:var(--accent-primary);">SL</span></h2>
            <p style="color:var(--text-muted); font-size: 0.75rem; letter-spacing: 2px; margin-top: 4px;">ENTERPRISE EDITION</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    app_mode = st.radio(
        "Navigation",
        ["Real-time", "Image Recognition", "Video Recognition", "Analytics & Models", "Settings"],
        label_visibility="collapsed",
    )
    st.session_state.app_mode = app_mode

    st.markdown("<br><hr style='border-color: rgba(255,255,255,0.05);'>", unsafe_allow_html=True)

    # ── Language Selector ──
    st.markdown('<div class="card-title">🌐 Recognition Language</div>', unsafe_allow_html=True)
    lang_choice = st.radio(
        "Recognition Language",
        options=config.SUPPORTED_LANGUAGES,
        format_func=lambda x: "🇺🇸 American Sign Language (ASL)" if x == config.LANG_ASL
                              else "🇮🇳 Indian Sign Language (ISL)",
        index=config.SUPPORTED_LANGUAGES.index(st.session_state.selected_language),
        key="lang_radio",
        label_visibility="collapsed",
    )
    if lang_choice != st.session_state.selected_language:
        # Language switch → reset stabilizer so stale predictions don't carry over
        st.session_state.selected_language = lang_choice
        st.session_state.stabilizer = PredictionStabilizer()
        st.session_state.last_prediction = "-"
        st.session_state.last_confidence = 0.0
        st.rerun()

    # Language badge
    if st.session_state.selected_language == config.LANG_ASL:
        st.markdown('<span class="lang-badge-asl">● ASL ACTIVE</span>', unsafe_allow_html=True)
    else:
        st.markdown('<span class="lang-badge-isl">● ISL ACTIVE</span>', unsafe_allow_html=True)

    st.markdown("<br><hr style='border-color: rgba(255,255,255,0.05);'>", unsafe_allow_html=True)

    # System Status Panel
    st.markdown('<div class="card-title">🖥 System Status</div>', unsafe_allow_html=True)

    status_html = ""
    # Models
    if res_ok:
        mgr: ModelManager = st.session_state.model_manager
        loaded_langs = " | ".join(mgr.available_languages)
        status_html += f'<div style="margin-bottom:8px;"><span class="badge badge-ok">● MODELS</span> <span style="font-size:0.8rem; color:#a1a1aa;">{loaded_langs}</span></div>'
    else:
        status_html += f'<div style="margin-bottom:8px;"><span class="badge badge-err">● MODEL</span> <span style="font-size:0.8rem; color:#a1a1aa;">Failed</span></div>'

    # API
    if config.GROK_API_KEY:
        status_html += '<div style="margin-bottom:8px;"><span class="badge badge-ok">● API</span> <span style="font-size:0.8rem; color:#a1a1aa;">Connected (Grok)</span></div>'
    else:
        status_html += '<div style="margin-bottom:8px;"><span class="badge badge-warn">● API</span> <span style="font-size:0.8rem; color:#a1a1aa;">No Key</span></div>'

    # Runtime
    runtime = int(time.time() - st.session_state.init_time)
    mins, secs = divmod(runtime, 60)
    status_html += f'<div style="margin-bottom:8px;"><span class="badge badge-ok">● UPTIME</span> <span style="font-size:0.8rem; color:#a1a1aa; font-family: monospace;">{mins:02d}:{secs:02d}</span></div>'

    st.markdown(status_html, unsafe_allow_html=True)


# ──────────────────────────────────────────────
# Helper UI Rendering Functions
# ──────────────────────────────────────────────
def render_top5_html(top_k: list[tuple[str, float]], language: str = config.LANG_ASL) -> str:
    bar_class = "top5-bar-fill" if language == config.LANG_ASL else "top5-bar-fill-isl"
    html = '<div class="vision-card"><div class="card-title">🔮 Top Predictions</div>'
    for label, conf in top_k:
        pct = int(conf * 100)
        html += f"""
        <div class="top5-container">
            <div class="top5-label">{label}</div>
            <div class="top5-bar-bg"><div class="{bar_class}" style="width: {pct}%;"></div></div>
            <div class="top5-conf">{pct}%</div>
        </div>
        """
    html += '</div>'
    return html


# ==============================================================================
# MODE 1: LIVE CAMERA
# ==============================================================================
if app_mode == "Real-time":
    st.markdown('<div class="gradient-text">Live Translation</div>', unsafe_allow_html=True)
    st.info("💡 **Instructions:** Click **Start Engine** and sign in front of your camera. **ASL** requires 1 hand, while **ISL** requires 2 hands. The translation will automatically appear in the board above once stabilized.")
    with st.expander("🧠 How does Live Translation work?"):
        st.markdown(
            """
            - **Hand Tracking**: The system uses **MediaPipe** to detect up to 21 3D landmarks per hand in real-time.
            - **Spatial Processing**: If using ISL, it dynamically tracks both hands and merges their spatial coordinates into a single inference matrix.
            - **Neural Prediction**: The cropped hands are passed through an advanced Convolutional Neural Network (CNN) running in TensorFlow Lite.
            - **Stabilization Engine**: A custom prediction stabilizer requires multiple consecutive identical predictions before adding a letter to the sentence, preventing "flickering" errors.
            """
        )

    lang = st.session_state.selected_language
    lang_cfg = get_active_lang_config()

    # 1. TOP ROW: Translation Board (Highly Accessible)
    st.markdown('<div class="vision-card" style="border: 2px solid var(--accent-primary); box-shadow: 0 0 30px rgba(100, 255, 218, 0.1);">', unsafe_allow_html=True)
    st.markdown('<div class="card-title" style="color: var(--accent-primary);">✨ Translation Board</div>', unsafe_allow_html=True)
    ai_ph = st.empty()
    ai_ph.markdown(f'<div class="ai-sentence-box" style="font-size: 2.2rem; min-height: 120px;">{st.session_state.corrected_sentence or "Translation will appear here..."}</div>', unsafe_allow_html=True)

    ca1, ca2, ca3 = st.columns(3)
    with ca1:
        if st.button("🤖 Enhance Translation", type="primary"):
            raw = st.session_state.sentence_builder.get_sentence()
            if raw:
                with st.spinner("Processing via AI..."):
                    corr, ok = correct_sentence(raw)
                    st.session_state.corrected_sentence = corr
                    st.rerun()
    with ca2:
        if st.button("🔊 Speak Aloud"):
            txt = st.session_state.corrected_sentence or st.session_state.sentence_builder.get_sentence()
            if txt:
                st.session_state.tts.speak(txt)
    with ca3:
        txt_bytes = Exporter.get_txt_download_bytes(st.session_state.corrected_sentence or st.session_state.sentence_builder.get_sentence())
        st.download_button("💾 Save to Text", data=txt_bytes, file_name="translation.txt", mime="text/plain")
    st.markdown('</div>', unsafe_allow_html=True)

    # 2. SECOND ROW: Camera and Real-time Feedback
    cam_col, side_col = st.columns([2.5, 1.5], gap="large")

    with cam_col:
        st.markdown('<div class="vision-card" style="padding:0; overflow:hidden;">', unsafe_allow_html=True)
        cam_placeholder = st.empty()
        st.markdown('</div>', unsafe_allow_html=True)

        # Controls Row
        ctrl1, ctrl2 = st.columns(2)
        with ctrl1:
            if st.button("▶ Start Engine", type="primary"):
                if res_ok:
                    st.session_state.camera_running = True
                    st.rerun()
                else:
                    st.error(res_msg)
        with ctrl2:
            if st.button("■ Stop Engine"):
                st.session_state.camera_running = False
                st.rerun()

    with side_col:
        st.markdown('<div class="vision-card">', unsafe_allow_html=True)
        st.markdown('<div class="card-title">📝 Current Signs</div>', unsafe_allow_html=True)
        sentence_ph = st.empty()
        sentence_ph.markdown(f'<div class="sentence-box" style="margin-bottom: 20px;">{st.session_state.sentence_builder.get_sentence() or "Waiting..."}</div>', unsafe_allow_html=True)

        st.markdown('</div>', unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)

        st.markdown('<div class="vision-card"><div class="card-title">📊 Diagnostics</div>', unsafe_allow_html=True)
        fps_placeholder = st.empty()
        frames_placeholder = st.empty()
        
        if not st.session_state.camera_running:
            fps_placeholder.markdown("**FPS**: 0.0")
            frames_placeholder.markdown("**Status**: Idle")
            
        st.markdown('</div>', unsafe_allow_html=True)

    # Core Camera Loop
    if st.session_state.camera_running:
        try:
            predictor = get_active_predictor()
            max_hands = lang_cfg.get("max_hands", 1)
            st.session_state.hand_detector.update_max_hands(max_hands)
        except Exception as exc:
            st.error(f"Cannot start camera: {exc}")
            st.session_state.camera_running = False
            st.stop()

        input_size = lang_cfg["input_size"]

        cap = cv2.VideoCapture(config.CAMERA_INDEX)
        if not cap.isOpened():
            st.session_state.camera_running = False
            cam_placeholder.markdown(
                '<div class="vision-card" style="border-color:var(--danger);">'
                '<div class="card-title" style="color:var(--danger);">🔴 CAMERA ERROR</div>'
                '<p>Webcam unavailable. Please check permissions or hardware connection.</p>'
                '</div>', unsafe_allow_html=True
            )
        else:
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

            while st.session_state.camera_running:
                try:
                    ret, frame = cap.read()
                except Exception as e:
                    logger.error(f"Camera read error: {e}")
                    break

                if not ret or frame is None:
                    break

                st.session_state.frame_count += 1
                fps_val = st.session_state.fps_counter.tick()

                frame = cv2.flip(frame, 1)
                display_frame = frame.copy()

                try:
                    hands = st.session_state.hand_detector.detect(frame)
                except Exception as e:
                    logger.error(f"Hand detection error: {e}")
                    hands = []
                
                # Draw status on frame
                cv2.putText(display_frame, f"Hands Detected: {len(hands)}", (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
                status_text = "Tracking..." if hands else "Searching..."
                cv2.putText(display_frame, f"Status: {status_text}", (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

                hands_to_predict = []
                if lang == config.LANG_ISL:
                    if len(hands) == 1:
                        cv2.putText(display_frame, "Please show both hands.", (20, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)
                        display_frame = draw_hand_overlay(display_frame, hands[0].bbox, hands[0].landmark_pixels, handedness=hands[0].handedness)
                    elif len(hands) >= 2:
                        hands.sort(key=lambda h: h.bbox[0])
                        hands_to_predict = hands[:2]
                else:
                    if hands:
                        hands_to_predict = [hands[0]]

                if hands_to_predict:
                    t0 = time.perf_counter()
                    
                    if len(hands_to_predict) == 1:
                        roi_input = hands_to_predict[0].roi
                    else:
                        roi_input = [h.roi for h in hands_to_predict]
                        
                    try:
                        preprocessed = preprocess_for_language(roi_input, lang)
                        top_k = predictor.predict_top_k(preprocessed, k=5)
                        pred_ms = (time.perf_counter() - t0) * 1000

                        letter, confidence = top_k[0]

                        st.session_state.total_predictions += 1
                        st.session_state.sum_confidence += confidence
                        st.session_state.last_prediction = letter
                        st.session_state.last_confidence = confidence
                        st.session_state.last_pred_time_ms = pred_ms

                        if confidence >= config.DEFAULT_CONFIDENCE_THRESHOLD:
                            for h in hands_to_predict:
                                display_frame = draw_hand_overlay(display_frame, h.bbox, h.landmark_pixels, label=letter, confidence=confidence, handedness=h.handedness)

                            stable = st.session_state.stabilizer.add_prediction(letter)
                            if stable:
                                st.session_state.sentence_builder.add_letter(stable)
                                st.session_state.prediction_history.append(stable)
                        else:
                            for h in hands_to_predict:
                                display_frame = draw_hand_overlay(display_frame, h.bbox, h.landmark_pixels, handedness=h.handedness)
                    except Exception as e:
                        logger.error(f"Inference error: {e}")
                        top_k = [("-", 0.0)] * 5
                        for h in hands_to_predict:
                            display_frame = draw_hand_overlay(display_frame, h.bbox, h.landmark_pixels, handedness=h.handedness)
                else:
                    if len(hands) > 1 and lang == config.LANG_ISL and not hands_to_predict:
                        # Should not happen as len(hands) >= 2 is handled
                        pass
                    elif len(hands) >= 2:
                        for h in hands:
                            display_frame = draw_hand_overlay(display_frame, h.bbox, h.landmark_pixels, handedness=h.handedness)

                rgb_display = cv2.cvtColor(display_frame, cv2.COLOR_BGR2RGB)
                cam_placeholder.image(rgb_display, channels="RGB", use_container_width=True)

                sentence_ph.markdown(f'<div class="sentence-box">{st.session_state.sentence_builder.get_sentence() or "Waiting for signs..."}</div>', unsafe_allow_html=True)

                fps_placeholder.markdown(f"**FPS:** {fps_val:.1f}")
                frames_placeholder.markdown(f"**Frames:** {st.session_state.frame_count}")

            cap.release()
    else:
        cam_placeholder.markdown(
            """
            <div style="text-align:center; padding:100px 20px; background: rgba(0,0,0,0.5);">
                <div style="font-size:4rem; margin-bottom:10px;">📷</div>
                <div style="color:var(--text-muted);">Camera is offline. Click <b>Start Engine</b>.</div>
            </div>
            """, unsafe_allow_html=True
        )

# ==============================================================================
# MODE 2: IMAGE UPLOAD
# ==============================================================================
elif app_mode == "Image Recognition":
    st.markdown('<div class="gradient-text">Image Processing</div>', unsafe_allow_html=True)
    st.info("💡 **Instructions:** Upload a clear image of your hands. The model will extract the hands and predict the sign. Ensure 1 hand is visible for ASL, and 2 hands for ISL.")
    with st.expander("🧠 How does Image Processing work?"):
        st.markdown(
            """
            - **Extraction**: When you upload an image, the vision engine scans the entire picture to find human hands using coordinate mapping.
            - **Normalization**: The detected hands are cropped out and resized to exactly match the model's required input resolution (e.g., 224x224 pixels).
            - **Inference**: The static frame is evaluated by the neural network to produce a confidence array for every letter in the alphabet. The highest confidence letter is returned.
            """
        )

    lang = st.session_state.selected_language

    # 1. TOP ROW: Translation Board
    st.markdown('<div class="vision-card" style="border: 2px solid var(--accent-primary); box-shadow: 0 0 30px rgba(100, 255, 218, 0.1);">', unsafe_allow_html=True)
    st.markdown('<div class="card-title" style="color: var(--accent-primary);">✨ Translation Board</div>', unsafe_allow_html=True)

    st.markdown(f'<div class="ai-sentence-box" style="font-size: 2.2rem; min-height: 120px;">{st.session_state.sentence_builder.get_sentence() or "Translation will appear here..."}</div>', unsafe_allow_html=True)

    ca1, ca2, ca3 = st.columns(3)
    with ca1:
        if st.button("🗑 Clear Translation", key="clear_img"):
            st.session_state.sentence_builder.clear()
            st.session_state.last_uploaded_file = None
            st.rerun()
    with ca2:
        if st.button("🔊 Speak Aloud", key="speak_img"):
            txt = st.session_state.sentence_builder.get_sentence()
            if txt:
                st.session_state.tts.speak(txt)
    with ca3:
        txt_bytes = Exporter.get_txt_download_bytes(st.session_state.sentence_builder.get_sentence())
        st.download_button("💾 Save to Text", data=txt_bytes, file_name="translation.txt", mime="text/plain", key="save_img")
    st.markdown('</div>', unsafe_allow_html=True)

    st.markdown('<div class="vision-card">', unsafe_allow_html=True)
    upl_ph = st.empty()
    res_ph = st.empty()
    uploaded_file = upl_ph.file_uploader("Upload Image (JPG, PNG)", type=["jpg", "jpeg", "png"])
    st.markdown('</div>', unsafe_allow_html=True)
    if uploaded_file:
        try:
            predictor = get_active_predictor()
            image = Image.open(uploaded_file)
            frame = np.array(image)
            if frame.shape[2] == 4:
                frame = cv2.cvtColor(frame, cv2.COLOR_RGBA2BGR)
            else:
                frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)

            display_frame = frame.copy()
            lang_cfg = get_active_lang_config()
            max_hands = lang_cfg.get("max_hands", 1)
            st.session_state.hand_detector.update_max_hands(max_hands)
            hands = st.session_state.hand_detector.detect(frame)
            
            hands_to_predict = []
            if lang == config.LANG_ISL:
                if len(hands) == 1:
                    res_ph.warning("Please show both hands for ISL.")
                    display_frame = draw_hand_overlay(display_frame, hands[0].bbox, hands[0].landmark_pixels, handedness=hands[0].handedness)
                elif len(hands) >= 2:
                    hands.sort(key=lambda h: h.bbox[0])
                    hands_to_predict = hands[:2]
            else:
                if hands:
                    hands_to_predict = [hands[0]]

            if hands_to_predict:
                t0 = time.perf_counter()
                roi_input = hands_to_predict[0].roi if len(hands_to_predict) == 1 else [h.roi for h in hands_to_predict]
                preprocessed = preprocess_for_language(roi_input, lang)
                top_k = predictor.predict_top_k(preprocessed, k=5)
                pred_ms = (time.perf_counter() - t0) * 1000

                letter, confidence = top_k[0]

                st.session_state.last_prediction = letter
                st.session_state.last_confidence = confidence
                st.session_state.last_pred_time_ms = pred_ms

                if confidence >= config.DEFAULT_CONFIDENCE_THRESHOLD:
                    for h in hands_to_predict:
                        display_frame = draw_hand_overlay(display_frame, h.bbox, h.landmark_pixels, label=letter, confidence=confidence, handedness=h.handedness)
                    if st.session_state.last_uploaded_file != uploaded_file.file_id:
                        st.session_state.sentence_builder.add_letter(letter)
                        st.session_state.prediction_history.append(letter)
                        st.session_state.last_uploaded_file = uploaded_file.file_id
                        st.rerun()

                rgb_display = cv2.cvtColor(display_frame, cv2.COLOR_BGR2RGB)
                res_ph.image(rgb_display, channels="RGB", use_container_width=True)
            elif not hands:
                res_ph.warning("No hand detected in the image.")
            else:
                # E.g. ISL only 1 hand detected, frame displayed above via res_ph.warning
                rgb_display = cv2.cvtColor(display_frame, cv2.COLOR_BGR2RGB)
                res_ph.image(rgb_display, channels="RGB", use_container_width=True)


        except Exception as e:
            res_ph.error(f"Error: {e}")

# ==============================================================================
# MODE 3: VIDEO PROCESSING
# ==============================================================================
elif app_mode == "Video Recognition":
    st.markdown('<div class="gradient-text">Video Processing</div>', unsafe_allow_html=True)
    st.info("💡 **Instructions:** Upload a short video file. The system will process each frame, predict the signs, and output a downloadable video with bounding boxes and translation subtitles.")
    with st.expander("🧠 How does Video Batch Processing work?"):
        st.markdown(
            """
            - **Frame Splitting**: The uploaded video is temporarily saved and split into hundreds of individual frames using OpenCV.
            - **Parallel Processing**: Each frame is independently run through the hand-tracking and neural network prediction pipeline.
            - **Subtitling**: The stabilized predictions are compiled into a sentence and overlaid directly onto the video frames.
            - **Reassembly**: The frames are stitched back together into a smooth `.mp4` file ready for download.
            """
        )
    st.markdown('<div class="vision-card">', unsafe_allow_html=True)

    lang = st.session_state.selected_language

    # Show active language
    badge_cls = "lang-badge-asl" if lang == config.LANG_ASL else "lang-badge-isl"
    lang_label = "American Sign Language (ASL)" if lang == config.LANG_ASL else "Indian Sign Language (ISL)"
    st.markdown(
        f'<p style="color:var(--text-muted); margin-bottom:12px;">Active Model: '
        f'<span class="{badge_cls}">● {lang_label}</span></p>',
        unsafe_allow_html=True,
    )

    vid_file = st.file_uploader("Upload Video (MP4, AVI, MOV)", type=["mp4", "avi", "mov"])

    if vid_file:
        st.video(vid_file)

        if st.button("⚡ Process Video", type="primary"):
            with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as tmp:
                tmp.write(vid_file.read())
                tmp_path = tmp.name

            try:
                predictor = get_active_predictor()
            except Exception as exc:
                st.error(f"Cannot start video processing: {exc}")
                st.stop()

            processor = VideoProcessor(
                st.session_state.hand_detector,
                predictor,
                st.session_state.sentence_builder,
                language=lang,
            )

            prog_bar = st.progress(0)
            status_text = st.empty()

            def update_progress(curr, total, sentence):
                pct = int((curr / total) * 100) if total > 0 else 0
                prog_bar.progress(pct)
                status_text.text(f"Processing frame {curr}/{total} | Output: {sentence}")

            with st.spinner("Initializing neural pipelines..."):
                try:
                    out_path = processor.process_video(tmp_path, progress_callback=update_progress)
                    st.success("✅ Video processing complete!")

                    dl_label = f"💾 Download Processed Video ({lang})"
                    with open(out_path, "rb") as f:
                        st.download_button(dl_label, f.read(), file_name=f"processed_{lang.lower()}.mp4", mime="video/mp4")
                except Exception as e:
                    st.error(f"Processing failed: {e}")

    st.markdown('</div>', unsafe_allow_html=True)

# ==============================================================================
# MODE 4: ANALYTICS DASHBOARD
# ==============================================================================
elif app_mode == "Analytics & Models":
    st.markdown('<div class="gradient-text">System Analytics</div>', unsafe_allow_html=True)

    lang = st.session_state.selected_language
    lang_cfg = get_active_lang_config()

    metrics = SystemMonitor.get_metrics()

    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown(f"""
        <div class="vision-card">
            <div class="card-title">💻 CPU USAGE</div>
            <div class="card-value">{metrics['cpu_percent']}%</div>
        </div>
        """, unsafe_allow_html=True)
    with col2:
        st.markdown(f"""
        <div class="vision-card">
            <div class="card-title">🧠 RAM USAGE</div>
            <div class="card-value">{metrics['ram_percent']}%</div>
            <div style="color:var(--text-muted); font-size:0.8rem; margin-top:4px;">{metrics['ram_used_gb']:.1f} GB Used</div>
        </div>
        """, unsafe_allow_html=True)
    with col3:
        avg_conf = (st.session_state.sum_confidence / st.session_state.total_predictions * 100) if st.session_state.total_predictions > 0 else 0
        st.markdown(f"""
        <div class="vision-card">
            <div class="card-title">🎯 AVG CONFIDENCE</div>
            <div class="card-value">{avg_conf:.1f}%</div>
            <div style="color:var(--text-muted); font-size:0.8rem; margin-top:4px;">Over {st.session_state.total_predictions} inferences</div>
        </div>
        """, unsafe_allow_html=True)

    # ── Live Prediction Metrics ──────────────────────────────────────
    st.markdown('<div class="vision-card">', unsafe_allow_html=True)
    st.markdown('<div class="card-title">⚡ Live Inference Metrics</div>', unsafe_allow_html=True)

    badge_cls = "lang-badge-asl" if lang == config.LANG_ASL else "lang-badge-isl"
    m1, m2, m3, m4, m5 = st.columns(5)
    with m1:
        st.markdown(f"""
        <div style="text-align:center;">
            <div class="card-title" style="justify-content:center;">🌐 LANGUAGE</div>
            <span class="{badge_cls}">● {lang}</span>
        </div>""", unsafe_allow_html=True)
    with m2:
        st.markdown(f"""
        <div style="text-align:center;">
            <div class="card-title" style="justify-content:center;">🤖 MODEL</div>
            <div style="font-size:0.9rem; font-weight:600; color:var(--text-main);">{lang_cfg['backbone']}</div>
        </div>""", unsafe_allow_html=True)
    with m3:
        isize = lang_cfg['input_size']
        st.markdown(f"""
        <div style="text-align:center;">
            <div class="card-title" style="justify-content:center;">📐 RESOLUTION</div>
            <div style="font-size:0.9rem; font-weight:600; color:var(--text-main);">{isize[0]}×{isize[1]}</div>
        </div>""", unsafe_allow_html=True)
    with m4:
        pred_letter = st.session_state.last_prediction
        pred_conf = st.session_state.last_confidence * 100
        st.markdown(f"""
        <div style="text-align:center;">
            <div class="card-title" style="justify-content:center;">🔤 PREDICTION</div>
            <div style="font-size:1.8rem; font-weight:800; color:var(--accent-primary);">{pred_letter}</div>
            <div style="font-size:0.8rem; color:var(--text-muted);">{pred_conf:.1f}%</div>
        </div>""", unsafe_allow_html=True)
    with m5:
        pred_ms = st.session_state.last_pred_time_ms
        fps_val = st.session_state.fps_counter.tick() if st.session_state.camera_running else st.session_state.fps
        st.markdown(f"""
        <div style="text-align:center;">
            <div class="card-title" style="justify-content:center;">⏱ LATENCY</div>
            <div style="font-size:0.9rem; font-weight:600; color:var(--text-main);">{pred_ms:.1f} ms</div>
            <div style="font-size:0.8rem; color:var(--text-muted);">{fps_val:.1f} FPS</div>
        </div>""", unsafe_allow_html=True)

    st.markdown('</div>', unsafe_allow_html=True)

    # ── Model Architecture Cards ──────────────────────────────────────
    st.markdown('<div class="vision-card">', unsafe_allow_html=True)
    st.markdown('<div class="card-title">🏗 Model Architecture Breakdown</div>', unsafe_allow_html=True)

    arc1, arc2 = st.columns(2)
    with arc1:
        asl_cfg = config.LANGUAGE_CONFIG[config.LANG_ASL]
        st.markdown("""
        <div style="border:1px solid rgba(100,255,218,0.2); border-radius:12px; padding:16px; margin-bottom:8px;">
            <div style="color:var(--accent-primary); font-weight:700; margin-bottom:12px; font-size:0.85rem; letter-spacing:2px;">🇺🇸 MOBILENET (ASL)</div>
        """, unsafe_allow_html=True)
        st.markdown(f"""
        <table class="model-info-table">
            <tr><td>Backbone</td><td>{asl_cfg['backbone']}</td></tr>
            <tr><td>Input Size</td><td>{asl_cfg['input_size'][0]}×{asl_cfg['input_size'][1]}×3</td></tr>
            <tr><td>Classes</td><td>{len(asl_cfg['class_labels'])}</td></tr>
            <tr><td>Preprocessing</td><td>MobileNetV3 [-1, 1]</td></tr>
            <tr><td>Validation Accuracy</td><td style="color:var(--accent-primary); font-weight:700;">{asl_cfg['validation_accuracy']}%</td></tr>
            <tr><td>Hand Detection</td><td>MediaPipe Tasks API</td></tr>
            <tr><td>LLM Engine</td><td>Grok-3-mini (xAI)</td></tr>
        </table>
        </div>""", unsafe_allow_html=True)

    with arc2:
        isl_cfg = config.LANGUAGE_CONFIG[config.LANG_ISL]
        st.markdown("""
        <div style="border:1px solid rgba(249,115,22,0.2); border-radius:12px; padding:16px; margin-bottom:8px;">
            <div style="color:var(--accent-isl); font-weight:700; margin-bottom:12px; font-size:0.85rem; letter-spacing:2px;">🇮🇳 EFFICIENTNET (ISL)</div>
        """, unsafe_allow_html=True)
        st.markdown(f"""
        <table class="model-info-table">
            <tr><td>Backbone</td><td>{isl_cfg['backbone']}</td></tr>
            <tr><td>Input Size</td><td>{isl_cfg['input_size'][0]}×{isl_cfg['input_size'][1]}×3</td></tr>
            <tr><td>Classes</td><td>{len(isl_cfg['class_labels'])}</td></tr>
            <tr><td>Preprocessing</td><td>EfficientNet [-1, 1]</td></tr>
            <tr><td>Validation Accuracy</td><td style="color:var(--accent-isl); font-weight:700;">{isl_cfg['validation_accuracy']}%</td></tr>
            <tr><td>Hand Detection</td><td>MediaPipe Tasks API</td></tr>
            <tr><td>LLM Engine</td><td>Grok-3-mini (xAI)</td></tr>
        </table>
        </div>""", unsafe_allow_html=True)

    st.markdown('</div>', unsafe_allow_html=True)

    # Download History
    if st.session_state.prediction_history:
        st.markdown('<div class="vision-card"><div class="card-title">📜 Prediction History</div>', unsafe_allow_html=True)
        csv_bytes = Exporter.get_csv_download_bytes(st.session_state.prediction_history)
        st.download_button("📥 Export History (CSV)", csv_bytes, "history.csv", "text/csv")
        st.markdown('</div>', unsafe_allow_html=True)




# ==============================================================================
# MODE 6: SETTINGS
# ==============================================================================
elif app_mode == "Settings":
    st.markdown('<div class="gradient-text">Settings</div>', unsafe_allow_html=True)

    # ── Recognition Language ──────────────────────────────────────────
    st.markdown('<div class="vision-card">', unsafe_allow_html=True)
    st.markdown('<div class="card-title">🌐 Recognition Language</div>', unsafe_allow_html=True)
    st.markdown(
        "<p style='color:var(--text-muted); font-size:0.9rem; margin-bottom:18px;'>"
        "Switching the language immediately switches the entire prediction pipeline "
        "(model, preprocessing, input resolution, and class labels).</p>",
        unsafe_allow_html=True,
    )

    settings_lang = st.radio(
        "Recognition Language",
        options=config.SUPPORTED_LANGUAGES,
        format_func=lambda x: "🇺🇸 American Sign Language (ASL)" if x == config.LANG_ASL
                              else "🇮🇳 Indian Sign Language (ISL)",
        index=config.SUPPORTED_LANGUAGES.index(st.session_state.selected_language),
        key="settings_lang_radio",
        label_visibility="collapsed",
        horizontal=True,
    )

    if settings_lang != st.session_state.selected_language:
        st.session_state.selected_language = settings_lang
        st.session_state.stabilizer = PredictionStabilizer()
        st.session_state.last_prediction = "-"
        st.session_state.last_confidence = 0.0
        st.success(f"✅ Switched to {settings_lang}. Prediction pipeline updated.")
        st.rerun()

    # Active pipeline info
    lang = st.session_state.selected_language
    lang_cfg = get_active_lang_config()
    badge_cls = "lang-badge-asl" if lang == config.LANG_ASL else "lang-badge-isl"
    isize = lang_cfg["input_size"]

    st.markdown(f"""
    <div style="margin-top:16px; padding:16px; border-radius:10px; background:rgba(255,255,255,0.03); border:1px solid rgba(255,255,255,0.06);">
        <div style="margin-bottom:8px;"><span style="color:var(--text-muted);">Active Language:</span> <span class="{badge_cls}">● {lang}</span></div>
        <div style="margin-bottom:8px;"><span style="color:var(--text-muted);">Model Backbone:</span> <span style="color:var(--text-main); font-weight:600;">{lang_cfg['backbone']}</span></div>
        <div style="margin-bottom:8px;"><span style="color:var(--text-muted);">Input Resolution:</span> <span style="color:var(--text-main); font-weight:600;">{isize[0]}×{isize[1]}</span></div>
        <div style="margin-bottom:8px;"><span style="color:var(--text-muted);">Number of Classes:</span> <span style="color:var(--text-main); font-weight:600;">{len(lang_cfg['class_labels'])}</span></div>
        <div><span style="color:var(--text-muted);">Validation Accuracy:</span> <span style="font-weight:700; color:var(--accent-primary);">{lang_cfg['validation_accuracy']}%</span></div>
    </div>
    """, unsafe_allow_html=True)
    st.markdown('</div>', unsafe_allow_html=True)

    # ── Model Status ──────────────────────────────────────────────────
    st.markdown('<div class="vision-card">', unsafe_allow_html=True)
    st.markdown('<div class="card-title">🤖 Loaded Models</div>', unsafe_allow_html=True)

    if res_ok:
        mgr: ModelManager = st.session_state.model_manager
        for lname in config.SUPPORTED_LANGUAGES:
            badge = "lang-badge-asl" if lname == config.LANG_ASL else "lang-badge-isl"
            ok = mgr.is_loaded(lname)
            status_icon = "✅" if ok else "❌"
            st.markdown(
                f'<div style="margin-bottom:10px;">{status_icon} <span class="{badge}">● {lname}</span> '
                f'<span style="color:var(--text-muted); font-size:0.85rem; margin-left:8px;">'
                f'{"Ready" if ok else mgr.failed_languages.get(lname, "Not loaded")}</span></div>',
                unsafe_allow_html=True,
            )
    else:
        st.error(res_msg)

    st.markdown('</div>', unsafe_allow_html=True)

    # ── Confidence Threshold (informational) ─────────────────────────
    st.markdown('<div class="vision-card">', unsafe_allow_html=True)
    st.markdown('<div class="card-title">⚙ Prediction Settings</div>', unsafe_allow_html=True)
    st.markdown(f"""
    <table class="model-info-table" style="width:100%">
        <tr><td>Confidence Threshold</td><td>{config.DEFAULT_CONFIDENCE_THRESHOLD * 100:.0f}%</td></tr>
        <tr><td>Stabilization Window</td><td>{config.STABILIZATION_WINDOW} frames</td></tr>
        <tr><td>Duplicate Cooldown</td><td>{config.DUPLICATE_COOLDOWN_FRAMES} frames</td></tr>
        <tr><td>Hand Detection Confidence</td><td>{config.MIN_DETECTION_CONFIDENCE * 100:.0f}%</td></tr>
    </table>
    """, unsafe_allow_html=True)
    st.markdown('</div>', unsafe_allow_html=True)
