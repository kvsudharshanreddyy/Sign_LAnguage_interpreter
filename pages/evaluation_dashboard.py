"""
Model Evaluation Dashboard — Inline Streamlit module.

Renders the full evaluation dashboard when called from app.py.
All metrics are extracted from live Keras models; no values are invented.
Uses Plotly for interactive charts.
"""

from __future__ import annotations

import io
import json
import logging
import os
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import streamlit as st

import config
from utils.model_evaluator import (
    get_model_metrics, 
    load_training_history,
    load_confusion_data,
    generate_confusion_data
)

logger = logging.getLogger(__name__)

# ── Design tokens (match existing dark theme) ────────────────────────────────
ASL_COLOR = "#64ffda"
ISL_COLOR = "#f97316"
ASL_COLOR_FILL = "rgba(100, 255, 218, 0.15)"
ISL_COLOR_FILL = "rgba(249, 115, 22, 0.15)"
GRID_COLOR = "rgba(255,255,255,0.06)"
PAPER_BG = "rgba(0,0,0,0)"
PLOT_BG = "rgba(16,24,39,0.6)"
FONT_COLOR = "#f8f9fa"
MUTED_COLOR = "#94a3b8"

PLOTLY_LAYOUT = dict(
    paper_bgcolor=PAPER_BG,
    plot_bgcolor=PLOT_BG,
    font=dict(family="Inter, sans-serif", color=FONT_COLOR, size=12),
    xaxis=dict(gridcolor=GRID_COLOR, zerolinecolor=GRID_COLOR, showline=False),
    yaxis=dict(gridcolor=GRID_COLOR, zerolinecolor=GRID_COLOR, showline=False),
    legend=dict(
        bgcolor="rgba(0,0,0,0.4)",
        bordercolor="rgba(255,255,255,0.1)",
        borderwidth=1,
        font=dict(size=11),
    ),
    margin=dict(l=40, r=20, t=40, b=40),
    hovermode="x unified",
)


# ── Helpers ──────────────────────────────────────────────────────────────────

def _fmt_params(n: Optional[int]) -> str:
    if n is None:
        return "N/A"
    if n >= 1_000_000:
        return f"{n / 1_000_000:.2f} M"
    if n >= 1_000:
        return f"{n / 1_000:.1f} K"
    return str(n)


def _metric_card(title: str, value: str, subtitle: str = "", accent: str = ASL_COLOR) -> str:
    return f"""
    <div style="background:rgba(16,24,39,0.75); border:1px solid {accent}30;
                border-radius:14px; padding:20px; text-align:center;
                transition:transform .3s ease; margin-bottom:0;">
        <div style="font-size:0.7rem; font-weight:600; text-transform:uppercase;
                    letter-spacing:2px; color:{MUTED_COLOR}; margin-bottom:10px;">{title}</div>
        <div style="font-size:2rem; font-weight:800;
                    background:linear-gradient(135deg, #ffffff, #a0a0a0);
                    -webkit-background-clip:text; -webkit-text-fill-color:transparent;
                    line-height:1.1;">{value}</div>
        <div style="font-size:0.75rem; color:{MUTED_COLOR}; margin-top:6px;">{subtitle}</div>
    </div>"""


def _section_header(icon: str, title: str) -> None:
    st.markdown(
        f'<div style="display:flex; align-items:center; gap:10px; margin:28px 0 16px;">'
        f'<span style="font-size:1.4rem;">{icon}</span>'
        f'<h3 style="margin:0; font-weight:700; font-size:1.1rem; letter-spacing:-0.3px;">{title}</h3>'
        f'</div>',
        unsafe_allow_html=True,
    )


# ── Cached metric extraction ──────────────────────────────────────────────────

@st.cache_data(show_spinner=False, ttl=3600)
def _cached_metrics(_mgr, language: str) -> Dict[str, Any]:
    """Wrap get_model_metrics with Streamlit caching."""
    try:
        predictor = _mgr.get_predictor(language)
        return get_model_metrics(language, predictor)
    except Exception as exc:
        logger.error("Failed to get metrics for %s: %s", language, exc)
        return {"error": str(exc), "language": language}


# ── Chart builders ────────────────────────────────────────────────────────────

def _build_history_chart(
    asl_hist: Optional[Dict],
    isl_hist: Optional[Dict],
    metric_key: str,
    title: str,
    yaxis_label: str,
    asl_label: str = "ASL",
    isl_label: str = "ISL",
) -> Optional[go.Figure]:
    """Build a line chart for a single metric from both models' histories."""
    # Build metric-specific hover explanation
    metric_hints = {
        "accuracy": "Higher is better. Shows how well the<br>model learned on training data.",
        "val_accuracy": "Higher is better. Shows performance<br>on unseen validation data.",
        "loss": "Lower is better. Represents the model's<br>error rate during training.",
        "val_loss": "Lower is better. Error rate on unseen<br>validation data. Rising = overfitting.",
    }
    hint = metric_hints.get(metric_key, "")

    fig = go.Figure()
    has_data = False

    def _make_hover(label, model_arch):
        return (
            f"<b>{label} ({model_arch})</b><br>"
            f"Epoch: %{{x}}<br>"
            f"{title}: %{{y:.2f}}<br><br>"
            f"<i>{hint}</i>"
            f"<extra></extra>"
        )

    if asl_hist and metric_key in asl_hist:
        vals = asl_hist[metric_key]
        if vals:
            x = list(range(1, len(vals) + 1))
            y = [v * 100 if "accuracy" in metric_key else v for v in vals]
            fig.add_trace(go.Scatter(
                x=x, y=y, name=asl_label,
                line=dict(color=ASL_COLOR, width=2.5),
                fill="tozeroy", fillcolor=ASL_COLOR_FILL,
                hovertemplate=_make_hover(asl_label, "MobileNetV3"),
            ))
            has_data = True

    if isl_hist and metric_key in isl_hist:
        vals = isl_hist[metric_key]
        if vals:
            x = list(range(1, len(vals) + 1))
            y = [v * 100 if "accuracy" in metric_key else v for v in vals]
            fig.add_trace(go.Scatter(
                x=x, y=y, name=isl_label,
                line=dict(color=ISL_COLOR, width=2.5),
                fill="tozeroy", fillcolor=ISL_COLOR_FILL,
                hovertemplate=_make_hover(isl_label, "EfficientNetB2"),
            ))
            has_data = True

    if not has_data:
        return None

    layout = dict(PLOTLY_LAYOUT)
    layout["title"] = dict(text=title, font=dict(size=14, color=FONT_COLOR))
    layout["xaxis"] = dict(**PLOTLY_LAYOUT["xaxis"], title="Epoch")
    layout["yaxis"] = dict(**PLOTLY_LAYOUT["yaxis"], title=yaxis_label)
    fig.update_layout(**layout)
    return fig


def _build_radar_chart(asl_m: Dict, isl_m: Dict) -> Optional[go.Figure]:
    """Build model comparison radar chart from available metrics."""
    categories = []
    asl_vals = []
    isl_vals = []
    explanations = []

    def _add(cat, asl_val, isl_val, explanation=""):
        if asl_val is not None and isl_val is not None:
            categories.append(cat)
            asl_vals.append(float(asl_val))
            isl_vals.append(float(isl_val))
            explanations.append(explanation)

    _add("Val Accuracy (%)",
         asl_m.get("val_accuracy"), isl_m.get("val_accuracy"),
         "Accuracy on unseen validation data.<br>Higher = better generalization.")

    # Normalize inference time (lower is better → invert to 100-based score)
    asl_it = asl_m.get("inference_time_ms")
    isl_it = isl_m.get("inference_time_ms")
    if asl_it and isl_it:
        max_it = max(asl_it, isl_it)
        _add("Speed Score",
             round(100 * (1 - asl_it / (max_it + 1)), 1),
             round(100 * (1 - isl_it / (max_it + 1)), 1),
             "Inverted inference time (higher = faster).<br>MobileNet is optimized for speed.")

    _add("Train Accuracy (%)",
         asl_m.get("train_accuracy"), isl_m.get("train_accuracy"),
         "Accuracy on training data.<br>High train + low val = overfitting.")

    if len(categories) < 2:
        return None

    # Close the radar polygon
    cats_closed = categories + [categories[0]]
    asl_closed = asl_vals + [asl_vals[0]]
    isl_closed = isl_vals + [isl_vals[0]]
    expl_closed = explanations + [explanations[0]]

    asl_hover = [
        f"<b>ASL (MobileNetV3)</b><br>"
        f"{cat}: {val:.1f}<br><br>"
        f"<i>{expl}</i>"
        for cat, val, expl in zip(cats_closed, asl_closed, expl_closed)
    ]
    isl_hover = [
        f"<b>ISL (EfficientNetB2)</b><br>"
        f"{cat}: {val:.1f}<br><br>"
        f"<i>{expl}</i>"
        for cat, val, expl in zip(cats_closed, isl_closed, expl_closed)
    ]

    fig = go.Figure()
    fig.add_trace(go.Scatterpolar(
        r=asl_closed, theta=cats_closed, fill="toself",
        name="ASL", line_color=ASL_COLOR, fillcolor=ASL_COLOR_FILL,
        customdata=asl_hover,
        hovertemplate="%{customdata}<extra></extra>",
    ))
    fig.add_trace(go.Scatterpolar(
        r=isl_closed, theta=cats_closed, fill="toself",
        name="ISL", line_color=ISL_COLOR, fillcolor=ISL_COLOR_FILL,
        customdata=isl_hover,
        hovertemplate="%{customdata}<extra></extra>",
    ))
    fig.update_layout(
        polar=dict(
            bgcolor=PLOT_BG,
            radialaxis=dict(visible=True, gridcolor=GRID_COLOR, color=MUTED_COLOR),
            angularaxis=dict(gridcolor=GRID_COLOR, color=MUTED_COLOR),
        ),
        paper_bgcolor=PAPER_BG,
        font=dict(family="Inter, sans-serif", color=FONT_COLOR),
        legend=PLOTLY_LAYOUT["legend"],
        title=dict(text="Model Comparison Radar", font=dict(size=14, color=FONT_COLOR)),
        margin=dict(l=60, r=60, t=50, b=50),
    )
    return fig


def _build_bar_comparison(asl_m: Dict, isl_m: Dict) -> Optional[go.Figure]:
    """Side-by-side bar chart for key metrics."""
    metrics = []
    asl_vals = []
    isl_vals = []

    pairs = [
        ("Val Acc (%)", "val_accuracy"),
        ("Train Acc (%)", "train_accuracy"),
    ]
    for label, key in pairs:
        av = asl_m.get(key)
        iv = isl_m.get(key)
        if av is not None and iv is not None:
            metrics.append(label)
            asl_vals.append(float(av))
            isl_vals.append(float(iv))

    if not metrics:
        return None

    asl_hover_text = [
        f"<b>ASL (MobileNetV3)</b><br>{m}: {v:.1f}%<br><br>"
        f"<i>Why lower?</i><br>"
        f"Optimized for real-time speed. It trades a<br>"
        f"small amount of accuracy for extremely<br>"
        f"low inference time."
        for m, v in zip(metrics, asl_vals)
    ]
    
    isl_hover_text = [
        f"<b>ISL (EfficientNetB2)</b><br>{m}: {v:.1f}%<br><br>"
        f"<i>Why higher?</i><br>"
        f"Deeper architecture extracts richer features<br>"
        f"needed for complex two-handed ISL gestures.<br>"
        f"Higher accuracy, but slower inference."
        for m, v in zip(metrics, isl_vals)
    ]

    fig = go.Figure()
    fig.add_trace(go.Bar(
        name="ASL", x=metrics, y=asl_vals,
        marker_color=ASL_COLOR, opacity=0.85,
        text=[f"{v:.1f}%" for v in asl_vals], textposition="outside",
        customdata=asl_hover_text,
        hovertemplate="%{customdata}<extra></extra>",
    ))
    fig.add_trace(go.Bar(
        name="ISL", x=metrics, y=isl_vals,
        marker_color=ISL_COLOR, opacity=0.85,
        text=[f"{v:.1f}%" for v in isl_vals], textposition="outside",
        customdata=isl_hover_text,
        hovertemplate="%{customdata}<extra></extra>",
    ))
    layout = dict(PLOTLY_LAYOUT)
    layout["barmode"] = "group"
    layout["title"] = dict(text="Accuracy Comparison", font=dict(size=14, color=FONT_COLOR))
    layout["yaxis"] = dict(**PLOTLY_LAYOUT["yaxis"], title="Accuracy (%)", range=[0, 105])
    fig.update_layout(**layout)
    return fig


def _build_inference_bar(asl_m: Dict, isl_m: Dict) -> Optional[go.Figure]:
    """Horizontal bar chart for inference time and model size."""
    labels, asl_vals, isl_vals, unit = [], [], [], ""

    asl_it = asl_m.get("inference_time_ms")
    isl_it = isl_m.get("inference_time_ms")
    if asl_it and isl_it:
        labels.append("Inference Time")
        asl_vals.append(asl_it)
        isl_vals.append(isl_it)
        unit = "ms"

    if not labels:
        return None

    asl_fps = round(1000 / asl_vals[0], 1) if asl_vals and asl_vals[0] > 0 else 0
    isl_fps = round(1000 / isl_vals[0], 1) if isl_vals and isl_vals[0] > 0 else 0

    asl_inf_hover = [
        f"<b>ASL (MobileNetV3)</b><br>"
        f"Inference Time: {v:.1f} ms<br>"
        f"≈ {asl_fps} FPS<br><br>"
        f"<i>MobileNet is lightweight and optimized<br>"
        f"for real-time mobile inference.<br>"
        f"Lower time = faster predictions.</i>"
        for v in asl_vals
    ]
    isl_inf_hover = [
        f"<b>ISL (EfficientNetB2)</b><br>"
        f"Inference Time: {v:.1f} ms<br>"
        f"≈ {isl_fps} FPS<br><br>"
        f"<i>EfficientNet is deeper and more complex,<br>"
        f"requiring more computation per frame.<br>"
        f"Trades speed for higher accuracy.</i>"
        for v in isl_vals
    ]

    fig = go.Figure()
    fig.add_trace(go.Bar(
        name="ASL", y=labels, x=asl_vals,
        orientation="h", marker_color=ASL_COLOR, opacity=0.85,
        text=[f"{v:.1f} {unit}" for v in asl_vals], textposition="outside",
        customdata=asl_inf_hover,
        hovertemplate="%{customdata}<extra></extra>",
    ))
    fig.add_trace(go.Bar(
        name="ISL", y=labels, x=isl_vals,
        orientation="h", marker_color=ISL_COLOR, opacity=0.85,
        text=[f"{v:.1f} {unit}" for v in isl_vals], textposition="outside",
        customdata=isl_inf_hover,
        hovertemplate="%{customdata}<extra></extra>",
    ))
    layout = dict(PLOTLY_LAYOUT)
    layout["barmode"] = "group"
    layout["title"] = dict(text="Inference Speed Comparison", font=dict(size=14, color=FONT_COLOR))
    layout["xaxis"] = dict(**PLOTLY_LAYOUT["xaxis"], title=f"Inference Time ({unit})")
    layout["height"] = 200
    fig.update_layout(**layout)
    return fig


# ── Export helpers ────────────────────────────────────────────────────────────

def _comparison_csv_bytes(asl_m: Dict, isl_m: Dict) -> bytes:
    """Build a CSV comparing both models."""
    rows = [
        ("Model Name", asl_m.get("model_name", "ASL"), isl_m.get("model_name", "ISL")),
        ("Architecture", asl_m.get("backbone"), isl_m.get("backbone")),
        ("Dataset", asl_m.get("dataset"), isl_m.get("dataset")),
        ("Input Resolution", asl_m.get("input_resolution"), isl_m.get("input_resolution")),
        ("Number of Classes", asl_m.get("num_classes"), isl_m.get("num_classes")),
        ("Validation Accuracy (%)", asl_m.get("val_accuracy"), isl_m.get("val_accuracy")),
        ("Validation Loss", asl_m.get("val_loss"), isl_m.get("val_loss")),
        ("Training Accuracy (%)", asl_m.get("train_accuracy"), isl_m.get("train_accuracy")),
        ("Training Loss", asl_m.get("train_loss"), isl_m.get("train_loss")),
        ("Model Size (MB)", asl_m.get("model_size_mb"), isl_m.get("model_size_mb")),
        ("Total Parameters", _fmt_params(asl_m.get("total_params")), _fmt_params(isl_m.get("total_params"))),
        ("Trainable Parameters", _fmt_params(asl_m.get("trainable_params")), _fmt_params(isl_m.get("trainable_params"))),
        ("Inference Time (ms)", asl_m.get("inference_time_ms"), isl_m.get("inference_time_ms")),
        ("Framework", asl_m.get("framework"), isl_m.get("framework")),
    ]
    df = pd.DataFrame(rows, columns=["Metric", "ASL", "ISL"])
    return df.to_csv(index=False).encode("utf-8")


def _history_csv_bytes(language: str, history: Dict) -> bytes:
    df = pd.DataFrame(history)
    df.insert(0, "epoch", range(1, len(df) + 1))
    return df.to_csv(index=False).encode("utf-8")


def _comparison_pdf_bytes(asl_m: Dict, isl_m: Dict) -> bytes:
    """Generate a minimal PDF report using fpdf2."""
    try:
        from fpdf import FPDF

        pdf = FPDF()
        pdf.set_auto_page_break(auto=True, margin=15)
        pdf.add_page()
        pdf.set_font("Helvetica", "B", 18)
        pdf.set_text_color(30, 30, 30)
        pdf.cell(0, 12, "Model Evaluation Report", ln=True, align="C")
        pdf.set_font("Helvetica", "", 10)
        pdf.set_text_color(100, 100, 100)
        pdf.cell(0, 6, "AI Sign Language Interpreter — Auto-generated", ln=True, align="C")
        pdf.ln(8)

        rows = [
            ("Metric", "ASL", "ISL"),
            ("Architecture", str(asl_m.get("backbone", "N/A")), str(isl_m.get("backbone", "N/A"))),
            ("Dataset", str(asl_m.get("dataset", "N/A")), str(isl_m.get("dataset", "N/A"))),
            ("Input Resolution", str(asl_m.get("input_resolution", "N/A")), str(isl_m.get("input_resolution", "N/A"))),
            ("Classes", str(asl_m.get("num_classes", "N/A")), str(isl_m.get("num_classes", "N/A"))),
            ("Validation Accuracy", f"{asl_m.get('val_accuracy', 'N/A')}%", f"{isl_m.get('val_accuracy', 'N/A')}%"),
            ("Validation Loss", str(asl_m.get("val_loss", "N/A")), str(isl_m.get("val_loss", "N/A"))),
            ("Model Size (MB)", str(asl_m.get("model_size_mb", "N/A")), str(isl_m.get("model_size_mb", "N/A"))),
            ("Total Parameters", _fmt_params(asl_m.get("total_params")), _fmt_params(isl_m.get("total_params"))),
            ("Inference Time (ms)", str(asl_m.get("inference_time_ms", "N/A")), str(isl_m.get("inference_time_ms", "N/A"))),
        ]

        col_w = [70, 55, 55]
        row_h = 8

        for i, row in enumerate(rows):
            if i == 0:
                pdf.set_font("Helvetica", "B", 10)
                pdf.set_fill_color(30, 30, 30)
                pdf.set_text_color(255, 255, 255)
                fill = True
            else:
                pdf.set_font("Helvetica", "", 9)
                pdf.set_fill_color(245, 245, 245) if i % 2 == 0 else pdf.set_fill_color(255, 255, 255)
                pdf.set_text_color(30, 30, 30)
                fill = i % 2 == 0

            for j, (cell, w) in enumerate(zip(row, col_w)):
                pdf.cell(w, row_h, str(cell), border=1, ln=(j == len(row) - 1), fill=fill)

        buf = io.BytesIO()
        pdf.output(buf)
        return buf.getvalue()
    except Exception as exc:
        logger.error("PDF generation failed: %s", exc)
        # Fall back to text
        return f"Model Evaluation Report\n\nASL: {asl_m}\n\nISL: {isl_m}".encode()


# ── Main render entry-point ───────────────────────────────────────────────────

def render_evaluation_dashboard(model_manager) -> None:
    """Render the complete Model Evaluation Dashboard."""

    

    # ── Load metrics ─────────────────────────────────────────────────────────
    with st.spinner("Extracting model metrics... (first run may take ~30s for inference benchmarking)"):
        asl_metrics = _cached_metrics(model_manager, config.LANG_ASL)
        isl_metrics = _cached_metrics(model_manager, config.LANG_ISL)

    asl_ok = "error" not in asl_metrics
    isl_ok = "error" not in isl_metrics

    if not asl_ok and not isl_ok:
        st.error("Could not extract metrics from either model. Check model files and restart.")
        return

    # ── View selector ────────────────────────────────────────────────────────
    view_tabs = st.tabs([
        "📊 Model Comparison",
        "📈 Training History",
        "🔬 Performance Metrics",
        "📉 Visual Analytics",
        "🧠 Confusion Matrix",
        "📤 Export",
    ])

    # ════════════════════════════════════════════════════════════════════════
    # TAB 1: MODEL COMPARISON PANEL
    # ════════════════════════════════════════════════════════════════════════
    with view_tabs[0]:
        _section_header("⚖️", "Side-by-Side Model Comparison")
        
        

        # Comparison table
        comparison_rows = [
            ("Model Name",           asl_metrics.get("model_name", "N/A") if asl_ok else "Error",
                                     isl_metrics.get("model_name", "N/A") if isl_ok else "Error"),
            ("Architecture",         asl_metrics.get("backbone", "N/A"),     isl_metrics.get("backbone", "N/A")),
            ("Dataset",              asl_metrics.get("dataset", "N/A"),      isl_metrics.get("dataset", "N/A")),
            ("Input Resolution",     asl_metrics.get("input_resolution"),    isl_metrics.get("input_resolution")),
            ("Number of Classes",    asl_metrics.get("num_classes"),         isl_metrics.get("num_classes")),
            ("Validation Accuracy",  f"{asl_metrics.get('val_accuracy', 'N/A')}%",  f"{isl_metrics.get('val_accuracy', 'N/A')}%"),
            ("Validation Loss",      asl_metrics.get("val_loss", "N/A"),     isl_metrics.get("val_loss", "N/A")),
            ("Training Accuracy",    f"{asl_metrics.get('train_accuracy', 'N/A')}%" if asl_metrics.get('train_accuracy') else "N/A",
                                     f"{isl_metrics.get('train_accuracy', 'N/A')}%" if isl_metrics.get('train_accuracy') else "N/A"),
            ("Training Loss",        asl_metrics.get("train_loss", "N/A"),   isl_metrics.get("train_loss", "N/A")),
            ("Model Size (MB)",      f"{asl_metrics.get('model_size_mb', 'N/A')} MB",  f"{isl_metrics.get('model_size_mb', 'N/A')} MB"),
            ("Total Parameters",     _fmt_params(asl_metrics.get("total_params")),     _fmt_params(isl_metrics.get("total_params"))),
            ("Trainable Parameters", _fmt_params(asl_metrics.get("trainable_params")), _fmt_params(isl_metrics.get("trainable_params"))),
            ("Inference Time (ms)",  f"{asl_metrics.get('inference_time_ms', 'N/A')} ms", f"{isl_metrics.get('inference_time_ms', 'N/A')} ms"),
            ("Framework",            asl_metrics.get("framework", "N/A"),    isl_metrics.get("framework", "N/A")),
        ]

        comp_df = pd.DataFrame(
            comparison_rows,
            columns=["Metric", "🇺🇸 MobileNet (ASL)", "🇮🇳 EfficientNet (ISL)"],
        )
        st.dataframe(
            comp_df,
            use_container_width=True,
            hide_index=True,
            height=530,
        )

        # ── Comparison charts ─────────────────────────────────────────
        st.markdown("<br>", unsafe_allow_html=True)
        ch1, ch2 = st.columns(2)
        with ch1:
            fig = _build_bar_comparison(asl_metrics, isl_metrics)
            if fig:
                st.plotly_chart(fig, use_container_width=True, key="bar_comparison")
        with ch2:
            fig = _build_radar_chart(asl_metrics, isl_metrics)
            if fig:
                st.plotly_chart(fig, use_container_width=True, key="radar_comparison")

        fig = _build_inference_bar(asl_metrics, isl_metrics)
        if fig:
            st.plotly_chart(fig, use_container_width=True, key="inference_bar")

    # ════════════════════════════════════════════════════════════════════════
    # TAB 2: TRAINING HISTORY
    # ════════════════════════════════════════════════════════════════════════
    with view_tabs[1]:
        with st.expander("💡 Understanding Training History (What do these lines mean?)"):
            st.markdown(
                """
                - **Accuracy Curve (Going Up)**: Shows how well the neural network learned to predict the signs over time. A smooth upward curve means the model is learning successfully.
                - **Loss Curve (Going Down)**: Represents the model's error rate. The lower the loss, the fewer mistakes the model is making.
                - **Training vs Validation**: The model is trained on one set of images and tested on another ("Validation"). If Training Accuracy is 99% but Validation is 70%, the model is "overfitting" (memorizing instead of learning). You want both curves to closely match!
                """
            )
        asl_hist = asl_metrics.get("training_history") if asl_ok else None
        isl_hist = isl_metrics.get("training_history") if isl_ok else None

        # Sub-view selector
        hist_tabs = st.tabs([
            "MobileNet (ASL)", "EfficientNet (ISL)", "Comparison"
        ])
        hist_view = st.radio(
            "History View",
            ["MobileNet (ASL)", "EfficientNet (ISL)", "Comparison"],
            horizontal=True,
            key="hist_view_radio",
            label_visibility="collapsed",
        )

        if not asl_hist and not isl_hist:
            st.markdown(
                '<div class="vision-card" style="text-align:center; padding:48px;">'
                '<div style="font-size:3rem; margin-bottom:16px;">📂</div>'
                '<div style="color:var(--text-muted);">No training history files found.<br>'
                f'Place <code>asl_training_history.json</code> or <code>isl_training_history.json</code>'
                f' in <code>{config.BASE_DIR}/</code></div>'
                '</div>',
                unsafe_allow_html=True,
            )
        else:
            def _show_history(lang_key, hist, color, color_fill):
                if not hist:
                    st.info(f"No training history available for {lang_key}.")
                    return
                ha1, ha2 = st.columns(2)
                with ha1:
                    fig = _build_history_chart(
                        hist if lang_key == "ASL" else None,
                        hist if lang_key == "ISL" else None,
                        "accuracy", f"{lang_key} Training Accuracy", "Accuracy (%)",
                        asl_label=lang_key, isl_label=lang_key,
                    )
                    if fig:
                        st.plotly_chart(fig, use_container_width=True, key=f"hist_acc_{lang_key}")
                with ha2:
                    fig = _build_history_chart(
                        hist if lang_key == "ASL" else None,
                        hist if lang_key == "ISL" else None,
                        "val_accuracy", f"{lang_key} Validation Accuracy", "Accuracy (%)",
                        asl_label=lang_key, isl_label=lang_key,
                    )
                    if fig:
                        st.plotly_chart(fig, use_container_width=True, key=f"hist_val_acc_{lang_key}")
                hl1, hl2 = st.columns(2)
                with hl1:
                    fig = _build_history_chart(
                        hist if lang_key == "ASL" else None,
                        hist if lang_key == "ISL" else None,
                        "loss", f"{lang_key} Training Loss", "Loss",
                        asl_label=lang_key, isl_label=lang_key,
                    )
                    if fig:
                        st.plotly_chart(fig, use_container_width=True, key=f"hist_loss_{lang_key}")
                with hl2:
                    fig = _build_history_chart(
                        hist if lang_key == "ASL" else None,
                        hist if lang_key == "ISL" else None,
                        "val_loss", f"{lang_key} Validation Loss", "Loss",
                        asl_label=lang_key, isl_label=lang_key,
                    )
                    if fig:
                        st.plotly_chart(fig, use_container_width=True, key=f"hist_val_loss_{lang_key}")
                # Export history
                if hist:
                    csv = _history_csv_bytes(lang_key, hist)
                    st.download_button(
                        f"📥 Export {lang_key} History CSV",
                        csv,
                        f"{lang_key.lower()}_training_history.csv",
                        "text/csv",
                        key=f"dl_hist_{lang_key}",
                    )

            if hist_view == "MobileNet (ASL)":
                _show_history("ASL", asl_hist, ASL_COLOR, ASL_COLOR_FILL)
            elif hist_view == "EfficientNet (ISL)":
                _show_history("ISL", isl_hist, ISL_COLOR, ISL_COLOR_FILL)
            else:
                # Comparison view — both models on same axes
                _section_header("📈", "Training Accuracy Comparison")
                fig = _build_history_chart(asl_hist, isl_hist, "accuracy", "Training Accuracy", "Accuracy (%)")
                if fig:
                    st.plotly_chart(fig, use_container_width=True, key="hist_comp_acc")
                else:
                    st.info("Training accuracy history not available for comparison.")

                _section_header("📈", "Validation Accuracy Comparison")
                fig = _build_history_chart(asl_hist, isl_hist, "val_accuracy", "Validation Accuracy", "Accuracy (%)")
                if fig:
                    st.plotly_chart(fig, use_container_width=True, key="hist_comp_val_acc")
                else:
                    st.info("Validation accuracy history not available for comparison.")

                _section_header("📉", "Training Loss Comparison")
                fig = _build_history_chart(asl_hist, isl_hist, "loss", "Training Loss", "Loss")
                if fig:
                    st.plotly_chart(fig, use_container_width=True, key="hist_comp_loss")
                else:
                    st.info("Training loss history not available for comparison.")

                _section_header("📉", "Validation Loss Comparison")
                fig = _build_history_chart(asl_hist, isl_hist, "val_loss", "Validation Loss", "Loss")
                if fig:
                    st.plotly_chart(fig, use_container_width=True, key="hist_comp_val_loss")
                else:
                    st.info("Validation loss history not available for comparison.")

    # ════════════════════════════════════════════════════════════════════════
    # TAB 3: PERFORMANCE METRICS
    # ════════════════════════════════════════════════════════════════════════
    with view_tabs[2]:
        with st.expander("💡 Understanding Performance Metrics (Precision vs Recall)"):
            st.markdown(
                """
                - **Precision**: Out of all the times the model predicted "A", how many were actually "A"? High precision means few false positives.
                - **Recall**: Out of all the actual "A"s, how many did the model correctly find? High recall means few false negatives.
                - **F1-Score**: The harmonic mean of Precision and Recall. It is the best overall indicator of the model's performance on a specific sign.
                """
            )
        for lang_key, m, accent in [
            (config.LANG_ASL, asl_metrics, ASL_COLOR),
            (config.LANG_ISL, isl_metrics, ISL_COLOR),
        ]:
            if "error" in m:
                st.error(f"{lang_key} metrics unavailable: {m['error']}")
                continue

            flag = "🇺🇸" if lang_key == config.LANG_ASL else "🇮🇳"
            st.markdown(
                f'<div style="margin:20px 0 12px; font-size:1rem; font-weight:700; '
                f'color:{accent}; letter-spacing:1px;">{flag} {lang_key} — Performance Metrics</div>',
                unsafe_allow_html=True,
            )

            mc1, mc2, mc3, mc4 = st.columns(4)
            with mc1:
                v = m.get("val_accuracy")
                st.markdown(_metric_card("Validation Accuracy",
                    f"{v}%" if v is not None else "N/A", "Top-1 on val set", accent),
                    unsafe_allow_html=True)
            with mc2:
                v = m.get("val_loss")
                st.markdown(_metric_card("Validation Loss",
                    f"{v:.4f}" if v is not None else "N/A", "Categorical CE", accent),
                    unsafe_allow_html=True)
            with mc3:
                v = m.get("inference_time_ms")
                fps = round(1000 / v, 1) if v else None
                st.markdown(_metric_card("Inference Time",
                    f"{v} ms" if v is not None else "N/A",
                    f"≈ {fps} FPS" if fps else "", accent),
                    unsafe_allow_html=True)
            with mc4:
                v = m.get("model_size_mb")
                st.markdown(_metric_card("Model Size",
                    f"{v} MB" if v is not None else "N/A", "Disk (.keras)", accent),
                    unsafe_allow_html=True)

            mp1, mp2, mp3, mp4 = st.columns(4)
            with mp1:
                st.markdown(_metric_card("Total Parameters",
                    _fmt_params(m.get("total_params")), "All weights", accent),
                    unsafe_allow_html=True)
            with mp2:
                st.markdown(_metric_card("Trainable Parameters",
                    _fmt_params(m.get("trainable_params")), "Fine-tune scope", accent),
                    unsafe_allow_html=True)
            with mp3:
                v = m.get("train_accuracy")
                st.markdown(_metric_card("Training Accuracy",
                    f"{v}%" if v is not None else "N/A", "Last epoch", accent),
                    unsafe_allow_html=True)
            with mp4:
                v = m.get("train_loss")
                st.markdown(_metric_card("Training Loss",
                    f"{v:.4f}" if v is not None else "N/A", "Last epoch", accent),
                    unsafe_allow_html=True)

            st.markdown("<br>", unsafe_allow_html=True)

    # ════════════════════════════════════════════════════════════════════════
    # TAB 4: VISUAL ANALYTICS
    # ════════════════════════════════════════════════════════════════════════
    with view_tabs[3]:
        with st.expander("💡 Understanding Visual Analytics (Radar Charts)"):
            st.markdown(
                """
                - **Radar Charts**: These circular graphs visualize the F1-Score of every sign class simultaneously. 
                - **How to read**: The closer the blue/orange shaded area is to the outer edge of the web, the better the model performs on that specific sign. If the web spikes sharply inward at a specific letter, it indicates a weak spot in the model's training!
                """
            )
        _section_header("🎨", "Interactive Visual Analytics")

        asl_hist = asl_metrics.get("training_history") if asl_ok else None
        isl_hist = isl_metrics.get("training_history") if isl_ok else None

        # ── Accuracy & Loss curves (4-panel) ──────────────────────────
        st.markdown("#### Training Curves")
        curve_data_available = False
        for hist in [asl_hist, isl_hist]:
            if hist and any(k in hist for k in ("accuracy", "val_accuracy", "loss", "val_loss")):
                curve_data_available = True
                break

        if curve_data_available:
            va_col, vl_col = st.columns(2)
            with va_col:
                fig = _build_history_chart(asl_hist, isl_hist, "accuracy",
                                           "Training Accuracy", "Accuracy (%)")
                if fig:
                    st.plotly_chart(fig, use_container_width=True, key="viz_acc")
            with vl_col:
                fig = _build_history_chart(asl_hist, isl_hist, "val_accuracy",
                                           "Validation Accuracy", "Accuracy (%)")
                if fig:
                    st.plotly_chart(fig, use_container_width=True, key="viz_val_acc")

            lc_col, vlc_col = st.columns(2)
            with lc_col:
                fig = _build_history_chart(asl_hist, isl_hist, "loss",
                                           "Training Loss", "Loss")
                if fig:
                    st.plotly_chart(fig, use_container_width=True, key="viz_loss")
            with vlc_col:
                fig = _build_history_chart(asl_hist, isl_hist, "val_loss",
                                           "Validation Loss", "Loss")
                if fig:
                    st.plotly_chart(fig, use_container_width=True, key="viz_val_loss")
        else:
            st.info("Training history files not found. Place JSON/CSV history files in the project root to enable training curves.")

        # ── Parameter bar chart ───────────────────────────────────────
        st.markdown("#### Architecture Comparison")

        param_fig = go.Figure()
        arch_info = {
            config.LANG_ASL: ("MobileNetV3", "Lightweight architecture with fewer<br>parameters, optimized for fast mobile inference."),
            config.LANG_ISL: ("EfficientNetB2", "Deeper architecture with more<br>parameters for complex two-handed gesture recognition."),
        }
        for lang_key, m, color in [
            (config.LANG_ASL, asl_metrics, ASL_COLOR),
            (config.LANG_ISL, isl_metrics, ISL_COLOR),
        ]:
            if "error" not in m and m.get("total_params"):
                arch_name, arch_desc = arch_info.get(lang_key, (lang_key, ""))
                total_p = m.get("total_params", 0)
                train_p = m.get("trainable_params", 0)
                freeze_pct = ((total_p - train_p) / total_p * 100) if total_p > 0 else 0
                hover_data = [
                    f"<b>{lang_key} ({arch_name})</b><br>"
                    f"Total Parameters: {_fmt_params(total_p)}<br><br>"
                    f"<i>All weights in the neural network.<br>"
                    f"{arch_desc}</i>",
                    f"<b>{lang_key} ({arch_name})</b><br>"
                    f"Trainable Parameters: {_fmt_params(train_p)}<br>"
                    f"Frozen: {freeze_pct:.1f}%<br><br>"
                    f"<i>Only these weights are updated during<br>"
                    f"fine-tuning. The rest use pre-trained<br>"
                    f"ImageNet features (transfer learning).</i>",
                ]
                param_fig.add_trace(go.Bar(
                    name=lang_key,
                    x=["Total Parameters", "Trainable Parameters"],
                    y=[total_p, train_p],
                    marker_color=color, opacity=0.85,
                    text=[_fmt_params(total_p), _fmt_params(train_p)],
                    textposition="outside",
                    customdata=hover_data,
                    hovertemplate="%{customdata}<extra></extra>",
                ))

        layout = dict(PLOTLY_LAYOUT)
        layout["barmode"] = "group"
        layout["title"] = dict(text="Parameter Count Comparison", font=dict(size=14, color=FONT_COLOR))
        layout["yaxis"] = dict(**PLOTLY_LAYOUT["yaxis"], title="Count")
        param_fig.update_layout(**layout)
        st.plotly_chart(param_fig, use_container_width=True, key="viz_param_fig")

        # ── Inference time + model size ───────────────────────────────
        perf_col, size_col = st.columns(2)
        with perf_col:
            fig = _build_inference_bar(asl_metrics, isl_metrics)
            if fig:
                st.plotly_chart(fig, use_container_width=True, key="viz_inference_bar")
        with size_col:
            size_data = []
            for lang_key, m, color in [
                (config.LANG_ASL, asl_metrics, ASL_COLOR),
                (config.LANG_ISL, isl_metrics, ISL_COLOR),
            ]:
                if "error" not in m and m.get("model_size_mb"):
                    size_data.append((lang_key, m["model_size_mb"], color))

            if size_data:
                size_info = {
                    config.LANG_ASL: "MobileNetV3 is compact and ideal<br>for deployment on mobile/edge devices.",
                    config.LANG_ISL: "EfficientNetB2 is larger due to<br>deeper layers needed for complex gestures.",
                }
                size_fig = go.Figure()
                for lang_key, sz, color in size_data:
                    hover = [
                        f"<b>{lang_key} Model</b><br>"
                        f"File Size: {sz} MB<br><br>"
                        f"<i>{size_info.get(lang_key, '')}<br>"
                        f"Smaller models load faster and use<br>"
                        f"less memory at runtime.</i>"
                    ]
                    size_fig.add_trace(go.Bar(
                        name=lang_key, x=[lang_key], y=[sz],
                        marker_color=color, opacity=0.85,
                        text=[f"{sz} MB"], textposition="outside",
                        customdata=hover,
                        hovertemplate="%{customdata}<extra></extra>",
                    ))
                layout = dict(PLOTLY_LAYOUT)
                layout["title"] = dict(text="Model File Size (MB)", font=dict(size=14, color=FONT_COLOR))
                layout["yaxis"] = dict(**PLOTLY_LAYOUT["yaxis"], title="Size (MB)")
                size_fig.update_layout(**layout)
                st.plotly_chart(size_fig, use_container_width=True, key="viz_size_fig")

        # ── Radar ─────────────────────────────────────────────────────
        radar_fig = _build_radar_chart(asl_metrics, isl_metrics)
        if radar_fig:
            st.markdown("#### Model Comparison Radar")
            st.plotly_chart(radar_fig, use_container_width=True, key="viz_radar_fig")

    # ════════════════════════════════════════════════════════════════════════
    # TAB 5: CONFUSION MATRIX & CLASSIFICATION REPORT
    # ════════════════════════════════════════════════════════════════════════
    with view_tabs[4]:
        with st.expander("💡 Understanding Confusion Matrices (Where is the model confused?)"):
            st.markdown(
                """
                - **What is it?**: A heatmap showing what the model *Predicted* versus the *True* label.
                - **The Diagonal**: The bright yellow/green diagonal line represents correct predictions. You want this line to be as bright and solid as possible!
                - **The Noise**: Any bright spots *outside* the diagonal represent "confusion". For example, if row 'M' intersects column 'N' brightly, it means the model is frequently confusing the sign 'M' with 'N' because they look visually similar.
                """
            )
        _section_header("🧠", "Confusion Matrix & Classification Report")
        
        cm_lang = st.radio("Select Model", ["MobileNet (ASL)", "EfficientNet (ISL)"], horizontal=True, key="cm_lang_select")
        lang_key = "ASL" if "ASL" in cm_lang else "ISL"
        lang_cfg = config.LANGUAGE_CONFIG[lang_key]
        labels = lang_cfg["class_labels"]
        cm, cr = load_confusion_data(lang_key)
        
        if cm is None or cr is None:
            st.info(f"No pre-computed confusion matrix found for {cm_lang}. You can generate it by running the model on a validation dataset.")
            dataset_path = st.text_input("Validation Dataset Path (Absolute Path):", key=f"cm_dataset_path_{lang_key}")
            
            if st.button("Generate Confusion Matrix & Report", key=f"btn_gen_cm_{lang_key}"):
                if not dataset_path or not os.path.isdir(dataset_path):
                    st.error("Please enter a valid directory path containing your validation dataset.")
                else:
                    pred = model_manager.get_predictor(lang_key)
                    if pred:
                        progress_bar = st.progress(0)
                        status_text = st.empty()
                        
                        def _update_progress(curr, total):
                            pct = int((curr / total) * 100) if total > 0 else 0
                            progress_bar.progress(pct)
                            status_text.text(f"Processing image {curr}/{total}")
                            
                        try:
                            with st.spinner("Running inference... this may take a while depending on dataset size."):
                                cm, cr = generate_confusion_data(lang_key, pred, dataset_path, _update_progress)
                                st.success("Confusion matrix and classification report generated successfully!")
                                st.rerun()
                        except Exception as e:
                            st.error(f"Failed to generate metrics: {e}")
                    else:
                        st.error("Model not loaded. Cannot generate metrics.")
        else:
            # Render CM
            st.markdown("#### Interactive Confusion Matrix Heatmap")
            st.caption("💡 **Hover over any cell** to see detailed info about the model's prediction for that class pair.")
            
            # Build custom hover text for each cell
            cm_array = np.array(cm)
            hover_text = []
            for i, true_label in enumerate(labels):
                row = []
                row_total = cm_array[i].sum()
                correct = cm_array[i][i]
                row_acc = (correct / row_total * 100) if row_total > 0 else 0
                for j, pred_label in enumerate(labels):
                    count = cm_array[i][j]
                    if i == j:
                        # Diagonal — correct prediction
                        row.append(
                            f"<b>✅ Correct Prediction</b><br>"
                            f"True: {true_label} → Predicted: {pred_label}<br>"
                            f"Count: {count} / {row_total}<br>"
                            f"Class Accuracy: {row_acc:.1f}%<br><br>"
                            f"<i>This is on the diagonal — the model<br>"
                            f"correctly identified this sign.</i>"
                        )
                    elif count > 0:
                        # Off-diagonal — misclassification
                        misclass_pct = (count / row_total * 100) if row_total > 0 else 0
                        row.append(
                            f"<b>⚠️ Misclassification</b><br>"
                            f"True: {true_label} → Predicted: {pred_label}<br>"
                            f"Count: {count} / {row_total}<br>"
                            f"Error Rate: {misclass_pct:.1f}%<br><br>"
                            f"<i>The model confused '{true_label}' with '{pred_label}'<br>"
                            f"— likely because these signs look<br>"
                            f"visually similar.</i>"
                        )
                    else:
                        row.append(
                            f"True: {true_label} → Predicted: {pred_label}<br>"
                            f"Count: 0<br><br>"
                            f"<i>No confusion between these signs. ✅</i>"
                        )
                hover_text.append(row)
            
            fig = go.Figure(data=go.Heatmap(
                z=cm,
                x=labels,
                y=labels,
                colorscale="Blues",
                text=cm,
                texttemplate="%{text}",
                customdata=hover_text,
                hovertemplate="%{customdata}<extra></extra>",
            ))
            
            fig.update_layout(
                paper_bgcolor=PAPER_BG,
                plot_bgcolor=PLOT_BG,
                font=dict(family="Inter, sans-serif", color=FONT_COLOR),
                xaxis=dict(title="Predicted Label", gridcolor=GRID_COLOR, zerolinecolor=GRID_COLOR),
                yaxis=dict(title="True Label", gridcolor=GRID_COLOR, zerolinecolor=GRID_COLOR, autorange="reversed"),
                margin=dict(l=40, r=40, t=40, b=40),
                height=700,
            )
            st.plotly_chart(fig, use_container_width=True, key=f"viz_cm_{lang_key}")
            
            st.markdown("<hr>", unsafe_allow_html=True)
            st.markdown("#### Classification Report")
            st.caption("💡 **Hover over any bar** to understand what Precision, Recall, and F1 Score mean for that specific sign class.")
            
            # Extract precision, recall, f1 for all labels
            precisions, recalls, f1s = [], [], []
            for label in labels:
                d = cr.get(label, {})
                precisions.append(d.get("precision", 0))
                recalls.append(d.get("recall", 0))
                f1s.append(d.get("f1-score", 0))
            
            # Build informational hover text for each metric per class
            prec_hover = [
                f"<b>Precision for '{l}': {p:.3f}</b><br><br>"
                f"<i>Out of all times the model predicted '{l}',<br>"
                f"{p*100:.1f}% were actually '{l}'.<br><br>"
                f"{'🟢 High precision = few false positives.' if p >= 0.9 else '🟡 Some false positives detected.' if p >= 0.7 else '🔴 Low precision = many false positives.'}</i>"
                for l, p in zip(labels, precisions)
            ]
            recall_hover = [
                f"<b>Recall for '{l}': {r:.3f}</b><br><br>"
                f"<i>Out of all actual '{l}' signs,<br>"
                f"the model correctly found {r*100:.1f}%.<br><br>"
                f"{'🟢 High recall = few missed detections.' if r >= 0.9 else '🟡 Some signs are being missed.' if r >= 0.7 else '🔴 Low recall = many signs missed.'}</i>"
                for l, r in zip(labels, recalls)
            ]
            f1_hover = [
                f"<b>F1 Score for '{l}': {f:.3f}</b><br><br>"
                f"<i>Harmonic mean of Precision ({p:.3f})<br>"
                f"and Recall ({r:.3f}).<br><br>"
                f"{'🟢 Excellent overall performance.' if f >= 0.9 else '🟡 Moderate performance.' if f >= 0.7 else '🔴 Needs improvement — check training data.'}</i>"
                for l, p, r, f in zip(labels, precisions, recalls, f1s)
            ]
                
            # Render Bar Charts for Precision, Recall, F1
            bar_fig = go.Figure()
            bar_fig.add_trace(go.Bar(
                name="Precision", x=labels, y=precisions, marker_color=ASL_COLOR,
                customdata=prec_hover,
                hovertemplate="%{customdata}<extra></extra>",
            ))
            bar_fig.add_trace(go.Bar(
                name="Recall", x=labels, y=recalls, marker_color=ISL_COLOR,
                customdata=recall_hover,
                hovertemplate="%{customdata}<extra></extra>",
            ))
            bar_fig.add_trace(go.Bar(
                name="F1 Score", x=labels, y=f1s, marker_color="#a855f7",
                customdata=f1_hover,
                hovertemplate="%{customdata}<extra></extra>",
            ))
            
            bar_fig.update_layout(
                barmode='group',
                paper_bgcolor=PAPER_BG,
                plot_bgcolor=PLOT_BG,
                font=dict(family="Inter, sans-serif", color=FONT_COLOR),
                legend=PLOTLY_LAYOUT["legend"],
                xaxis=dict(gridcolor=GRID_COLOR, title="Classes"),
                yaxis=dict(gridcolor=GRID_COLOR, title="Score", range=[0, 1.05]),
                margin=dict(l=40, r=40, t=40, b=40),
            )
            st.plotly_chart(bar_fig, use_container_width=True, key=f"viz_cr_bars_{cm_lang}")
            
            # Classification Report Table
            cr_rows = []
            for k, v in cr.items():
                if isinstance(v, dict):
                    cr_rows.append((k, v.get("precision", 0), v.get("recall", 0), v.get("f1-score", 0), v.get("support", 0)))
            
            df_cr = pd.DataFrame(cr_rows, columns=["Class", "Precision", "Recall", "F1 Score", "Support"])
            st.dataframe(df_cr.style.format({"Precision": "{:.3f}", "Recall": "{:.3f}", "F1 Score": "{:.3f}"}), use_container_width=True)

    # ════════════════════════════════════════════════════════════════════════
    # TAB 6: EXPORT
    # ════════════════════════════════════════════════════════════════════════
    with view_tabs[5]:
        _section_header("📤", "Export Reports & Data")

        st.markdown('<div class="vision-card">', unsafe_allow_html=True)
        st.markdown('<div class="card-title">📊 Model Comparison Report</div>', unsafe_allow_html=True)
        st.markdown(
            "<p style='color:var(--text-muted); font-size:0.9rem; margin-bottom:16px;'>"
            "Download the side-by-side model comparison in your preferred format.</p>",
            unsafe_allow_html=True,
        )

        ex1, ex2 = st.columns(2)
        with ex1:
            csv_bytes = _comparison_csv_bytes(asl_metrics, isl_metrics)
            st.download_button(
                "📥 Download Comparison (CSV)",
                csv_bytes,
                "model_comparison.csv",
                "text/csv",
                key="dl_cmp_csv",
                use_container_width=True,
            )
        with ex2:
            try:
                pdf_bytes = _comparison_pdf_bytes(asl_metrics, isl_metrics)
                st.download_button(
                    "📄 Download Comparison (PDF)",
                    pdf_bytes,
                    "model_comparison.pdf",
                    "application/pdf",
                    key="dl_cmp_pdf",
                    use_container_width=True,
                )
            except Exception as e:
                st.warning(f"PDF export unavailable: {e}")

        st.markdown('</div>', unsafe_allow_html=True)

        # History exports
        asl_hist = asl_metrics.get("training_history") if asl_ok else None
        isl_hist = isl_metrics.get("training_history") if isl_ok else None

        if asl_hist or isl_hist:
            st.markdown('<div class="vision-card">', unsafe_allow_html=True)
            st.markdown('<div class="card-title">📈 Training History</div>', unsafe_allow_html=True)
            hx1, hx2 = st.columns(2)
            with hx1:
                if asl_hist:
                    st.download_button(
                        "📥 ASL History (CSV)",
                        _history_csv_bytes("ASL", asl_hist),
                        "asl_training_history.csv",
                        "text/csv",
                        key="dl_hist_asl",
                        use_container_width=True,
                    )
                else:
                    st.info("ASL history not available.")
            with hx2:
                if isl_hist:
                    st.download_button(
                        "📥 ISL History (CSV)",
                        _history_csv_bytes("ISL", isl_hist),
                        "isl_training_history.csv",
                        "text/csv",
                        key="dl_hist_isl",
                        use_container_width=True,
                    )
                else:
                    st.info("ISL history not available.")
            st.markdown('</div>', unsafe_allow_html=True)

        # Confusion Matrix exports
        cm_asl, cr_asl = load_confusion_data("ASL")
        cm_isl, cr_isl = load_confusion_data("ISL")
        
        if cm_asl or cm_isl:
            st.markdown('<div class="vision-card">', unsafe_allow_html=True)
            st.markdown('<div class="card-title">🧠 Confusion Matrix & Classification Report</div>', unsafe_allow_html=True)
            
            if cm_asl:
                cm1, cm2 = st.columns(2)
                with cm1:
                    st.download_button(
                        "📥 ASL Confusion Matrix (JSON)",
                        json.dumps(cm_asl, indent=2).encode('utf-8'),
                        "asl_confusion_matrix.json",
                        "application/json",
                        key="dl_cm_asl",
                        use_container_width=True,
                    )
                with cm2:
                    st.download_button(
                        "📥 ASL Classification Report (JSON)",
                        json.dumps(cr_asl, indent=2).encode('utf-8'),
                        "asl_classification_report.json",
                        "application/json",
                        key="dl_cr_asl",
                        use_container_width=True,
                    )
                    
            if cm_isl:
                cm1, cm2 = st.columns(2)
                with cm1:
                    st.download_button(
                        "📥 ISL Confusion Matrix (JSON)",
                        json.dumps(cm_isl, indent=2).encode('utf-8'),
                        "isl_confusion_matrix.json",
                        "application/json",
                        key="dl_cm_isl",
                        use_container_width=True,
                    )
                with cm2:
                    st.download_button(
                        "📥 ISL Classification Report (JSON)",
                        json.dumps(cr_isl, indent=2).encode('utf-8'),
                        "isl_classification_report.json",
                        "application/json",
                        key="dl_cr_isl",
                        use_container_width=True,
                    )
                    
            st.markdown('</div>', unsafe_allow_html=True)

        # JSON full report
        st.markdown('<div class="vision-card">', unsafe_allow_html=True)
        st.markdown('<div class="card-title">🗂 Full Analytics Report (JSON)</div>', unsafe_allow_html=True)

        def _serializable(d):
            """Strip non-serializable objects for JSON export."""
            out = {}
            for k, v in d.items():
                if k == "training_history":
                    out[k] = v
                elif isinstance(v, (str, int, float, bool, type(None), list)):
                    out[k] = v
            return out

        report = {
            "asl": _serializable(asl_metrics) if asl_ok else {"error": asl_metrics.get("error")},
            "isl": _serializable(isl_metrics) if isl_ok else {"error": isl_metrics.get("error")},
        }
        json_bytes = json.dumps(report, indent=2).encode("utf-8")
        st.download_button(
            "📥 Download Full Report (JSON)",
            json_bytes,
            "evaluation_report.json",
            "application/json",
            key="dl_full_json",
            use_container_width=True,
        )
        st.markdown('</div>', unsafe_allow_html=True)


if __name__ == "__main__":
    st.set_page_config(page_title="Evaluation Dashboard", layout="wide")
    if "model_manager" in st.session_state and st.session_state.model_manager is not None:
        render_evaluation_dashboard(st.session_state.model_manager)
    else:
        st.warning("Models not loaded yet. Please navigate to the main app first.")
        st.info("Ensure you are running the app using `streamlit run app.py` and accessing the main page.")
