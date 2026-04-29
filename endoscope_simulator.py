"""
Endoscopic Imaging System - Simulator
SBE3220 - Medical Equipment II  |  Task 02
====================================================
Web-based simulation of an endoscope system using the Kvasir-SEG polyp
dataset. Implements illumination control, navigation, image capture,
real-time display, noise reduction (Gaussian), contrast enhancement
(CLAHE), and shape / colour / texture feature extraction.

HOW TO RUN
----------
1) pip install -r requirements.txt
2) Place the Kvasir-SEG dataset alongside the script:
       ./Kvasir-SEG/images/  -> *.jpg endoscope frames
       ./Kvasir-SEG/masks/   -> *.jpg polyp masks (same filenames)
3) python endoscope_simulator.py
4) Open http://127.0.0.1:8050 in a browser.

KEYBOARD
--------
   Arrow Left   -> Previous frame
   Arrow Right  -> Next frame
   Space        -> Capture current frame
"""

import os
import io
import base64
from datetime import datetime

import numpy as np
import cv2
from PIL import Image

import dash
from dash import dcc, html, Input, Output, State, callback_context
import dash_bootstrap_components as dbc
import plotly.graph_objects as go


# ============================================================
# CONFIGURATION
# ============================================================
IMAGE_FOLDER = "./Kvasir-SEG/images"
MASK_FOLDER = "./Kvasir-SEG/masks"
CAPTURE_FOLDER = "./captures"
os.makedirs(CAPTURE_FOLDER, exist_ok=True)


def load_image_files():
    if not os.path.exists(IMAGE_FOLDER):
        return []
    return sorted([
        f for f in os.listdir(IMAGE_FOLDER)
        if f.lower().endswith(('.jpg', '.jpeg', '.png'))
    ])


IMAGE_FILES = load_image_files()


# ============================================================
# IMAGE PROCESSING
# ============================================================
def load_image(idx):
    if not IMAGE_FILES:
        img = np.zeros((480, 720, 3), dtype=np.uint8)
        cv2.putText(img, "NO SIGNAL", (260, 230),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.1, (180, 180, 180), 2,
                    cv2.LINE_AA)
        cv2.putText(img, "Place Kvasir-SEG images under ./Kvasir-SEG/images",
                    (130, 270), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                    (130, 130, 130), 1, cv2.LINE_AA)
        return img
    idx = idx % len(IMAGE_FILES)
    path = os.path.join(IMAGE_FOLDER, IMAGE_FILES[idx])
    img = cv2.imread(path)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def load_mask(idx):
    if not IMAGE_FILES or not os.path.exists(MASK_FOLDER):
        return None
    idx = idx % len(IMAGE_FILES)
    path = os.path.join(MASK_FOLDER, IMAGE_FILES[idx])
    if os.path.exists(path):
        return cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    return None


def adjust_brightness(img, intensity):
    factor = intensity / 50.0
    out = img.astype(np.float32) * factor
    return np.clip(out, 0, 255).astype(np.uint8)


def reduce_noise(img):
    return cv2.GaussianBlur(img, (5, 5), 0)


def enhance_contrast(img):
    lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    l = clahe.apply(l)
    return cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2RGB)


def overlay_mask(img, mask, alpha=0.4):
    if mask is None:
        return img
    overlay = np.zeros_like(img)
    overlay[mask > 127] = [94, 234, 212]
    return cv2.addWeighted(img, 1.0, overlay, alpha, 0)


def extract_color_features(img):
    hist_r = cv2.calcHist([img], [0], None, [32], [0, 256]).flatten()
    hist_g = cv2.calcHist([img], [1], None, [32], [0, 256]).flatten()
    hist_b = cv2.calcHist([img], [2], None, [32], [0, 256]).flatten()
    return hist_r, hist_g, hist_b


def extract_shape_features(mask):
    if mask is None:
        return None
    binary = (mask > 127).astype(np.uint8) * 255
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return {"area": 0, "perimeter": 0, "circularity": 0.0, "count": 0}
    largest = max(contours, key=cv2.contourArea)
    area = cv2.contourArea(largest)
    perimeter = cv2.arcLength(largest, True)
    circularity = (4 * np.pi * area / (perimeter ** 2)) if perimeter > 0 else 0
    return {
        "area": int(area),
        "perimeter": int(perimeter),
        "circularity": round(float(circularity), 3),
        "count": len(contours),
    }


def extract_texture_features(img):
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    return {
        "mean": round(float(np.mean(gray)), 2),
        "std": round(float(np.std(gray)), 2),
        "range": int(np.max(gray) - np.min(gray)),
    }


def img_to_base64(img):
    pil_img = Image.fromarray(img)
    buf = io.BytesIO()
    pil_img.save(buf, format='JPEG', quality=88)
    return f"data:image/jpeg;base64,{base64.b64encode(buf.getvalue()).decode()}"


# ============================================================
# DASH APP
# ============================================================
app = dash.Dash(
    __name__,
    external_stylesheets=[dbc.themes.BOOTSTRAP],
    suppress_callback_exceptions=True,
)
app.title = "Endoscopic Imaging System"


app.index_string = '''<!DOCTYPE html>
<html>
<head>
    {%metas%}
    <title>{%title%}</title>
    {%favicon%}
    <link rel="preconnect" href="https://fonts.googleapis.com">
    <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
    <link href="https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@300;400;500;600&family=IBM+Plex+Mono:wght@400;500;600&display=swap" rel="stylesheet">
    {%css%}
    <style>
        :root {
            --bg-base: #0a0e13;
            --bg-surface: #131820;
            --bg-elevated: #1a2029;
            --border-subtle: #232a34;
            --border-strong: #2f3744;
            --text-primary: #e6edf3;
            --text-secondary: #9ba6b3;
            --text-tertiary: #6b7480;
            --accent: #5eead4;
            --accent-dim: #3ba896;
            --font-sans: 'IBM Plex Sans', -apple-system, BlinkMacSystemFont, sans-serif;
            --font-mono: 'IBM Plex Mono', 'Courier New', monospace;
        }
        * { box-sizing: border-box; }
        html, body {
            margin: 0; padding: 0;
            background: var(--bg-base);
            color: var(--text-primary);
            font-family: var(--font-sans);
            font-weight: 400;
            font-size: 14px;
            letter-spacing: -0.005em;
            min-height: 100vh;
        }
        .topbar {
            display: flex;
            justify-content: space-between;
            align-items: center;
            background: var(--bg-surface);
            border-bottom: 1px solid var(--border-subtle);
            padding: 12px 28px;
        }
        .topbar-left { display: flex; align-items: center; gap: 24px; }
        .brand {
            font-family: var(--font-mono);
            font-size: 13px;
            font-weight: 500;
            letter-spacing: 0.18em;
            text-transform: uppercase;
            color: var(--text-primary);
        }
        .brand .accent { color: var(--accent); }
        .device-id {
            font-family: var(--font-mono);
            font-size: 10px;
            color: var(--text-tertiary);
            letter-spacing: 0.14em;
            text-transform: uppercase;
            padding-left: 24px;
            border-left: 1px solid var(--border-subtle);
        }
        .topbar-right {
            display: flex; align-items: center; gap: 28px;
            font-family: var(--font-mono);
            font-size: 11px;
            color: var(--text-tertiary);
            letter-spacing: 0.1em;
            text-transform: uppercase;
        }
        .topbar-right .v {
            color: var(--text-primary);
            font-weight: 500;
            margin-left: 8px;
            font-variant-numeric: tabular-nums;
        }
        .live-dot {
            display: inline-block; width: 7px; height: 7px;
            border-radius: 50%;
            background: var(--accent);
            box-shadow: 0 0 10px var(--accent);
            margin-right: 8px;
            animation: pulse 2s infinite;
        }
        @keyframes pulse { 0%,100% {opacity:1;} 50% {opacity:0.35;} }

        .grid {
            display: grid;
            grid-template-columns: 320px 1fr 320px;
            gap: 1px;
            background: var(--border-subtle);
            min-height: calc(100vh - 92px);
        }
        .panel {
            background: var(--bg-base);
            padding: 24px 22px;
            overflow-y: auto;
        }
        .panel-center {
            background: var(--bg-base);
            padding: 24px;
            display: flex;
            flex-direction: column;
            gap: 16px;
        }

        .section { margin-bottom: 26px; }
        .section-head {
            display: flex; align-items: baseline; gap: 12px;
            font-family: var(--font-mono);
            font-size: 10px;
            text-transform: uppercase;
            letter-spacing: 0.22em;
            color: var(--text-secondary);
            padding-bottom: 10px;
            margin-bottom: 14px;
            border-bottom: 1px solid var(--border-subtle);
        }
        .section-num { color: var(--accent); font-weight: 500; }

        .rc-slider-track {
            background: var(--accent) !important;
            height: 2px !important;
        }
        .rc-slider-rail {
            background: var(--border-strong) !important;
            height: 2px !important;
        }
        .rc-slider-handle {
            background: var(--accent) !important;
            border: 2px solid var(--bg-base) !important;
            width: 12px !important; height: 12px !important;
            margin-top: -5px !important;
            box-shadow: 0 0 0 1px var(--accent) !important;
            opacity: 1 !important;
        }
        .rc-slider-mark-text {
            color: var(--text-secondary) !important;
            font-family: var(--font-mono) !important;
            font-size: 9.5px !important;
            font-weight: 500 !important;
            letter-spacing: 0.12em !important;
            text-transform: uppercase;
            margin-top: 4px !important;
        }
        .rc-slider-mark-text-active { color: var(--accent) !important; }
        .rc-slider { margin-bottom: 28px !important; }
        .rc-slider-tooltip-inner {
            background: var(--bg-elevated) !important;
            color: var(--accent) !important;
            font-family: var(--font-mono) !important;
            font-size: 10px !important;
            border: 1px solid var(--border-strong) !important;
            box-shadow: none !important;
        }
        .rc-slider-tooltip-arrow { border-top-color: var(--bg-elevated) !important; }

        .slider-readout {
            display: flex;
            justify-content: space-between;
            align-items: baseline;
            margin-bottom: 10px;
        }
        .slider-readout .label {
            font-family: var(--font-sans);
            font-size: 12px;
            color: var(--text-secondary);
        }
        .slider-readout .value {
            font-family: var(--font-mono);
            font-size: 13px;
            color: var(--accent);
            font-weight: 500;
            font-variant-numeric: tabular-nums;
        }

        .btn-row {
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 6px;
            margin-bottom: 6px;
        }
        .ctrl-btn {
            background: var(--bg-elevated) !important;
            color: var(--text-primary) !important;
            border: 1px solid var(--border-strong) !important;
            border-radius: 2px !important;
            font-family: var(--font-mono) !important;
            font-size: 10px !important;
            font-weight: 500 !important;
            text-transform: uppercase !important;
            letter-spacing: 0.14em !important;
            padding: 9px 0 !important;
            transition: all 120ms ease;
            box-shadow: none !important;
            cursor: pointer;
        }
        .ctrl-btn:hover, .ctrl-btn:focus {
            background: var(--border-subtle) !important;
            color: var(--accent) !important;
            border-color: var(--accent-dim) !important;
            outline: none !important;
        }
        .ctrl-btn:active { background: var(--accent) !important; color: var(--bg-base) !important; }

        .capture-btn {
            background: transparent !important;
            color: var(--accent) !important;
            border: 1px solid var(--accent) !important;
            border-radius: 2px !important;
            font-family: var(--font-mono) !important;
            font-size: 11px !important;
            text-transform: uppercase !important;
            letter-spacing: 0.18em !important;
            padding: 11px 0 !important;
            width: 100% !important;
            transition: all 120ms ease;
            box-shadow: none !important;
            cursor: pointer;
        }
        .capture-btn:hover {
            background: var(--accent) !important;
            color: var(--bg-base) !important;
        }
        .capture-status {
            font-family: var(--font-mono);
            font-size: 10px;
            color: var(--accent);
            margin-top: 10px;
            letter-spacing: 0.1em;
            min-height: 14px;
        }
        .frame-readout {
            margin-top: 10px;
            font-family: var(--font-mono);
            font-size: 10px;
            color: var(--text-tertiary);
            letter-spacing: 0.14em;
            text-transform: uppercase;
            display: flex;
            justify-content: space-between;
        }
        .frame-readout .v { color: var(--text-primary); font-variant-numeric: tabular-nums; }

        .form-check {
            padding: 0; margin: 0 0 12px 0;
            display: flex; align-items: center;
        }
        .toggle-list { padding: 0; margin: 0; }
        .toggle-list label {
            display: flex !important;
            align-items: center;
            gap: 12px;
            font-family: var(--font-sans);
            font-size: 12px;
            color: var(--text-secondary);
            cursor: pointer;
            user-select: none;
            margin-bottom: 14px !important;
            padding: 0 !important;
        }
        .toggle-list input[type="checkbox"] {
            appearance: none;
            -webkit-appearance: none;
            width: 32px;
            height: 16px;
            background: var(--bg-elevated);
            border: 1px solid var(--border-strong);
            border-radius: 16px;
            position: relative;
            cursor: pointer;
            margin: 0 !important;
            transition: all 150ms ease;
            flex-shrink: 0;
        }
        .toggle-list input[type="checkbox"]::before {
            content: '';
            position: absolute;
            top: 2px;
            left: 2px;
            width: 10px;
            height: 10px;
            background: var(--text-tertiary);
            border-radius: 50%;
            transition: all 150ms ease;
        }
        .toggle-list input[type="checkbox"]:checked {
            border-color: var(--accent);
        }
        .toggle-list input[type="checkbox"]:checked::before {
            background: var(--accent);
            transform: translateX(16px);
            box-shadow: 0 0 6px var(--accent);
        }
        .toggle-list input[type="checkbox"]:focus {
            outline: none;
            box-shadow: 0 0 0 2px rgba(94,234,212,0.15);
        }

        .viewport-wrap {
            background: var(--bg-surface);
            border: 1px solid var(--border-subtle);
            padding: 14px;
        }
        .viewport-bar {
            display: flex;
            justify-content: space-between;
            align-items: center;
            padding: 0 4px 10px 4px;
            font-family: var(--font-mono);
            font-size: 10px;
            text-transform: uppercase;
            letter-spacing: 0.16em;
            color: var(--text-tertiary);
        }
        .viewport-bar .left, .viewport-bar .right {
            display: flex; align-items: center; gap: 18px;
        }
        .viewport-bar .v { color: var(--text-primary); font-variant-numeric: tabular-nums; }
        .viewport-bar .live { color: var(--accent); }

        .viewport {
            position: relative;
            background: #000;
            border: 1px solid var(--border-strong);
            overflow: hidden;
            aspect-ratio: 16 / 10;
            display: flex;
            align-items: center;
            justify-content: center;
        }
        .viewport img {
            display: block;
            width: 100%;
            height: 100%;
            object-fit: contain;
        }
        .reg-mark {
            position: absolute;
            width: 18px; height: 18px;
            border: 1px solid var(--accent);
            opacity: 0.7;
            pointer-events: none;
            z-index: 5;
        }
        .reg-tl { top: 10px; left: 10px; border-right: none; border-bottom: none; }
        .reg-tr { top: 10px; right: 10px; border-left: none; border-bottom: none; }
        .reg-bl { bottom: 10px; left: 10px; border-right: none; border-top: none; }
        .reg-br { bottom: 10px; right: 10px; border-left: none; border-top: none; }
        .crosshair-h, .crosshair-v {
            position: absolute;
            background: var(--accent);
            opacity: 0.18;
            pointer-events: none;
            z-index: 4;
        }
        .crosshair-h { left: 50%; top: 0; bottom: 0; width: 1px; transform: translateX(-50%); }
        .crosshair-v { top: 50%; left: 0; right: 0; height: 1px; transform: translateY(-50%); }

        .telemetry-bar {
            display: flex;
            gap: 18px;
            padding: 12px 14px;
            background: var(--bg-surface);
            border: 1px solid var(--border-subtle);
            font-family: var(--font-mono);
            font-size: 10px;
            color: var(--text-tertiary);
            text-transform: uppercase;
            letter-spacing: 0.14em;
            justify-content: space-between;
            flex-wrap: wrap;
        }
        .tel-item { display: flex; gap: 8px; align-items: baseline; }
        .tel-item .v {
            color: var(--text-primary);
            font-variant-numeric: tabular-nums;
        }
        .tel-on  { color: var(--accent) !important; }
        .tel-off { color: var(--text-tertiary) !important; }

        .data-table { display: flex; flex-direction: column; }
        .data-row {
            display: flex;
            justify-content: space-between;
            align-items: baseline;
            padding: 9px 0;
            border-bottom: 1px dashed var(--border-subtle);
        }
        .data-row:last-child { border-bottom: none; }
        .data-key {
            font-family: var(--font-mono);
            font-size: 10px;
            text-transform: uppercase;
            letter-spacing: 0.14em;
            color: var(--text-tertiary);
        }
        .data-val {
            font-family: var(--font-mono);
            font-size: 13px;
            color: var(--text-primary);
            font-weight: 500;
            font-variant-numeric: tabular-nums;
        }
        .data-empty {
            font-family: var(--font-mono);
            font-size: 10px;
            color: var(--text-tertiary);
            text-transform: uppercase;
            letter-spacing: 0.14em;
            padding: 10px 0;
        }
        .hint {
            font-family: var(--font-mono);
            font-size: 9.5px;
            color: var(--text-tertiary);
            letter-spacing: 0.16em;
            text-transform: uppercase;
            margin-top: 6px;
        }

        .footer {
            background: var(--bg-surface);
            border-top: 1px solid var(--border-subtle);
            padding: 10px 28px;
            display: flex;
            justify-content: space-between;
            font-family: var(--font-mono);
            font-size: 10px;
            color: var(--text-tertiary);
            letter-spacing: 0.14em;
            text-transform: uppercase;
        }

        ::-webkit-scrollbar { width: 8px; height: 8px; }
        ::-webkit-scrollbar-track { background: var(--bg-base); }
        ::-webkit-scrollbar-thumb { background: var(--border-strong); border-radius: 0; }
        ::-webkit-scrollbar-thumb:hover { background: var(--accent-dim); }
    </style>
</head>
<body>
    {%app_entry%}
    <footer>{%config%}{%scripts%}{%renderer%}</footer>
</body>
</html>'''


# ---------- LAYOUT BUILDERS ----------
def section(num, title, *children):
    return html.Div(
        [html.Div([
            html.Span(num, className="section-num"),
            html.Span(title),
        ], className="section-head")] + list(children),
        className="section",
    )


# ---------- LAYOUT ----------
app.layout = html.Div([

    # TOP BAR
    html.Div([
        html.Div([
            html.Div([
                html.Span("ENDOSCOPIC "),
                html.Span("IMAGING", className="accent"),
                html.Span(" / SYSTEM"),
            ], className="brand"),
            html.Div("DEV ID  EIS-3220-A   /   CH 01", className="device-id"),
        ], className="topbar-left"),
        html.Div([
            html.Div([
                html.Span("STATUS"),
                html.Span([html.Span(className="live-dot"), "ONLINE"],
                          className="v", style={"color": "var(--accent)"}),
            ]),
            html.Div([html.Span("SESSION"),
                      html.Span(id="session-id", className="v")]),
            html.Div([html.Span("TIME"),
                      html.Span(id="clock", className="v")]),
        ], className="topbar-right"),
    ], className="topbar"),

    # MAIN GRID
    html.Div([

        # LEFT PANEL
        html.Div([

            section("01", "ILLUMINATION",
                html.Div([
                    html.Span("Light intensity", className="label"),
                    html.Span(id="light-readout", className="value"),
                ], className="slider-readout"),
                dcc.Slider(
                    id='light-slider', min=0, max=100, step=5, value=50,
                    marks={0: 'OFF', 25: 'LOW', 50: 'NOM',
                           75: 'HIGH', 100: 'MAX'},
                    tooltip={"placement": "bottom", "always_visible": False},
                ),
            ),

            section("02", "NAVIGATION",
                html.Div([
                    html.Button("PREV", id="btn-prev", className="ctrl-btn"),
                    html.Button("NEXT", id="btn-next", className="ctrl-btn"),
                ], className="btn-row"),
                html.Div([
                    html.Button("FIRST", id="btn-first", className="ctrl-btn"),
                    html.Button("LAST",  id="btn-last",  className="ctrl-btn"),
                ], className="btn-row"),
                html.Div([
                    html.Span("Frame", className="data-key"),
                    html.Span(id="frame-counter", className="v"),
                ], className="frame-readout"),
                html.Div("USE ARROW KEYS TO NAVIGATE", className="hint"),
            ),

            section("03", "ACQUISITION",
                html.Button("CAPTURE FRAME", id="btn-capture",
                            className="capture-btn"),
                html.Div(id="capture-status", className="capture-status"),
            ),

            section("04", "PROCESSING",
                dcc.Checklist(
                    id="switch-noise",
                    options=[{'label': ' Noise reduction (Gaussian)',
                              'value': 'on'}],
                    value=[],
                    className="toggle-list",
                ),
                dcc.Checklist(
                    id="switch-contrast",
                    options=[{'label': ' Contrast enhancement (CLAHE)',
                              'value': 'on'}],
                    value=[],
                    className="toggle-list",
                ),
                dcc.Checklist(
                    id="switch-mask",
                    options=[{'label': ' Polyp mask overlay',
                              'value': 'on'}],
                    value=[],
                    className="toggle-list",
                ),
            ),

        ], className="panel"),

        # CENTER PANEL
        html.Div([

            html.Div([
                html.Div([
                    html.Div([
                        html.Span([html.Span(className="live-dot"),
                                   html.Span("LIVE", className="live")]),
                        html.Span(["FRAME ",
                                   html.Span(id="vbar-frame", className="v")]),
                        html.Span(["FILE ",
                                   html.Span(id="vbar-file", className="v")]),
                    ], className="left"),
                    html.Div([
                        html.Span(["LUM ",
                                   html.Span(id="vbar-lum", className="v")]),
                        html.Span("KVASIR-SEG / 1000", className="v"),
                    ], className="right"),
                ], className="viewport-bar"),

                html.Div([
                    html.Div(className="reg-mark reg-tl"),
                    html.Div(className="reg-mark reg-tr"),
                    html.Div(className="reg-mark reg-bl"),
                    html.Div(className="reg-mark reg-br"),
                    html.Div(className="crosshair-h"),
                    html.Div(className="crosshair-v"),
                    html.Img(id="endoscope-image"),
                ], className="viewport"),
            ], className="viewport-wrap"),

            html.Div([
                html.Div([html.Span("ILLUM"),
                          html.Span(id="tel-illum", className="v")],
                         className="tel-item"),
                html.Div([html.Span("NOISE RED"),
                          html.Span(id="tel-noise", className="v")],
                         className="tel-item"),
                html.Div([html.Span("CONTRAST"),
                          html.Span(id="tel-contrast", className="v")],
                         className="tel-item"),
                html.Div([html.Span("MASK"),
                          html.Span(id="tel-mask", className="v")],
                         className="tel-item"),
                html.Div([html.Span("RES"),
                          html.Span(id="tel-res", className="v")],
                         className="tel-item"),
            ], className="telemetry-bar"),

        ], className="panel-center"),

        # RIGHT PANEL
        html.Div([

            section("A", "SHAPE FEATURES",
                html.Div(id="shape-features", className="data-table"),
            ),
            section("B", "TEXTURE FEATURES",
                html.Div(id="texture-features", className="data-table"),
            ),
            section("C", "COLOUR HISTOGRAM",
                dcc.Graph(id="color-histogram",
                          config={'displayModeBar': False},
                          style={"height": "200px"}),
            ),

        ], className="panel"),

    ], className="grid"),

    # FOOTER
    html.Div([
        html.Div("SBE3220 / MEDICAL EQUIPMENT II / TASK 02"),
        html.Div(f"DATASET KVASIR-SEG / N = {len(IMAGE_FILES)}"),
        html.Div("CAPTURES -> ./captures/"),
    ], className="footer"),

    dcc.Store(id='current-index', data=0),
    dcc.Interval(id='clock-tick', interval=1000, n_intervals=0),
    # Hidden sink for the keyboard-shortcut clientside callback output
    html.Div(id='kbd-sink', style={'display': 'none'}),

], style={"minHeight": "100vh", "background": "var(--bg-base)"})


# ============================================================
# CALLBACKS
# ============================================================
@app.callback(
    Output('current-index', 'data'),
    Input('btn-prev', 'n_clicks'),
    Input('btn-next', 'n_clicks'),
    Input('btn-first', 'n_clicks'),
    Input('btn-last', 'n_clicks'),
    State('current-index', 'data'),
    prevent_initial_call=True,
)
def update_index(_p, _n, _f, _l, current):
    if not IMAGE_FILES:
        return 0
    ctx = callback_context
    if not ctx.triggered:
        return current
    btn = ctx.triggered[0]['prop_id'].split('.')[0]
    n = len(IMAGE_FILES)
    if btn == 'btn-prev':  return (current - 1) % n
    if btn == 'btn-next':  return (current + 1) % n
    if btn == 'btn-first': return 0
    if btn == 'btn-last':  return n - 1
    return current


@app.callback(
    Output('endoscope-image', 'src'),
    Output('frame-counter', 'children'),
    Output('vbar-frame', 'children'),
    Output('vbar-file', 'children'),
    Output('vbar-lum', 'children'),
    Output('light-readout', 'children'),
    Output('tel-illum', 'children'),
    Output('tel-noise', 'children'),
    Output('tel-noise', 'className'),
    Output('tel-contrast', 'children'),
    Output('tel-contrast', 'className'),
    Output('tel-mask', 'children'),
    Output('tel-mask', 'className'),
    Output('tel-res', 'children'),
    Output('shape-features', 'children'),
    Output('texture-features', 'children'),
    Output('color-histogram', 'figure'),
    Input('current-index', 'data'),
    Input('light-slider', 'value'),
    Input('switch-noise', 'value'),
    Input('switch-contrast', 'value'),
    Input('switch-mask', 'value'),
)
def update_display(idx, intensity, do_noise, do_contrast, show_mask):
    # Checklist values arrive as lists; coerce to bool
    do_noise    = bool(do_noise)    and 'on' in do_noise
    do_contrast = bool(do_contrast) and 'on' in do_contrast
    show_mask   = bool(show_mask)   and 'on' in show_mask

    img = load_image(idx)
    mask = load_mask(idx)

    h, w = img.shape[:2]
    res_str = f"{w}x{h}"

    if do_noise:
        img = reduce_noise(img)
    if do_contrast:
        img = enhance_contrast(img)
    img = adjust_brightness(img, intensity)
    if show_mask and mask is not None:
        img = overlay_mask(img, mask)

    total = len(IMAGE_FILES) if IMAGE_FILES else 0
    fname = IMAGE_FILES[idx] if IMAGE_FILES else "—"
    fname_short = fname if len(fname) <= 22 else fname[:19] + "..."
    frame_str = f"{idx + 1:03d} / {total:03d}" if total else "000 / 000"

    on_cls  = "v tel-on"
    off_cls = "v tel-off"
    noise_v, noise_cls = ("ON", on_cls) if do_noise    else ("OFF", off_cls)
    contr_v, contr_cls = ("ON", on_cls) if do_contrast else ("OFF", off_cls)
    mask_v,  mask_cls  = ("ON", on_cls) if show_mask   else ("OFF", off_cls)

    shape_feat = extract_shape_features(mask)
    if shape_feat is not None:
        shape_div = [
            html.Div([html.Span("Area", className="data-key"),
                      html.Span(f"{shape_feat['area']:,} px²",
                                className="data-val")], className="data-row"),
            html.Div([html.Span("Perimeter", className="data-key"),
                      html.Span(f"{shape_feat['perimeter']:,} px",
                                className="data-val")], className="data-row"),
            html.Div([html.Span("Circularity", className="data-key"),
                      html.Span(f"{shape_feat['circularity']:.3f}",
                                className="data-val")], className="data-row"),
            html.Div([html.Span("Polyps", className="data-key"),
                      html.Span(f"{shape_feat['count']}",
                                className="data-val")], className="data-row"),
        ]
    else:
        shape_div = [html.Div("NO MASK AVAILABLE FOR THIS FRAME",
                              className="data-empty")]

    tex = extract_texture_features(img)
    texture_div = [
        html.Div([html.Span("Mean intensity", className="data-key"),
                  html.Span(f"{tex['mean']:.2f}",
                            className="data-val")], className="data-row"),
        html.Div([html.Span("Std deviation", className="data-key"),
                  html.Span(f"{tex['std']:.2f}",
                            className="data-val")], className="data-row"),
        html.Div([html.Span("Range", className="data-key"),
                  html.Span(f"{tex['range']}",
                            className="data-val")], className="data-row"),
    ]

    hist_r, hist_g, hist_b = extract_color_features(img)
    bins = list(range(32))
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=bins, y=hist_r, name='R', mode='lines',
        line=dict(color='#ef6f6c', width=1.4, shape='spline'),
        fill='tozeroy', fillcolor='rgba(239,111,108,0.15)'))
    fig.add_trace(go.Scatter(
        x=bins, y=hist_g, name='G', mode='lines',
        line=dict(color='#5eead4', width=1.4, shape='spline'),
        fill='tozeroy', fillcolor='rgba(94,234,212,0.15)'))
    fig.add_trace(go.Scatter(
        x=bins, y=hist_b, name='B', mode='lines',
        line=dict(color='#7aa2f7', width=1.4, shape='spline'),
        fill='tozeroy', fillcolor='rgba(122,162,247,0.15)'))
    fig.update_layout(
        template='plotly_dark',
        margin=dict(l=10, r=10, t=10, b=24),
        showlegend=True,
        legend=dict(
            orientation='h', y=-0.15, x=0.5, xanchor='center',
            font=dict(family='IBM Plex Mono, monospace',
                      size=9, color='#9ba6b3'),
        ),
        plot_bgcolor='rgba(0,0,0,0)',
        paper_bgcolor='rgba(0,0,0,0)',
        xaxis=dict(showgrid=False, zeroline=False,
                   tickfont=dict(family='IBM Plex Mono, monospace',
                                 size=9, color='#6b7480'),
                   linecolor='#232a34'),
        yaxis=dict(showgrid=True, gridcolor='#1a2029',
                   zeroline=False,
                   tickfont=dict(family='IBM Plex Mono, monospace',
                                 size=9, color='#6b7480'),
                   linecolor='#232a34'),
    )

    return (
        img_to_base64(img),
        frame_str,
        frame_str,
        fname_short,
        f"{intensity:03d}%",
        f"{intensity:03d}%",
        f"{intensity:03d}%",
        noise_v, noise_cls,
        contr_v, contr_cls,
        mask_v, mask_cls,
        res_str,
        shape_div,
        texture_div,
        fig,
    )


@app.callback(
    Output('capture-status', 'children'),
    Input('btn-capture', 'n_clicks'),
    State('current-index', 'data'),
    State('light-slider', 'value'),
    State('switch-noise', 'value'),
    State('switch-contrast', 'value'),
    State('switch-mask', 'value'),
    prevent_initial_call=True,
)
def capture_frame(n_clicks, idx, intensity, do_noise, do_contrast, show_mask):
    if not n_clicks or not IMAGE_FILES:
        return ""
    do_noise    = bool(do_noise)    and 'on' in do_noise
    do_contrast = bool(do_contrast) and 'on' in do_contrast
    show_mask   = bool(show_mask)   and 'on' in show_mask

    img = load_image(idx)
    mask = load_mask(idx)
    if do_noise:    img = reduce_noise(img)
    if do_contrast: img = enhance_contrast(img)
    img = adjust_brightness(img, intensity)
    if show_mask and mask is not None:
        img = overlay_mask(img, mask)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"capture_{timestamp}_{IMAGE_FILES[idx]}"
    filepath = os.path.join(CAPTURE_FOLDER, filename)
    cv2.imwrite(filepath, cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
    return f"SAVED  {filename}"


@app.callback(
    Output('clock', 'children'),
    Output('session-id', 'children'),
    Input('clock-tick', 'n_intervals'),
)
def update_clock(_):
    now = datetime.now()
    return now.strftime("%Y-%m-%d  %H:%M:%S"), now.strftime("S-%H%M%S")


# Keyboard shortcuts
app.clientside_callback(
    """
    function(_) {
        if (!window.__endo_kbd_bound) {
            document.addEventListener('keydown', function(e) {
                const t = e.target.tagName;
                if (t === 'INPUT' || t === 'TEXTAREA') return;
                if (e.key === 'ArrowRight') {
                    const b = document.getElementById('btn-next');
                    if (b) b.click();
                } else if (e.key === 'ArrowLeft') {
                    const b = document.getElementById('btn-prev');
                    if (b) b.click();
                } else if (e.key === ' ') {
                    e.preventDefault();
                    const b = document.getElementById('btn-capture');
                    if (b) b.click();
                }
            });
            window.__endo_kbd_bound = true;
        }
        return '';
    }
    """,
    Output('kbd-sink', 'children'),
    Input('current-index', 'data'),
)


# ============================================================
# RUN
# ============================================================
if __name__ == '__main__':
    print(f"[EIS] Loaded {len(IMAGE_FILES)} frames from {IMAGE_FOLDER}")
    print("[EIS] Open http://127.0.0.1:8050 in a browser.")
    app.run(debug=False, host='127.0.0.1', port=8050)
