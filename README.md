# Endoscopic Imaging System — Simulator

**Course:** SBE3220 — Medical Equipment II
**Task 02:** Design of an Intelligent Endoscopic Assistance System
**Submission date:** 29 April 2026

---

## Overview

A web-based simulation of an endoscope system, built in Python with Dash and
OpenCV. The interface is modelled on real clinical endoscopy tower displays
(dark theme for procedure-room readability, monospace numerical readouts,
registration marks on the viewport, live telemetry strip).

## Subsystems implemented

| Required subsystem | Implementation |
|---|---|
| Illumination + intensity control | Slider 0 → 100 % brightness multiplier |
| Imaging system | Loads endoscope frames from the Kvasir-SEG dataset |
| Insertion tube + navigation | PREV / NEXT / FIRST / LAST buttons + arrow-key shortcuts |
| Image-capture control | "CAPTURE FRAME" button (saves JPEG to `./captures/`) |
| Real-time display | Live image panel updates instantly with every control |
| Bonus — Noise reduction | Gaussian blur (5×5) toggle |
| Bonus — Contrast enhancement | CLAHE on the L channel of LAB toggle |
| Bonus — Shape feature | Polyp area, perimeter, circularity, count |
| Bonus — Colour feature | Per-channel 32-bin RGB histogram |
| Bonus — Texture feature | Mean / std / range of grayscale intensity |

---

## Setup

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Place the dataset

Download Kvasir-SEG from <https://datasets.simula.no/kvasir-seg/> (the
`kvasir-seg.zip`, ~44 MB) and unzip alongside the script:

```
endoscope_sim/
  endoscope_simulator.py
  requirements.txt
  README.md
  Kvasir-SEG/
    images/      <- 1000 .jpg endoscope frames
    masks/       <- 1000 .jpg polyp masks (same filenames)
```

If the team's preprocessed copy is already in the same structure, drop it in
as-is. Masks are optional; the rest of the system still works without them
(the shape-features panel will display "NO MASK AVAILABLE FOR THIS FRAME").

### 3. Run

```bash
python endoscope_simulator.py
```

Open <http://127.0.0.1:8050> in a browser.

---

## Operation

* **01 Illumination** — drag the slider to dim or brighten the live feed.
* **02 Navigation** — click PREV / NEXT (or press the arrow keys) to advance
  the simulated insertion tube through the dataset frames.
  FIRST / LAST jump to the start / end.
* **03 Acquisition** — click CAPTURE FRAME (or press Space) to save the
  currently displayed frame, with all active processing baked in, into
  `./captures/`. Filenames carry the timestamp.
* **04 Processing** — toggle noise reduction, contrast enhancement, and the
  polyp mask overlay. The telemetry strip below the viewport reflects the
  live state of every subsystem.

Right-hand panel updates in real time:

* **A · Shape features** — derived from the polyp mask using contour analysis.
* **B · Texture features** — first-order intensity statistics of the live
  frame (after processing).
* **C · Colour histogram** — 32-bin RGB distribution of the live frame.

---

## Subsystem-to-code map

| Subsystem | Function in `endoscope_simulator.py` |
|---|---|
| Illumination | `adjust_brightness()` |
| Imaging | `load_image()`, `load_mask()` |
| Navigation | `update_index()` callback + keyboard `clientside_callback` |
| Capture | `capture_frame()` callback |
| Display | `update_display()` callback + `endoscope-image` `<img>` |
| Noise reduction | `reduce_noise()` |
| Contrast enhancement | `enhance_contrast()` |
| Shape feature | `extract_shape_features()` |
| Colour feature | `extract_color_features()` |
| Texture feature | `extract_texture_features()` |

---

## Dataset citation (required by Kvasir-SEG terms of use)

> Jha, D., Smedsrud, P. H., Riegler, M. A., Halvorsen, P., de Lange, T.,
> Johansen, D., & Johansen, H. D. (2020). *Kvasir-SEG: A segmented polyp
> dataset.* International Conference on Multimedia Modeling, 451–462.
> Springer.
