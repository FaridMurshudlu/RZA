# RobotCop — Rust Detection (Image, Video & Real-time Robot)

Binary image/video classifier that detects **rust (corrosion)** on metal surfaces using a fine-tuned deep learning model (ConvNeXt-Tiny), with visual localization of rust regions. Includes real-time robot integration with LDC1614 inductive metal sensor.

## Project Structure

```
├── RZA/
│   ├── robotcop_main.py       # Robot script — ONNX AI + LDC1614 sensor + camera
│   └── korroziya_sekiller/    # Captured rust images (auto-saved by robot)
├── app/
│   └── streamlit_app.py       # Web UI — Image + Video tabs
├── src/
│   ├── train.py               # Training pipeline (timm + Albumentations)
│   ├── evaluate.py            # Evaluate on test set + confusion matrix
│   └── export_onnx.py         # Export to ONNX
├── scripts/
│   ├── 01_inspect_archive.py  # Inspect raw archive structure
│   └── 02_prepare_imagefolder.py  # Reorganize into ImageFolder format
├── artifacts/                 # Model checkpoints & exports
│   ├── model.onnx             # ONNX model (used by robot + web app)
│   ├── model_best.pt          # PyTorch checkpoint (for Grad-CAM)
│   ├── label_map.json         # Class label mapping
│   └── threshold.json         # Tuned classification threshold
├── datasets/archive/          # Raw dataset (CORROSION / NOCORROSION)
├── data/processed/            # ImageFolder-formatted dataset (generated)
├── requirements.txt
└── README.md
```

## Setup

```bash
# 1. Clone the repository
git clone https://github.com/YOUR_USERNAME/robotcop_alisafarli_2_video.git
cd robotcop_alisafarli_2_video

# 2. Create a virtual environment
python -m venv .venv
source .venv/bin/activate        # macOS / Linux

# 3. Install dependencies
pip install -r requirements.txt

# 4. On Raspberry Pi only (for LDC1614 sensor):
pip install smbus2
```

## Quick Start

### Run the Streamlit Web App

If `artifacts/model.onnx` and `artifacts/label_map.json` already exist:

```bash
streamlit run app/streamlit_app.py
```

Open `http://localhost:8501` in your browser.

### Run the Robot Script

**Full mode** (Raspberry Pi with camera + LDC1614 sensor):

```bash
cd RZA
python robotcop_main.py
```

**Camera-only mode** (any laptop, no sensor required):

```bash
cd RZA
python robotcop_main.py --no-sensor
```

**Options:**

| Flag | Default | Description |
|------|---------|-------------|
| `--no-sensor` | off | Skip LDC1614 sensor, use camera only |
| `--classify-every N` | 3 | Run ONNX inference every Nth frame (higher = faster) |

**Controls (while running):**

| Key | Action |
|-----|--------|
| ESC | Quit |
| C | Re-run color calibration |

## Full Training Pipeline

### Step 1 – Inspect the raw dataset

```bash
python scripts/01_inspect_archive.py
```

### Step 2 – Prepare ImageFolder dataset

```bash
python scripts/02_prepare_imagefolder.py
```

### Step 3 – Train the model

```bash
python src/train.py
```

### Step 4 – Evaluate on the test set

```bash
python src/evaluate.py
```

### Step 5 – Export to ONNX

```bash
python src/export_onnx.py
```

### Step 6 – Run the Streamlit app

```bash
streamlit run app/streamlit_app.py
```

## Using the Web App

### Image Tab
1. Click the **Image** tab
2. Upload a JPG/PNG image
3. View prediction, class probabilities, and rust localization (if rust detected)

### Video Tab
1. Click the **Video** tab
2. Adjust the "Classify every N-th frame" slider (higher = faster)
3. Upload an MP4/AVI/MOV video
4. Wait for processing — a progress bar shows frame-by-frame status
5. View:
   - Summary metrics (total/rust/clean frames, rust %)
   - Annotated output video (playable in-browser)
   - Download button for the annotated video
   - Frame-by-frame rust probability timeline chart

## Robot Hardware Requirements

| Component | Details |
|-----------|---------|
| Board | Raspberry Pi 4 (4GB+ RAM recommended) |
| Camera | USB webcam (any OpenCV-compatible camera) |
| Metal sensor | LDC1614 inductive sensor on I2C bus 1 (address 0x2A) |
| Required files | `artifacts/model.onnx`, `artifacts/label_map.json`, `artifacts/threshold.json` |

## Tech Stack

| Component | Library |
|-----------|---------|
| Model backbone | timm (ConvNeXt-Tiny) |
| Augmentation | Albumentations |
| Training | PyTorch |
| Metrics | scikit-learn |
| Export / Inference | ONNX + ONNXRuntime |
| Web UI | Streamlit |
| Video I/O | OpenCV |
| Metal sensor | smbus2 (I2C) |
