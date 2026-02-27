#!/usr/bin/env bash
# ─────────────────────────────────────────────────────────────
#  ASL Recognition System — One-Shot Setup Script
#  Target: Ubuntu 24.04, Python 3.10+, CPU-only
# ─────────────────────────────────────────────────────────────

set -euo pipefail

PYTHON=${PYTHON:-python3}
VENV_DIR="venv"

echo "╔══════════════════════════════════════════════════════╗"
echo "║   ASL Recognition System — Setup                    ║"
echo "╚══════════════════════════════════════════════════════╝"

# ── System deps ───────────────────────────────────────────────
echo ""
echo "▶ Installing system dependencies …"
sudo apt-get update -qq
sudo apt-get install -y -qq \
    python3-venv \
    python3-pip \
    libgl1 \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender-dev \
    libgomp1 \
    v4l-utils \
    ffmpeg

# ── Virtual environment ───────────────────────────────────────
echo ""
echo "▶ Creating virtual environment in ./${VENV_DIR} …"
$PYTHON -m venv "$VENV_DIR"
source "$VENV_DIR/bin/activate"

pip install --upgrade pip wheel setuptools -q

# ── Python packages ───────────────────────────────────────────
echo ""
echo "▶ Installing Python packages …"

# Core vision + ML
pip install \
    opencv-python-headless==4.10.0.84 \
    mediapipe==0.10.14 \
    numpy==1.26.4 \
    -q

# TFLite runtime (CPU-only, much smaller than full TF)
pip install tflite-runtime -q || {
    echo "tflite-runtime wheel not found for this platform, falling back to tensorflow-cpu …"
    pip install tensorflow-cpu -q
}

# Streamlit interface
pip install \
    streamlit==1.37.1 \
    pillow \
    -q

# Training dependencies (optional — only needed for train_model.py)
echo ""
read -p "Install TensorFlow for model training? [y/N] " yn
if [[ "${yn,,}" == "y" ]]; then
    pip install tensorflow-cpu -q
    echo "✅ TensorFlow installed."
else
    echo "⏭  Skipping TensorFlow (app will use demo mode or a pre-trained .tflite file)."
fi

# ── Directory structure ───────────────────────────────────────
echo ""
echo "▶ Creating directory structure …"
mkdir -p models data

# ── Done ──────────────────────────────────────────────────────
echo ""
echo "╔══════════════════════════════════════════════════════╗"
echo "║   Setup complete!                                    ║"
echo "╠══════════════════════════════════════════════════════╣"
echo "║  Activate env:  source venv/bin/activate             ║"
echo "║  Run app:       streamlit run app.py                 ║"
echo "║  Collect data:  python train_model.py --collect      ║"
echo "║  Train model:   python train_model.py --train        ║"
echo "╚══════════════════════════════════════════════════════╝"
