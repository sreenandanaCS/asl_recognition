# 🤟 Complete ASL Recognition System — Step-by-Step Guide

---

## Overview

```
Webcam → MediaPipe Holistic (landmarks) → TFLite model → Streamlit UI
```

Three ways to get a working model, from easiest to most accurate:

| Path | Time | Accuracy | Internet |
|------|------|----------|----------|
| A — Synthetic (demo)     | 2 min  | ❌ Not real | No  |
| B — Kaggle dataset        | 45 min | ✅ ~95%     | Yes |
| C — Webcam self-collection| 20 min | ✅ ~90%     | No  |

---

## Step 1 — Install Everything

```bash
# Activate your venv first
source venv/bin/activate

# Core packages (already installed)
pip install opencv-python-headless==4.10.0.84 mediapipe==0.10.14 \
            numpy==1.26.4 streamlit==1.37.1 pillow tqdm

# TensorFlow for training
pip install tensorflow-cpu

# Kaggle API (only if using Path B)
pip install kaggle
```

---

## PATH A — Synthetic Demo (2 minutes, no internet)

Good for testing the full pipeline. The model will NOT recognize real ASL.

```bash
# Generate fake landmark data
python download_dataset.py --synthetic

# Train model (~1 min)
python train_model.py

# Run app
streamlit run app.py
```

---

## PATH B — Kaggle Dataset (Best accuracy, ~45 min)

### B1. Get your Kaggle API key

1. Go to https://www.kaggle.com → click your avatar → **Settings**
2. Scroll to **API** section → click **Create New Token**
3. A file `kaggle.json` downloads — move it:

```bash
mkdir -p ~/.kaggle
mv ~/Downloads/kaggle.json ~/.kaggle/
chmod 600 ~/.kaggle/kaggle.json
```

### B2. Download + extract landmarks

```bash
# Downloads ~1 GB dataset and extracts landmarks (~30 min)
python download_dataset.py --kaggle --max 500
```

`--max 500` means 500 images per class. Use `--max 3000` for better accuracy.

### B3. Train

```bash
python train_model.py
```

Expected output:
```
Dataset: 14500 samples, 29 classes
Train: 12325  Val: 2175
...
Best validation accuracy: 94.8%
TFLite model saved -> models/asl_model.tflite
```

### B4. Run

```bash
streamlit run app.py
```

---

## PATH C — Webcam Self-Collection (No internet, ~20 min)

Collect your own ASL signs from your webcam.

```bash
python collect_webcam.py
```

This opens a guided recording session:
- Shows each letter one at a time
- 3-second countdown, then records 100 frames
- Press SPACE to skip, Q to quit

Then train and run:

```bash
python train_model.py
streamlit run app.py
```

---

## File Structure After Setup

```
asl_recognition/
├── app.py                    ← Streamlit UI
├── landmark_extractor.py     ← MediaPipe wrapper
├── gesture_classifier.py     ← TFLite inference
├── translation_engine.py     ← Smoothing + sentence building
├── download_dataset.py       ← Dataset download/generation
├── train_model.py            ← Training script
├── collect_webcam.py         ← Webcam data collection
├── models/
│   ├── asl_model.tflite      ← Your trained model (created by train_model.py)
│   ├── classes.npy           ← Class names
│   ├── mean.npy              ← Normalisation mean
│   └── std.npy               ← Normalisation std
└── data/
    ├── landmarks.npy         ← Extracted landmark vectors
    └── labels.npy            ← Corresponding labels
```

---

## Using the App

1. Open http://localhost:8501
2. Click **▶ Start**
3. Hold your hand clearly in front of the camera
4. Form ASL letters/signs — hold each sign for ~1.5 seconds
5. The detected gesture appears on the right; words build into a sentence

### Tips for Better Recognition
- **Good lighting** — face a window or lamp
- **Plain background** — avoid busy backgrounds
- **Hand at chest height** — keep it centered in frame
- **Hold signs steady** — the smoothing needs ~15 frames of agreement

---

## Troubleshooting

| Problem | Fix |
|---------|-----|
| `No module named tensorflow` | `pip install tensorflow-cpu` |
| Kaggle download fails | Check `~/.kaggle/kaggle.json` exists and has 600 permissions |
| Low accuracy | Collect more data (`--max 2000`) and retrain |
| Hand not detected (red badge) | Improve lighting, move hand closer to camera |
| App crashes on start | Run `PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python streamlit run app.py` |
