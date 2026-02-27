# 🤟 Real-Time ASL Recognition and Translation System

A fully CPU-compatible system that captures webcam video, detects hand/face/body
landmarks with **MediaPipe Holistic**, classifies ASL gestures with a **TFLite** model,
and displays the translation live in a **Streamlit** web interface.

---

## Project Structure

```
asl_recognition/
├── app.py                 # Streamlit UI + main orchestration
├── landmark_extractor.py  # MediaPipe Holistic wrapper
├── gesture_classifier.py  # TFLite inference (+ demo fallback)
├── translation_engine.py  # Smoothing, hold-time, sentence building
├── train_model.py         # Data collection + model training
├── requirements.txt
├── setup.sh               # One-shot Ubuntu setup script
├── models/                # Put your .tflite file here
└── data/                  # Collected landmark data goes here
```

---

## Quick Start

### 1. Setup (Ubuntu 24.04)

```bash
git clone <repo>  # or copy files
cd asl_recognition
chmod +x setup.sh
./setup.sh
source venv/bin/activate
```

### 2. Run the app (demo mode — no model required)

```bash
streamlit run app.py
```

Open **http://localhost:8501** in your browser, then click **▶ Start**.

In demo mode the classifier produces deterministic random predictions so
you can verify the full pipeline works end-to-end without a trained model.

---

## Training Your Own Model

### Step 1 — Collect landmark data

```bash
python train_model.py --collect
```

A window opens showing your webcam. For each gesture class:
- A 3-second countdown gives you time to form the sign.
- The system records **100 frames** where your hand is visible.
- Press **SPACE** to skip a gesture, **Q** to quit early.

Data is saved to `data/landmarks.npy` and `data/labels.npy`.

### Step 2 — Train and export to TFLite

```bash
python train_model.py --train
```

Trains a 3-layer dense network (512 → 256 → 128 → 38 classes) and exports
`models/asl_model.tflite` with default int8 quantisation.

### Step 3 — Run with your model

```bash
streamlit run app.py
```

Enter the model path in the sidebar (default: `models/asl_model.tflite`).

---

## Architecture

```
Webcam frame (640×480 BGR)
        │
        ▼
  cv2.flip (mirror)
        │
        ▼
 LandmarkExtractor (MediaPipe Holistic)
  ├─ Pose:        33 × 4 = 132 floats
  ├─ Face mesh: 468 × 3 = 1404 floats
  ├─ Left hand:  21 × 3 =  63 floats
  └─ Right hand: 21 × 3 =  63 floats
           → concatenated 1662-dim vector
        │
        ▼
 GestureClassifier (TFLite, 4 CPU threads)
  └─ Softmax over 38 ASL classes
        │
        ▼
 TranslationEngine
  ├─ N-frame majority-vote smoothing
  ├─ Hold-time gate (no flash predictions)
  └─ Sentence accumulator
        │
        ▼
 Streamlit UI (live video + word + sentence)
```

---

## Supported Gestures (38 classes)

| Category | Labels |
|----------|--------|
| Alphabet | A – Z (26 letters) |
| Common words | HELLO, THANK_YOU, YES, NO, PLEASE, SORRY, HELP, GOOD, BAD, STOP, GO, I_LOVE_YOU |

---

## Settings (Sidebar)

| Setting | Default | Description |
|---------|---------|-------------|
| Confidence Threshold | 0.60 | Minimum model confidence to register a prediction |
| Prediction Smoothing | 15 frames | Rolling window for majority-vote smoothing |
| Word Commit Delay | 1.5 s | Hold gesture this long to add it to the sentence |
| Draw Landmarks | ✅ | Overlay skeleton on the video feed |
| Camera Index | 0 | Use 1, 2 … for additional cameras |

---

## Performance Tips

- **Lower model complexity** — in `landmark_extractor.py` set `model_complexity=0` for fastest inference.
- **Reduce frame size** — change `CAP_PROP_FRAME_WIDTH` to 320 in `train_model.py` / `app.py`.
- **tflite-runtime vs tensorflow** — prefer `tflite-runtime`; it's 10× smaller and faster on CPU.
- **Thread isolation** — the processing loop runs in a daemon thread; the Streamlit main thread only renders.

---

## Troubleshooting

| Problem | Fix |
|---------|-----|
| `Cannot open camera 0` | Try index 1 or 2; run `v4l2-ctl --list-devices` |
| Segfault on exit | Known MediaPipe/GLib issue on some distros; add `export PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python` before running |
| Low FPS | Set `model_complexity=0`, reduce frame size, or disable face landmark drawing |
| `tflite-runtime` not found | Use `pip install tensorflow-cpu` instead and the classifier falls back automatically |

---

## License

MIT — free to use, modify, and distribute.
