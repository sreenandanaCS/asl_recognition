"""
Real-Time ASL Recognition and Translation System
Streamlit web interface with MediaPipe Holistic + TFLite
"""

import streamlit as st
import cv2
import numpy as np
import mediapipe as mp
import threading
import queue
import time
from collections import deque
import sys
import os

# Add project root to path
sys.path.insert(0, os.path.dirname(__file__))
from landmark_extractor import LandmarkExtractor
from gesture_classifier import GestureClassifier
from translation_engine import TranslationEngine

# ─── Page Config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="ASL Recognition System",
    page_icon="🤟",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .main-title { font-size: 2.2rem; font-weight: 700; color: #1f77b4; }
    .word-display {
        background: #0e1117;
        border: 2px solid #1f77b4;
        border-radius: 12px;
        padding: 20px;
        font-size: 2rem;
        font-weight: bold;
        color: #00d4ff;
        text-align: center;
        min-height: 80px;
        letter-spacing: 2px;
    }
    .sentence-display {
        background: #0e1117;
        border: 2px solid #28a745;
        border-radius: 12px;
        padding: 20px;
        font-size: 1.4rem;
        color: #90ee90;
        min-height: 100px;
    }
    .status-badge {
        display: inline-block;
        padding: 4px 12px;
        border-radius: 20px;
        font-size: 0.85rem;
        font-weight: 600;
    }
    .status-active { background: #28a745; color: white; }
    .status-inactive { background: #dc3545; color: white; }
    .landmark-info {
        font-size: 0.8rem;
        color: #aaa;
        padding: 4px 8px;
        border-radius: 4px;
        background: #1a1a2e;
        margin: 2px;
        display: inline-block;
    }
    .metric-box {
        background: #1a1a2e;
        border-radius: 8px;
        padding: 12px;
        text-align: center;
    }
</style>
""", unsafe_allow_html=True)

# ─── Session State Init ─────────────────────────────────────────────────────
def init_session():
    defaults = {
        "running": False,
        "current_word": "",
        "sentence": [],
        "fps": 0.0,
        "hand_detected": False,
        "face_detected": False,
        "pose_detected": False,
        "confidence": 0.0,
        "frame_queue": queue.Queue(maxsize=2),
        "result_queue": queue.Queue(maxsize=10),
        "cap": None,
        "thread": None,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

init_session()

# ─── Sidebar ────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## ⚙️ Settings")

    confidence_threshold = st.slider(
        "Confidence Threshold", 0.3, 0.95, 0.6, 0.05,
        help="Minimum confidence to accept a gesture prediction"
    )
    prediction_smoothing = st.slider(
        "Prediction Smoothing (frames)", 5, 30, 15,
        help="Number of frames to smooth predictions over"
    )
    word_hold_time = st.slider(
        "Word Commit Delay (s)", 0.5, 3.0, 1.5, 0.1,
        help="How long to hold a gesture before committing it as a word"
    )
    draw_landmarks = st.checkbox("Draw Landmarks", value=True)
    show_probabilities = st.checkbox("Show All Probabilities", value=False)

    st.markdown("---")
    st.markdown("### 📷 Camera")
    camera_index = st.number_input("Camera Index", 0, 5, 0)

    st.markdown("---")
    st.markdown("### 🧠 Model")
    model_path = st.text_input("TFLite Model Path", "models/asl_model.tflite")

    st.markdown("---")
    st.markdown("### ℹ️ About")
    st.info(
        "Uses **MediaPipe Holistic** for landmark detection and a "
        "**TFLite** model for ASL gesture classification."
    )

# ─── Main Layout ─────────────────────────────────────────────────────────────
st.markdown('<p class="main-title">🤟 Real-Time ASL Recognition</p>', unsafe_allow_html=True)

col_video, col_right = st.columns([3, 2])

with col_video:
    st.markdown("#### 📹 Live Feed")
    video_placeholder = st.empty()
    status_placeholder = st.empty()

with col_right:
    st.markdown("#### 🔤 Detected Gesture")
    word_placeholder = st.empty()

    st.markdown("#### 📝 Translated Sentence")
    sentence_placeholder = st.empty()

    st.markdown("#### 📊 Detection Status")
    metric_cols = st.columns(3)
    hand_status = metric_cols[0].empty()
    face_status = metric_cols[1].empty()
    pose_status = metric_cols[2].empty()

    confidence_placeholder = st.empty()

    if show_probabilities:
        st.markdown("#### 📈 Top Predictions")
        probs_placeholder = st.empty()

    st.markdown("---")
    btn_col1, btn_col2, btn_col3 = st.columns(3)

# ─── Control Buttons ──────────────────────────────────────────────────────────
with btn_col1:
    if st.button("▶ Start", use_column_width=True, type="primary"):
        st.session_state["running"] = True
        st.session_state["sentence"] = []
        st.session_state["current_word"] = ""

with btn_col2:
    if st.button("⏹ Stop", use_column_width=True):
        st.session_state["running"] = False

with btn_col3:
    if st.button("🗑 Clear", use_column_width=True):
        st.session_state["sentence"] = []
        st.session_state["current_word"] = ""


# ─── Processing Thread ────────────────────────────────────────────────────────
def processing_loop(
    frame_q: queue.Queue,
    result_q: queue.Queue,
    stop_event: threading.Event,
    camera_idx: int,
    model_pth: str,
    conf_thresh: float,
    smooth_n: int,
    hold_time: float,
    draw: bool,
):
    extractor = LandmarkExtractor()
    classifier = GestureClassifier(model_path=model_pth)
    translator = TranslationEngine(hold_time=hold_time, smooth_n=smooth_n)

    cap = cv2.VideoCapture(camera_idx)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_FPS, 30)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    if not cap.isOpened():
        result_q.put({"error": f"Cannot open camera {camera_idx}"})
        return

    fps_deque = deque(maxlen=30)
    prev_time = time.time()

    while not stop_event.is_set():
        ret, frame = cap.read()
        if not ret:
            time.sleep(0.01)
            continue

        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # Extract landmarks
        landmarks, meta = extractor.extract(rgb)

        # Classify gesture
        if landmarks is not None:
            prediction, confidence, all_probs = classifier.predict(landmarks)
        else:
            prediction, confidence, all_probs = None, 0.0, {}

        # Translate (smooth + commit)
        word, sentence = translator.update(prediction, confidence, conf_thresh)

        # Draw on frame
        if draw:
            extractor.draw(frame, meta)

        # Overlay text
        label = word if word else (prediction if confidence >= conf_thresh else "")
        cv2.putText(frame, f"Gesture: {label}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        cv2.putText(frame, f"Conf: {confidence:.2f}", (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)

        # FPS
        now = time.time()
        fps_deque.append(1.0 / max(now - prev_time, 1e-6))
        prev_time = now
        fps = np.mean(fps_deque)
        cv2.putText(frame, f"FPS: {fps:.1f}", (10, 90),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1)

        result = {
            "frame": cv2.cvtColor(frame, cv2.COLOR_BGR2RGB),
            "word": word or "",
            "sentence": sentence,
            "fps": fps,
            "hand": meta.get("hand"),
            "face": meta.get("face"),
            "pose": meta.get("pose"),
            "confidence": confidence,
            "all_probs": all_probs,
            "current_pred": prediction if confidence >= conf_thresh else "",
        }

        # Non-blocking put
        try:
            result_q.put_nowait(result)
        except queue.Full:
            try:
                result_q.get_nowait()
                result_q.put_nowait(result)
            except Exception:
                pass

    cap.release()
    extractor.close()


# ─── Main Loop ────────────────────────────────────────────────────────────────
if st.session_state["running"]:
    stop_event = threading.Event()
    result_q = queue.Queue(maxsize=5)

    thread = threading.Thread(
        target=processing_loop,
        args=(
            None,  # unused
            result_q,
            stop_event,
            camera_index,
            model_path,
            confidence_threshold,
            prediction_smoothing,
            word_hold_time,
            draw_landmarks,
        ),
        daemon=True,
    )
    thread.start()

    try:
        while st.session_state.get("running", False):
            try:
                result = result_q.get(timeout=0.1)
            except queue.Empty:
                continue

            if "error" in result:
                st.error(result["error"])
                break

            # Update video
            video_placeholder.image(result["frame"], channels="RGB", use_column_width=True)

            # Update word display
            display_word = result["word"] or result.get("current_pred", "")
            word_placeholder.markdown(
                f'<div class="word-display">{display_word or "—"}</div>',
                unsafe_allow_html=True,
            )

            # Update sentence
            sentence_text = " ".join(result["sentence"]) if result["sentence"] else "(waiting for input...)"
            sentence_placeholder.markdown(
                f'<div class="sentence-display">{sentence_text}</div>',
                unsafe_allow_html=True,
            )

            # Detection badges
            def badge(label, active):
                cls = "status-active" if active else "status-inactive"
                return f'<span class="status-badge {cls}">{label}</span>'

            hand_status.markdown(badge("✋ Hand", result["hand"]), unsafe_allow_html=True)
            face_status.markdown(badge("😊 Face", result["face"]), unsafe_allow_html=True)
            pose_status.markdown(badge("🧍 Pose", result["pose"]), unsafe_allow_html=True)

            # Confidence bar
            conf = result["confidence"]
            color = "#28a745" if conf >= confidence_threshold else "#ffc107"
            confidence_placeholder.markdown(
                f"**Confidence:** `{conf:.1%}` "
                f"<div style='background:#222;border-radius:4px;height:8px;margin-top:4px;'>"
                f"<div style='width:{conf*100:.0f}%;background:{color};height:8px;border-radius:4px;'></div></div>",
                unsafe_allow_html=True,
            )

            # Status bar
            status_placeholder.markdown(
                f"🟢 **Running** | FPS: `{result['fps']:.1f}` | "
                f"Words captured: `{len(result['sentence'])}`"
            )

            if show_probabilities and result["all_probs"]:
                top = sorted(result["all_probs"].items(), key=lambda x: -x[1])[:5]
                probs_text = "\n".join([f"`{k}`: {v:.1%}" for k, v in top])
                probs_placeholder.markdown(probs_text)

    except Exception as e:
        st.error(f"Stream error: {e}")
    finally:
        stop_event.set()
        thread.join(timeout=3)
        st.session_state["running"] = False

else:
    # Placeholder when not running
    video_placeholder.markdown(
        """
        <div style="background:#0e1117;border:2px dashed #444;border-radius:12px;
             height:350px;display:flex;align-items:center;justify-content:center;
             color:#666;font-size:1.2rem;">
            📷 Camera feed will appear here.<br>Press ▶ Start to begin.
        </div>
        """,
        unsafe_allow_html=True,
    )
    word_placeholder.markdown('<div class="word-display">—</div>', unsafe_allow_html=True)
    sentence_placeholder.markdown(
        '<div class="sentence-display">(waiting for input...)</div>',
        unsafe_allow_html=True,
    )
    status_placeholder.markdown("🔴 **Stopped**")
