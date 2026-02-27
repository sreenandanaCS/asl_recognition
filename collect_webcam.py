"""
collect_webcam.py
==================
Guided webcam data collection for ASL gestures.
Records landmark vectors directly (no images saved = fast & small).

Usage:
    python collect_webcam.py
    python collect_webcam.py --classes A B C --samples 150
"""

import os
import sys
import argparse
import time
import numpy as np
import cv2
from collections import deque

DATA_DIR = "data"
os.makedirs(DATA_DIR, exist_ok=True)

ALL_CLASSES = [
    'A','B','C','D','E','F','G','H','I','J',
    'K','L','M','N','O','P','Q','R','S','T',
    'U','V','W','X','Y','Z',
    'del','nothing','space'
]


def collect(classes, samples_per_class=100, camera_idx=0):
    import mediapipe as mp

    mp_holistic   = mp.solutions.holistic
    mp_drawing    = mp.solutions.drawing_utils
    mp_draw_style = mp.solutions.drawing_styles

    # Load existing data
    lm_file    = os.path.join(DATA_DIR, "landmarks.npy")
    label_file = os.path.join(DATA_DIR, "labels.npy")

    if os.path.isfile(lm_file) and os.path.isfile(label_file):
        all_lm = list(np.load(lm_file))
        all_lb = list(np.load(label_file))
        print(f"Loaded {len(all_lb)} existing samples.")
    else:
        all_lm, all_lb = [], []

    cap = cv2.VideoCapture(camera_idx)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_BUFFERSIZE,   1)

    if not cap.isOpened():
        print(f"Cannot open camera {camera_idx}")
        sys.exit(1)

    def extract_vector(results):
        pose = np.array([[lm.x, lm.y, lm.z, lm.visibility]
                         for lm in results.pose_landmarks.landmark],
                        dtype=np.float32).flatten() \
               if results.pose_landmarks else np.zeros(132, np.float32)

        face = np.array([[lm.x, lm.y, lm.z]
                         for lm in results.face_landmarks.landmark],
                        dtype=np.float32).flatten() \
               if results.face_landmarks else np.zeros(1404, np.float32)

        lh = np.array([[lm.x, lm.y, lm.z]
                       for lm in results.left_hand_landmarks.landmark],
                      dtype=np.float32).flatten() \
             if results.left_hand_landmarks else np.zeros(63, np.float32)

        rh = np.array([[lm.x, lm.y, lm.z]
                       for lm in results.right_hand_landmarks.landmark],
                      dtype=np.float32).flatten() \
             if results.right_hand_landmarks else np.zeros(63, np.float32)

        return np.concatenate([pose, face, lh, rh])

    with mp_holistic.Holistic(
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    ) as holistic:

        for class_name in classes:
            label_idx = ALL_CLASSES.index(class_name) if class_name in ALL_CLASSES else len(ALL_CLASSES)

            # ── Countdown ────────────────────────────────────────────────────
            deadline = time.time() + 3
            while time.time() < deadline:
                ret, frame = cap.read()
                if not ret:
                    break
                frame = cv2.flip(frame, 1)
                remaining = int(deadline - time.time()) + 1

                cv2.putText(frame, f"Get ready: {class_name}", (60, 180),
                            cv2.FONT_HERSHEY_SIMPLEX, 2.0, (0, 255, 0), 4)
                cv2.putText(frame, str(remaining), (290, 340),
                            cv2.FONT_HERSHEY_SIMPLEX, 5.0, (0, 0, 255), 8)
                cv2.putText(frame, "SPACE=skip  Q=quit", (140, 440),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 2)
                cv2.imshow("ASL Collector", frame)

                key = cv2.waitKey(30)
                if key == ord('q'):
                    cap.release()
                    cv2.destroyAllWindows()
                    _save(all_lm, all_lb)
                    return
                if key == ord(' '):
                    break

            # ── Record ───────────────────────────────────────────────────────
            count     = 0
            skipped   = False
            fps_d     = deque(maxlen=20)
            prev_t    = time.time()

            while count < samples_per_class:
                ret, frame = cap.read()
                if not ret:
                    continue

                frame = cv2.flip(frame, 1)
                rgb   = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                rgb.flags.writeable = False
                results = holistic.process(rgb)
                rgb.flags.writeable = True

                # Draw landmarks
                mp_drawing.draw_landmarks(
                    frame, results.face_landmarks, mp_holistic.FACEMESH_CONTOURS,
                    None, mp_draw_style.get_default_face_mesh_contours_style())
                mp_drawing.draw_landmarks(
                    frame, results.right_hand_landmarks, mp_holistic.HAND_CONNECTIONS,
                    mp_draw_style.get_default_hand_landmarks_style(),
                    mp_draw_style.get_default_hand_connections_style())
                mp_drawing.draw_landmarks(
                    frame, results.left_hand_landmarks, mp_holistic.HAND_CONNECTIONS,
                    mp_draw_style.get_default_hand_landmarks_style(),
                    mp_draw_style.get_default_hand_connections_style())

                # Progress bar
                bar_w = int((count / samples_per_class) * 600)
                cv2.rectangle(frame, (20, 450), (620, 470), (50, 50, 50), -1)
                cv2.rectangle(frame, (20, 450), (20 + bar_w, 470), (0, 200, 100), -1)

                # FPS
                now = time.time()
                fps_d.append(1.0 / max(now - prev_t, 1e-6))
                prev_t = now

                hand_ok = results.left_hand_landmarks or results.right_hand_landmarks
                color   = (0, 255, 0) if hand_ok else (0, 0, 255)

                cv2.putText(frame, f"{class_name}  [{count}/{samples_per_class}]",
                            (10, 35), cv2.FONT_HERSHEY_SIMPLEX, 1.1, color, 3)
                cv2.putText(frame,
                            "Hand detected" if hand_ok else "Show your hand!",
                            (10, 75), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
                cv2.putText(frame, f"FPS: {np.mean(fps_d):.0f}",
                            (550, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (180,180,180), 1)

                cv2.imshow("ASL Collector", frame)
                key = cv2.waitKey(1)

                if key == ord('q'):
                    cap.release()
                    cv2.destroyAllWindows()
                    _save(all_lm, all_lb)
                    return
                if key == ord(' '):
                    skipped = True
                    break

                if hand_ok:
                    vec = extract_vector(results)
                    all_lm.append(vec)
                    all_lb.append(label_idx)
                    count += 1

            if not skipped:
                print(f"  ✅  {class_name}: recorded {count} samples")

    cap.release()
    cv2.destroyAllWindows()
    _save(all_lm, all_lb)


def _save(all_lm, all_lb):
    if not all_lm:
        print("No samples to save.")
        return
    X = np.array(all_lm, dtype=np.float32)
    y = np.array(all_lb, dtype=np.int32)
    np.save(os.path.join(DATA_DIR, "landmarks.npy"), X)
    np.save(os.path.join(DATA_DIR, "labels.npy"),    y)
    np.save(os.path.join(DATA_DIR, "classes.npy"),   np.array(ALL_CLASSES))
    print(f"\n✅ Saved {len(y)} total samples to data/")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--classes", nargs="+", default=ALL_CLASSES,
                        help="Which classes to collect (default: all 29)")
    parser.add_argument("--samples", type=int, default=100,
                        help="Samples per class (default: 100)")
    parser.add_argument("--camera",  type=int, default=0)
    args = parser.parse_args()

    # Validate
    valid = [c for c in args.classes if c in ALL_CLASSES]
    invalid = [c for c in args.classes if c not in ALL_CLASSES]
    if invalid:
        print(f"Unknown classes (ignored): {invalid}")

    print(f"\nCollecting {args.samples} samples each for: {valid}")
    print("Controls: SPACE = skip class,  Q = quit and save\n")
    collect(valid, args.samples, args.camera)
