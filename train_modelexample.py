"""
ASL Model Trainer
=================
Collects landmark data from your webcam for each gesture class,
trains a small dense neural network, and exports it to TFLite.

Usage
-----
# 1. Collect data (creates data/landmarks.npy and data/labels.npy)
python train_model.py --collect

# 2. Train and export (creates models/asl_model.tflite)
python train_model.py --train

# 3. Both steps in sequence
python train_model.py --collect --train
"""

import argparse
import os
import time
import sys
import numpy as np
import cv2

# ── Paths ─────────────────────────────────────────────────────────────────────
DATA_DIR   = "data"
MODEL_DIR  = "models"
LM_FILE    = os.path.join(DATA_DIR, "landmarks.npy")
LABEL_FILE = os.path.join(DATA_DIR, "labels.npy")
MODEL_FILE = os.path.join(MODEL_DIR, "asl_model.tflite")

os.makedirs(DATA_DIR,  exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)

# Gestures to collect (subset is fine to start)
GESTURES = [
    "A","B","C","D","E","F","G","H","I","J",
    "K","L","M","N","O","P","Q","R","S","T",
    "U","V","W","X","Y","Z",
    "HELLO","THANK_YOU","YES","NO","PLEASE",
    "SORRY","HELP","GOOD","BAD","STOP",
    "GO","I_LOVE_YOU",
]

SAMPLES_PER_GESTURE = 100   # frames per gesture class
COUNTDOWN           = 3     # seconds before recording starts


# ─── Data Collection ──────────────────────────────────────────────────────────
def collect_data(camera_idx: int = 0):
    from landmark_extractor import LandmarkExtractor

    extractor = LandmarkExtractor(min_detection_confidence=0.4)

    all_landmarks = []
    all_labels    = []

    # Load existing data if present
    if os.path.isfile(LM_FILE) and os.path.isfile(LABEL_FILE):
        existing_lm = np.load(LM_FILE)
        existing_lb = np.load(LABEL_FILE)
        print(f"Loaded {len(existing_lb)} existing samples.")
    else:
        existing_lm = np.empty((0, 1662), dtype=np.float32)
        existing_lb = np.empty((0,),      dtype=np.int32)

    cap = cv2.VideoCapture(camera_idx)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    if not cap.isOpened():
        print(f"Error: Cannot open camera {camera_idx}")
        return

    print("\n=== ASL Data Collection ===")
    print("Press 'q' to quit, SPACE to skip a gesture.\n")

    for label_idx, gesture in enumerate(GESTURES):
        # Count existing samples
        existing_count = int((existing_lb == label_idx).sum())
        print(f"\n[{label_idx+1}/{len(GESTURES)}] Gesture: {gesture} "
              f"(have {existing_count} samples, collecting {SAMPLES_PER_GESTURE})")

        # Countdown
        for i in range(COUNTDOWN, 0, -1):
            ret, frame = cap.read()
            if not ret:
                break
            frame = cv2.flip(frame, 1)
            cv2.putText(frame, f"Get ready: {gesture}", (80, 200),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 255, 0), 3)
            cv2.putText(frame, str(i), (300, 320),
                        cv2.FONT_HERSHEY_SIMPLEX, 4, (0, 0, 255), 6)
            cv2.imshow("ASL Collector", frame)
            key = cv2.waitKey(1000)
            if key == ord('q'):
                cap.release()
                cv2.destroyAllWindows()
                extractor.close()
                return
            if key == ord(' '):
                break

        # Record
        count = 0
        gesture_lm = []
        while count < SAMPLES_PER_GESTURE:
            ret, frame = cap.read()
            if not ret:
                continue
            frame = cv2.flip(frame, 1)
            rgb   = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            lm_vec, meta = extractor.extract(rgb)
            extractor.draw(frame, meta)

            cv2.putText(frame, f"{gesture}  [{count}/{SAMPLES_PER_GESTURE}]",
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0,255,0), 2)
            cv2.imshow("ASL Collector", frame)

            key = cv2.waitKey(1)
            if key == ord('q'):
                cap.release()
                cv2.destroyAllWindows()
                extractor.close()
                return
            if key == ord(' '):
                break

            if meta["hand"]:   # only record frames where hands are visible
                gesture_lm.append(lm_vec)
                count += 1

        all_landmarks.extend(gesture_lm)
        all_labels.extend([label_idx] * len(gesture_lm))

    cap.release()
    cv2.destroyAllWindows()
    extractor.close()

    if all_landmarks:
        new_lm = np.array(all_landmarks, dtype=np.float32)
        new_lb = np.array(all_labels,    dtype=np.int32)
        combined_lm = np.vstack([existing_lm, new_lm])
        combined_lb = np.concatenate([existing_lb, new_lb])
        np.save(LM_FILE,    combined_lm)
        np.save(LABEL_FILE, combined_lb)
        print(f"\nSaved {len(combined_lb)} total samples to {DATA_DIR}/")


# ─── Training ─────────────────────────────────────────────────────────────────
def train_model():
    import tensorflow as tf

    if not (os.path.isfile(LM_FILE) and os.path.isfile(LABEL_FILE)):
        print("No data found. Run with --collect first.")
        return

    X = np.load(LM_FILE)
    y = np.load(LABEL_FILE)
    num_classes = len(GESTURES)

    print(f"Training on {len(X)} samples, {num_classes} classes …")

    # Normalise
    mean, std = X.mean(axis=0), X.std(axis=0) + 1e-8
    X = (X - mean) / std
    np.save(os.path.join(MODEL_DIR, "mean.npy"), mean)
    np.save(os.path.join(MODEL_DIR, "std.npy"),  std)

    # Shuffle
    idx = np.random.permutation(len(X))
    X, y = X[idx], y[idx]

    split = int(0.85 * len(X))
    X_train, X_val = X[:split], X[split:]
    y_train, y_val = y[:split], y[split:]

    # Build model
    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(1662,)),
        tf.keras.layers.Dense(512, activation="relu"),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.Dropout(0.3),
        tf.keras.layers.Dense(256, activation="relu"),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.Dropout(0.3),
        tf.keras.layers.Dense(128, activation="relu"),
        tf.keras.layers.Dropout(0.2),
        tf.keras.layers.Dense(num_classes, activation="softmax"),
    ])

    model.compile(
        optimizer=tf.keras.optimizers.Adam(1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    callbacks = [
        tf.keras.callbacks.EarlyStopping(patience=10, restore_best_weights=True),
        tf.keras.callbacks.ReduceLROnPlateau(patience=5, factor=0.5),
        tf.keras.callbacks.ModelCheckpoint(
            os.path.join(MODEL_DIR, "best_model.keras"),
            save_best_only=True,
        ),
    ]

    model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=100,
        batch_size=64,
        callbacks=callbacks,
        verbose=1,
    )

    # Export to TFLite
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]  # int8 quantisation
    tflite_model = converter.convert()

    with open(MODEL_FILE, "wb") as f:
        f.write(tflite_model)

    print(f"\n✅ TFLite model saved to {MODEL_FILE}")

    # Quick validation
    interpreter = tf.lite.Interpreter(model_path=MODEL_FILE)
    interpreter.allocate_tensors()
    inp_det = interpreter.get_input_details()
    out_det = interpreter.get_output_details()
    sample = X_val[:1].astype(np.float32)
    interpreter.set_tensor(inp_det[0]["index"], sample)
    interpreter.invoke()
    result = interpreter.get_tensor(out_det[0]["index"])
    predicted = GESTURES[np.argmax(result)]
    actual    = GESTURES[y_val[0]]
    print(f"Sanity check — actual: {actual}, predicted: {predicted}")


# ─── CLI ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="ASL Model Trainer")
    parser.add_argument("--collect", action="store_true", help="Collect landmark data")
    parser.add_argument("--train",   action="store_true", help="Train and export TFLite model")
    parser.add_argument("--camera",  type=int, default=0, help="Camera index")
    args = parser.parse_args()

    if not args.collect and not args.train:
        parser.print_help()
        sys.exit(0)

    if args.collect:
        collect_data(args.camera)

    if args.train:
        train_model()
