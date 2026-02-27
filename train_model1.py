"""
train_model.py (v3 - fixed for TF 2.16+ with Keras 3)
"""

import os
import numpy as np

DATA_DIR  = "data"
MODEL_DIR = "models"
os.makedirs(MODEL_DIR, exist_ok=True)

LM_FILE    = os.path.join(DATA_DIR, "landmarks.npy")
LABEL_FILE = os.path.join(DATA_DIR, "labels.npy")
CLASS_FILE = os.path.join(DATA_DIR, "classes.npy")


def train():
    # ── Load data ──────────────────────────────────────────────────────────
    if not (os.path.isfile(LM_FILE) and os.path.isfile(LABEL_FILE)):
        print("No dataset found.")
        print("Run: python download_dataset.py --kaggle")
        print(" or: python download_dataset.py --synthetic")
        return

    X = np.load(LM_FILE)
    y = np.load(LABEL_FILE)

    if os.path.isfile(CLASS_FILE):
        classes = list(np.load(CLASS_FILE, allow_pickle=True))
    else:
        classes = [str(i) for i in range(len(np.unique(y)))]

    num_classes = len(classes)
    print(f"Dataset : {len(X)} samples")
    print(f"Classes : {num_classes} → {classes}")

    # ── Normalise ──────────────────────────────────────────────────────────
    mean = X.mean(axis=0).astype(np.float32)
    std  = (X.std(axis=0) + 1e-8).astype(np.float32)
    X    = ((X - mean) / std).astype(np.float32)

    np.save(os.path.join(MODEL_DIR, "mean.npy"),    mean)
    np.save(os.path.join(MODEL_DIR, "std.npy"),     std)
    np.save(os.path.join(MODEL_DIR, "classes.npy"), np.array(classes))
    print("Saved normalisation stats to models/")

    # ── Split ──────────────────────────────────────────────────────────────
    idx = np.random.permutation(len(X))
    X, y = X[idx], y[idx]
    split    = int(0.85 * len(X))
    X_train, X_val = X[:split], X[split:]
    y_train, y_val = y[:split], y[split:]
    print(f"Train: {len(X_train)}  Val: {len(X_val)}")

    # ── Build model ────────────────────────────────────────────────────────
    import tensorflow as tf
    print(f"TensorFlow: {tf.__version__}")

    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(1662,)),
        tf.keras.layers.Dense(512, activation="relu"),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.Dropout(0.4),
        tf.keras.layers.Dense(256, activation="relu"),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.Dropout(0.3),
        tf.keras.layers.Dense(128, activation="relu"),
        tf.keras.layers.Dropout(0.2),
        tf.keras.layers.Dense(64, activation="relu"),
        tf.keras.layers.Dense(num_classes, activation="softmax"),
    ], name="asl_classifier")

    model.compile(
        optimizer=tf.keras.optimizers.Adam(1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    model.summary()

    # ── Train ──────────────────────────────────────────────────────────────
    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            patience=15, restore_best_weights=True, verbose=1),
        tf.keras.callbacks.ReduceLROnPlateau(
            patience=7, factor=0.5, verbose=1),
        tf.keras.callbacks.ModelCheckpoint(
            os.path.join(MODEL_DIR, "best_model.keras"),
            save_best_only=True, verbose=0),
    ]

    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=150,
        batch_size=128,
        callbacks=callbacks,
        verbose=1,
    )

    val_acc = max(history.history.get("val_accuracy", [0]))
    print(f"\nBest validation accuracy: {val_acc:.1%}")

    # ── Export to TFLite (TF 2.16+ / Keras 3 compatible) ──────────────────
    tflite_path = os.path.join(MODEL_DIR, "asl_model.tflite")

    # Load best saved weights
    best_keras = os.path.join(MODEL_DIR, "best_model.keras")
    if os.path.isfile(best_keras):
        model.load_weights(best_keras)
        print("Loaded best model weights for export.")

    # Export via SavedModel format (avoids Keras 3 TFLite bug)
    saved_model_dir = os.path.join(MODEL_DIR, "saved_model")
    model.export(saved_model_dir)
    print(f"Exported SavedModel to {saved_model_dir}")

    # Convert to TFLite
    converter = tf.lite.TFLiteConverter.from_saved_model(saved_model_dir)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    tflite_model = converter.convert()

    with open(tflite_path, "wb") as f:
        f.write(tflite_model)

    size_kb = os.path.getsize(tflite_path) / 1024
    print(f"\n✅ TFLite model saved → {tflite_path}  ({size_kb:.0f} KB)")

    # ── Sanity check ───────────────────────────────────────────────────────
    interpreter = tf.lite.Interpreter(model_path=tflite_path)
    interpreter.allocate_tensors()
    inp_det = interpreter.get_input_details()
    out_det = interpreter.get_output_details()

    sample = X_val[:1].astype(np.float32)
    interpreter.set_tensor(inp_det[0]["index"], sample)
    interpreter.invoke()
    result   = interpreter.get_tensor(out_det[0]["index"])[0]
    pred_idx = int(np.argmax(result))
    true_idx = int(y_val[0])

    print(f"\nSanity check:")
    print(f"  True label : {classes[true_idx]}")
    print(f"  Predicted  : {classes[pred_idx]}  (conf: {result[pred_idx]:.1%})")
    print(f"\n🎉 Done! Run: streamlit run app.py")


if __name__ == "__main__":
    train()
