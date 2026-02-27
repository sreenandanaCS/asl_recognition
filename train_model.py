"""
train_model.py (v4 - 126-dim hand landmark input)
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
    if not (os.path.isfile(LM_FILE) and os.path.isfile(LABEL_FILE)):
        print("No dataset found. Run: python download_dataset.py --kaggle")
        return

    X = np.load(LM_FILE)
    y = np.load(LABEL_FILE)

    if os.path.isfile(CLASS_FILE):
        classes = list(np.load(CLASS_FILE, allow_pickle=True))
    else:
        classes = [str(i) for i in range(len(np.unique(y)))]

    num_classes = len(classes)
    input_dim   = X.shape[1]
    print(f"Dataset : {len(X)} samples, input_dim={input_dim}, {num_classes} classes")
    print(f"Classes : {classes}")

    # Check for zero-vector dominance
    zero_count = np.sum(np.all(X == 0, axis=1))
    print(f"All-zero samples: {zero_count}/{len(X)} ({zero_count/len(X):.1%})")
    if zero_count / len(X) > 0.5:
        print("WARNING: More than 50% of samples are zero vectors!")
        print("This means MediaPipe failed to detect hands in most images.")
        print("Re-run: python download_dataset.py --kaggle --max 2000")
        return

    # Normalise
    mean = X.mean(axis=0).astype(np.float32)
    std  = (X.std(axis=0) + 1e-8).astype(np.float32)
    X    = ((X - mean) / std).astype(np.float32)

    np.save(os.path.join(MODEL_DIR, "mean.npy"),    mean)
    np.save(os.path.join(MODEL_DIR, "std.npy"),     std)
    np.save(os.path.join(MODEL_DIR, "classes.npy"), np.array(classes))

    # Shuffle + split
    idx = np.random.permutation(len(X))
    X, y = X[idx], y[idx]
    split = int(0.85 * len(X))
    X_train, X_val = X[:split], X[split:]
    y_train, y_val = y[:split], y[split:]
    print(f"Train: {len(X_train)}  Val: {len(X_val)}")

    import tensorflow as tf
    print(f"TensorFlow: {tf.__version__}")

    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(input_dim,)),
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

    callbacks = [
        tf.keras.callbacks.EarlyStopping(patience=15, restore_best_weights=True, verbose=1),
        tf.keras.callbacks.ReduceLROnPlateau(patience=7, factor=0.5, verbose=1),
        tf.keras.callbacks.ModelCheckpoint(
            os.path.join(MODEL_DIR, "best_model.keras"),
            save_best_only=True, verbose=0),
    ]

    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=150, batch_size=128,
        callbacks=callbacks, verbose=1,
    )

    val_acc = max(history.history.get("val_accuracy", [0]))
    print(f"\nBest validation accuracy: {val_acc:.1%}")

    # Export
    saved_model_dir = os.path.join(MODEL_DIR, "saved_model")
    model.export(saved_model_dir)

    converter = tf.lite.TFLiteConverter.from_saved_model(saved_model_dir)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    tflite_model = converter.convert()

    tflite_path = os.path.join(MODEL_DIR, "asl_model.tflite")
    with open(tflite_path, "wb") as f:
        f.write(tflite_model)

    print(f"\nTFLite model saved -> {tflite_path}  ({os.path.getsize(tflite_path)/1024:.0f} KB)")

    # Sanity check
    interp = tf.lite.Interpreter(model_path=tflite_path)
    interp.allocate_tensors()
    inp_d = interp.get_input_details()
    out_d = interp.get_output_details()
    sample = X_val[:1].astype(np.float32)
    interp.set_tensor(inp_d[0]["index"], sample)
    interp.invoke()
    result = interp.get_tensor(out_d[0]["index"])[0]
    print(f"Sanity: True={classes[y_val[0]]}  Pred={classes[np.argmax(result)]}  ({result.max():.1%})")
    print("\nDone! Run: streamlit run app.py")


if __name__ == "__main__":
    train()
