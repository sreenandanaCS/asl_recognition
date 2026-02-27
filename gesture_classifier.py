"""
gesture_classifier.py (v3 - TF 2.16+ compatible)
Loads TFLite model + normalisation stats and runs inference.
Falls back to demo mode if no model is present.
"""

import os
import numpy as np
from typing import Tuple, Dict, Optional


class GestureClassifier:

    DEFAULT_CLASSES = [
        'A','B','C','D','E','F','G','H','I','J',
        'K','L','M','N','O','P','Q','R','S','T',
        'U','V','W','X','Y','Z',
        'del','nothing','space'
    ]

    def __init__(self, model_path: str = "models/asl_model.tflite"):
        self._interpreter    = None
        self._input_details  = None
        self._output_details = None
        self._demo_mode      = False
        self._mean           = None
        self._std            = None

        model_dir = os.path.dirname(model_path)

        # Load class names
        class_file = os.path.join(model_dir, "classes.npy")
        if os.path.isfile(class_file):
            self.labels = list(np.load(class_file, allow_pickle=True))
        else:
            self.labels = self.DEFAULT_CLASSES

        # Load normalisation stats
        mean_file = os.path.join(model_dir, "mean.npy")
        std_file  = os.path.join(model_dir, "std.npy")
        if os.path.isfile(mean_file) and os.path.isfile(std_file):
            self._mean = np.load(mean_file).astype(np.float32)
            self._std  = np.load(std_file).astype(np.float32)
            print(f"[GestureClassifier] Loaded normalisation stats.")

        # Load TFLite model
        if os.path.isfile(model_path):
            self._load_tflite(model_path)
        else:
            print(f"[GestureClassifier] No model at '{model_path}'. Running demo mode.")
            self._demo_mode = True

    def predict(self, landmark_vector: np.ndarray) -> Tuple[Optional[str], float, Dict[str, float]]:
        if self._demo_mode:
            return self._demo_predict(landmark_vector)
        return self._tflite_predict(landmark_vector)

    def _load_tflite(self, model_path: str):
        try:
            import tflite_runtime.interpreter as tflite
            Interpreter = tflite.Interpreter
        except ImportError:
            import tensorflow as tf
            Interpreter = tf.lite.Interpreter

        self._interpreter = Interpreter(model_path=model_path, num_threads=4)
        self._interpreter.allocate_tensors()
        self._input_details  = self._interpreter.get_input_details()
        self._output_details = self._interpreter.get_output_details()
        print(f"[GestureClassifier] ✅ Loaded: {model_path}")
        print(f"[GestureClassifier] Classes: {self.labels}")

    def _normalise(self, vec: np.ndarray) -> np.ndarray:
        if self._mean is not None and self._std is not None:
            return ((vec - self._mean) / self._std).astype(np.float32)
        return vec.astype(np.float32)

    def _tflite_predict(self, landmark_vector: np.ndarray) -> Tuple[Optional[str], float, Dict[str, float]]:
        inp = self._normalise(landmark_vector).reshape(1, -1)
        self._interpreter.set_tensor(self._input_details[0]["index"], inp)
        self._interpreter.invoke()
        output = self._interpreter.get_tensor(self._output_details[0]["index"])[0]

        if output.min() < 0 or output.max() > 1.01:
            output = self._softmax(output)

        n        = min(len(output), len(self.labels))
        probs    = output[:n]
        best_idx = int(np.argmax(probs))
        conf     = float(probs[best_idx])
        label    = self.labels[best_idx]
        all_p    = {self.labels[i]: float(probs[i]) for i in range(n)}
        return label, conf, all_p

    def _demo_predict(self, landmark_vector: np.ndarray) -> Tuple[Optional[str], float, Dict[str, float]]:
        rh = landmark_vector[1599:1662]
        if np.all(rh == 0):
            return None, 0.0, {}
        seed = int(np.abs(rh[:5]).sum() * 1000) % len(self.labels)
        np.random.seed(seed)
        raw = np.random.dirichlet(np.ones(len(self.labels)))
        raw[seed] += 0.5
        raw /= raw.sum()
        best = int(np.argmax(raw))
        return self.labels[best], float(raw[best]), {self.labels[i]: float(raw[i]) for i in range(len(self.labels))}

    @staticmethod
    def _softmax(x: np.ndarray) -> np.ndarray:
        e = np.exp(x - x.max())
        return e / e.sum()
