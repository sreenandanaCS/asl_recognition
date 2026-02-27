"""
ASL Gesture Classifier
Wraps a TFLite interpreter; falls back to a demo rule-based classifier
if no model file is found (so the app can be demoed without a trained model).
"""

import os
import numpy as np
from typing import Tuple, Dict, Optional


# ── Label set ─────────────────────────────────────────────────────────────────
# 26 ASL alphabet letters + common words
ASL_LABELS = [
    "A", "B", "C", "D", "E", "F", "G", "H", "I", "J",
    "K", "L", "M", "N", "O", "P", "Q", "R", "S", "T",
    "U", "V", "W", "X", "Y", "Z",
    "HELLO", "THANK_YOU", "YES", "NO", "PLEASE", "SORRY",
    "HELP", "GOOD", "BAD", "STOP", "GO", "I_LOVE_YOU",
]


class GestureClassifier:
    """
    Loads a TFLite model and runs inference on 1662-dim landmark vectors.

    If the model file is not present, a demo classifier is used instead
    (random-ish predictions based on hand landmark magnitudes) so the
    full pipeline can be tested without a real model.
    """

    def __init__(self, model_path: str = "models/asl_model.tflite"):
        self.labels = ASL_LABELS
        self._interpreter = None
        self._input_details = None
        self._output_details = None
        self._demo_mode = False

        if os.path.isfile(model_path):
            self._load_tflite(model_path)
        else:
            print(
                f"[GestureClassifier] Model not found at '{model_path}'. "
                "Running in DEMO mode with simulated predictions."
            )
            self._demo_mode = True

    # ── Public ───────────────────────────────────────────────────────────────

    def predict(
        self, landmark_vector: np.ndarray
    ) -> Tuple[Optional[str], float, Dict[str, float]]:
        """
        Parameters
        ----------
        landmark_vector : np.ndarray (1662,)

        Returns
        -------
        label      : predicted gesture label (str) or None
        confidence : float in [0, 1]
        all_probs  : dict mapping label → probability (top labels)
        """
        if self._demo_mode:
            return self._demo_predict(landmark_vector)
        return self._tflite_predict(landmark_vector)

    # ── Private ──────────────────────────────────────────────────────────────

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
        print(f"[GestureClassifier] Loaded TFLite model: {model_path}")

    def _tflite_predict(
        self, landmark_vector: np.ndarray
    ) -> Tuple[Optional[str], float, Dict[str, float]]:
        inp = landmark_vector.astype(np.float32).reshape(1, -1)
        self._interpreter.set_tensor(self._input_details[0]["index"], inp)
        self._interpreter.invoke()
        output = self._interpreter.get_tensor(self._output_details[0]["index"])[0]

        # Softmax if not already probabilities
        if output.min() < 0 or output.max() > 1.01:
            output = self._softmax(output)

        # Pad or trim to match label count
        n = min(len(output), len(self.labels))
        probs = output[:n]

        best_idx = int(np.argmax(probs))
        confidence = float(probs[best_idx])
        label = self.labels[best_idx]

        all_probs = {self.labels[i]: float(probs[i]) for i in range(n)}
        return label, confidence, all_probs

    def _demo_predict(
        self, landmark_vector: np.ndarray
    ) -> Tuple[Optional[str], float, Dict[str, float]]:
        """
        Deterministic demo predictions based on simple hand-landmark statistics.
        This lets you test the full pipeline without a trained model.
        """
        # Use right-hand portion of vector (indices 1599..1662)
        rh = landmark_vector[1599:1662]

        if np.all(rh == 0):
            return None, 0.0, {}

        # Hash the hand vector to get a stable label index
        seed = int(np.abs(rh[:5]).sum() * 1000) % len(self.labels)
        np.random.seed(seed)
        raw = np.random.dirichlet(np.ones(len(self.labels)))

        # Make the top label dominant
        raw[seed] += 0.5
        raw /= raw.sum()

        best_idx = int(np.argmax(raw))
        confidence = float(raw[best_idx])
        label = self.labels[best_idx]
        all_probs = {self.labels[i]: float(raw[i]) for i in range(len(self.labels))}
        return label, confidence, all_probs

    @staticmethod
    def _softmax(x: np.ndarray) -> np.ndarray:
        e = np.exp(x - x.max())
        return e / e.sum()
