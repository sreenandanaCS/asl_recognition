"""
Landmark extraction using MediaPipe Holistic.
Returns a flat NumPy array of normalized landmarks for the classifier.
"""

import numpy as np
import mediapipe as mp
import cv2


class LandmarkExtractor:
    """
    Wraps MediaPipe Holistic to extract pose, face, and hand landmarks.

    Output vector layout (1662 values):
      - Pose:       33 landmarks × (x, y, z, visibility) = 132
      - Face:      468 landmarks × (x, y, z)             = 1404
      - Left hand:  21 landmarks × (x, y, z)             =  63
      - Right hand: 21 landmarks × (x, y, z)             =  63
    Total: 1662 floats
    """

    POSE_DIM = 33 * 4     # 132
    FACE_DIM = 468 * 3    # 1404
    HAND_DIM = 21 * 3     # 63

    def __init__(
        self,
        static_image_mode: bool = False,
        model_complexity: int = 1,
        min_detection_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
    ):
        self._mp_holistic = mp.solutions.holistic
        self._mp_drawing = mp.solutions.drawing_utils
        self._mp_drawing_styles = mp.solutions.drawing_styles

        self._holistic = self._mp_holistic.Holistic(
            static_image_mode=static_image_mode,
            model_complexity=model_complexity,
            enable_segmentation=False,
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )

    # ── Public API ──────────────────────────────────────────────────────────

    def extract(self, rgb_frame: np.ndarray):
        """
        Process an RGB frame and return (landmark_vector, meta).

        Returns
        -------
        landmark_vector : np.ndarray of shape (1662,) or None if no holistic result
        meta            : dict with keys 'hand', 'face', 'pose' (bool) and raw results
        """
        results = self._holistic.process(rgb_frame)

        meta = {
            "hand": (
                results.left_hand_landmarks is not None
                or results.right_hand_landmarks is not None
            ),
            "face": results.face_landmarks is not None,
            "pose": results.pose_landmarks is not None,
            "results": results,
        }

        pose = self._extract_pose(results)
        face = self._extract_face(results)
        lh   = self._extract_hand(results.left_hand_landmarks)
        rh   = self._extract_hand(results.right_hand_landmarks)

        vector = np.concatenate([pose, face, lh, rh])   # (1662,)
        return vector, meta

    def draw(self, bgr_frame: np.ndarray, meta: dict) -> np.ndarray:
        """Overlay landmarks on a BGR frame (in-place). Returns the frame."""
        results = meta.get("results")
        if results is None:
            return bgr_frame

        # Pose
        self._mp_drawing.draw_landmarks(
            bgr_frame,
            results.pose_landmarks,
            self._mp_holistic.POSE_CONNECTIONS,
            landmark_drawing_spec=self._mp_drawing_styles.get_default_pose_landmarks_style(),
        )

        # Face mesh (thin lines, low alpha feeling via color choice)
        self._mp_drawing.draw_landmarks(
            bgr_frame,
            results.face_landmarks,
            self._mp_holistic.FACEMESH_CONTOURS,
            landmark_drawing_spec=None,
            connection_drawing_spec=self._mp_drawing_styles.get_default_face_mesh_contours_style(),
        )

        # Hands
        for hand_lm, connections in [
            (results.left_hand_landmarks, self._mp_holistic.HAND_CONNECTIONS),
            (results.right_hand_landmarks, self._mp_holistic.HAND_CONNECTIONS),
        ]:
            self._mp_drawing.draw_landmarks(
                bgr_frame,
                hand_lm,
                connections,
                landmark_drawing_spec=self._mp_drawing_styles.get_default_hand_landmarks_style(),
                connection_drawing_spec=self._mp_drawing_styles.get_default_hand_connections_style(),
            )

        return bgr_frame

    def close(self):
        self._holistic.close()

    # ── Private helpers ─────────────────────────────────────────────────────

    @staticmethod
    def _extract_pose(results) -> np.ndarray:
        if results.pose_landmarks:
            return np.array(
                [[lm.x, lm.y, lm.z, lm.visibility] for lm in results.pose_landmarks.landmark],
                dtype=np.float32,
            ).flatten()
        return np.zeros(LandmarkExtractor.POSE_DIM, dtype=np.float32)

    @staticmethod
    def _extract_face(results) -> np.ndarray:
        if results.face_landmarks:
            return np.array(
                [[lm.x, lm.y, lm.z] for lm in results.face_landmarks.landmark],
                dtype=np.float32,
            ).flatten()
        return np.zeros(LandmarkExtractor.FACE_DIM, dtype=np.float32)

    @staticmethod
    def _extract_hand(hand_landmarks) -> np.ndarray:
        if hand_landmarks:
            return np.array(
                [[lm.x, lm.y, lm.z] for lm in hand_landmarks.landmark],
                dtype=np.float32,
            ).flatten()
        return np.zeros(LandmarkExtractor.HAND_DIM, dtype=np.float32)
