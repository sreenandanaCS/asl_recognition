"""
landmark_extractor.py (v2)
Uses MediaPipe Hands for live webcam (better hand detection).
Falls back to Holistic for full-body context if needed.
Output: 126-dim vector = left_hand(63) + right_hand(63)
"""

import numpy as np
import mediapipe as mp
import cv2


class LandmarkExtractor:

    HAND_DIM = 21 * 3   # 63 per hand
    TOTAL_DIM = 126     # 63 left + 63 right

    def __init__(
        self,
        min_detection_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
    ):
        self._mp_hands    = mp.solutions.hands
        self._mp_drawing  = mp.solutions.drawing_utils
        self._mp_styles   = mp.solutions.drawing_styles

        self._hands = self._mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=2,
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence,
            model_complexity=1,
        )

        # Also keep Holistic for face/pose badges in UI
        self._mp_holistic = mp.solutions.holistic
        self._holistic = self._mp_holistic.Holistic(
            static_image_mode=False,
            model_complexity=0,          # fastest
            enable_segmentation=False,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )

    def extract(self, rgb_frame: np.ndarray):
        """
        Returns (landmark_vector [126,], meta)
        """
        # Run hands model for accurate hand landmarks
        hand_results = self._hands.process(rgb_frame)

        # Run holistic at low complexity just for badges
        hol_results = self._holistic.process(rgb_frame)

        lh = np.zeros(self.HAND_DIM, dtype=np.float32)
        rh = np.zeros(self.HAND_DIM, dtype=np.float32)

        hand_detected = False
        if hand_results.multi_hand_landmarks and hand_results.multi_handedness:
            hand_detected = True
            for hand_lm, handedness in zip(
                hand_results.multi_hand_landmarks,
                hand_results.multi_handedness
            ):
                vec = np.array(
                    [[lm.x, lm.y, lm.z] for lm in hand_lm.landmark],
                    dtype=np.float32
                ).flatten()
                label = handedness.classification[0].label
                if label == 'Left':
                    lh = vec
                else:
                    rh = vec

        vector = np.concatenate([lh, rh])  # 126-dim

        meta = {
            "hand":          hand_detected,
            "face":          hol_results.face_landmarks is not None,
            "pose":          hol_results.pose_landmarks is not None,
            "hand_results":  hand_results,
            "hol_results":   hol_results,
        }

        return vector, meta

    def draw(self, bgr_frame: np.ndarray, meta: dict) -> np.ndarray:
        hand_results = meta.get("hand_results")
        hol_results  = meta.get("hol_results")

        # Draw hand landmarks (detailed)
        if hand_results and hand_results.multi_hand_landmarks:
            for hand_lm in hand_results.multi_hand_landmarks:
                self._mp_drawing.draw_landmarks(
                    bgr_frame, hand_lm,
                    self._mp_hands.HAND_CONNECTIONS,
                    self._mp_styles.get_default_hand_landmarks_style(),
                    self._mp_styles.get_default_hand_connections_style(),
                )

        # Draw face contours (light)
        if hol_results and hol_results.face_landmarks:
            self._mp_drawing.draw_landmarks(
                bgr_frame,
                hol_results.face_landmarks,
                self._mp_holistic.FACEMESH_CONTOURS,
                landmark_drawing_spec=None,
                connection_drawing_spec=self._mp_styles.get_default_face_mesh_contours_style(),
            )

        # Draw pose
        if hol_results and hol_results.pose_landmarks:
            self._mp_drawing.draw_landmarks(
                bgr_frame,
                hol_results.pose_landmarks,
                self._mp_holistic.POSE_CONNECTIONS,
                landmark_drawing_spec=self._mp_styles.get_default_pose_landmarks_style(),
            )

        return bgr_frame

    def close(self):
        self._hands.close()
        self._holistic.close()
