from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

FEATURE_DIM = 192
HAND_LANDMARKS = 21
POSE_LANDMARKS = 33


@dataclass
class LandmarkExtractor:
    static_image_mode: bool = False
    max_num_hands: int = 2
    min_detection_confidence: float = 0.5
    min_tracking_confidence: float = 0.5

    def __post_init__(self) -> None:
        try:
            import mediapipe as mp
        except ImportError as exc:
            raise ImportError(
                "MediaPipe is required for landmark extraction. Install it with "
                "`pip install mediapipe` or `pip install -r requirements.txt`."
            ) from exc

        self._mp_hands = mp.solutions.hands
        self._mp_pose = mp.solutions.pose
        self._hands = self._mp_hands.Hands(
            static_image_mode=self.static_image_mode,
            max_num_hands=self.max_num_hands,
            min_detection_confidence=self.min_detection_confidence,
            min_tracking_confidence=self.min_tracking_confidence,
        )
        self._pose = self._mp_pose.Pose(
            static_image_mode=self.static_image_mode,
            model_complexity=0,
            enable_segmentation=False,
            min_detection_confidence=self.min_detection_confidence,
            min_tracking_confidence=self.min_tracking_confidence,
        )

    def close(self) -> None:
        self._hands.close()
        self._pose.close()

    def frame_features(self, bgr_frame: np.ndarray, mirror: bool = False) -> np.ndarray:
        try:
            import cv2
        except ImportError as exc:
            raise ImportError(
                "OpenCV is required for frame processing. Install it with "
                "`pip install opencv-python` or `pip install -r requirements.txt`."
            ) from exc

        if mirror:
            bgr_frame = cv2.flip(bgr_frame, 1)

        rgb = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
        hand_result = self._hands.process(rgb)
        pose_result = self._pose.process(rgb)

        left = np.zeros((HAND_LANDMARKS, 3), dtype=np.float32)
        right = np.zeros((HAND_LANDMARKS, 3), dtype=np.float32)
        if hand_result.multi_hand_landmarks and hand_result.multi_handedness:
            for landmarks, handedness in zip(
                hand_result.multi_hand_landmarks, hand_result.multi_handedness
            ):
                label = handedness.classification[0].label.lower()
                coords = np.array(
                    [[lm.x, lm.y, lm.z] for lm in landmarks.landmark],
                    dtype=np.float32,
                )
                if label == "left":
                    left = coords
                else:
                    right = coords

        pose = np.zeros((POSE_LANDMARKS, 2), dtype=np.float32)
        if pose_result.pose_landmarks:
            pose = np.array(
                [[lm.x, lm.y] for lm in pose_result.pose_landmarks.landmark],
                dtype=np.float32,
            )

        features = np.concatenate([left.reshape(-1), right.reshape(-1), pose.reshape(-1)])
        return normalize_landmarks(features)


def normalize_landmarks(features: np.ndarray) -> np.ndarray:
    """Normalize coordinates around shoulder center and shoulder width when available."""
    features = features.astype(np.float32, copy=True)
    if features.shape[-1] != FEATURE_DIM:
        raise ValueError(f"Expected {FEATURE_DIM} features, got {features.shape[-1]}")

    pose_start = HAND_LANDMARKS * 3 * 2
    pose = features[pose_start:].reshape(POSE_LANDMARKS, 2)
    left_shoulder = pose[11]
    right_shoulder = pose[12]

    if np.any(left_shoulder) and np.any(right_shoulder):
        center = (left_shoulder + right_shoulder) / 2.0
        scale = float(np.linalg.norm(left_shoulder - right_shoulder))
        scale = max(scale, 1e-4)

        for offset in (0, HAND_LANDMARKS * 3):
            hand = features[offset : offset + HAND_LANDMARKS * 3].reshape(HAND_LANDMARKS, 3)
            hand[:, :2] = (hand[:, :2] - center) / scale
            hand[:, 2] = hand[:, 2] / scale
            features[offset : offset + HAND_LANDMARKS * 3] = hand.reshape(-1)

        pose = (pose - center) / scale
        features[pose_start:] = pose.reshape(-1)

    return np.nan_to_num(features, copy=False)


def extract_clip(video_path: Path, target_fps: int | None = 15) -> np.ndarray:
    try:
        import cv2
    except ImportError as exc:
        raise ImportError(
            "OpenCV is required for video preprocessing. Install it with "
            "`pip install opencv-python` or `pip install -r requirements.txt`."
        ) from exc

    extractor = LandmarkExtractor()
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        extractor.close()
        raise RuntimeError(f"Unable to open video: {video_path}")

    source_fps = cap.get(cv2.CAP_PROP_FPS) or target_fps or 15
    stride = max(1, int(round(source_fps / target_fps))) if target_fps else 1
    frames: list[np.ndarray] = []
    index = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if index % stride == 0:
                frames.append(extractor.frame_features(frame))
            index += 1
    finally:
        cap.release()
        extractor.close()

    if not frames:
        raise RuntimeError(f"No frames extracted from {video_path}")
    return np.stack(frames).astype(np.float32)


def resample_sequence(sequence: np.ndarray, length: int = 30) -> np.ndarray:
    if sequence.ndim != 2 or sequence.shape[1] != FEATURE_DIM:
        raise ValueError(f"Expected sequence shape (T, {FEATURE_DIM}), got {sequence.shape}")
    if len(sequence) == length:
        return sequence.astype(np.float32)
    if len(sequence) == 1:
        return np.repeat(sequence, length, axis=0).astype(np.float32)
    source = np.linspace(0, len(sequence) - 1, num=len(sequence))
    target = np.linspace(0, len(sequence) - 1, num=length)
    out = np.empty((length, sequence.shape[1]), dtype=np.float32)
    for feature_index in range(sequence.shape[1]):
        out[:, feature_index] = np.interp(target, source, sequence[:, feature_index])
    return out
