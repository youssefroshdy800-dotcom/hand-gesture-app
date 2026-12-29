"""Landmark extraction and transformation, shared by train.py and app.py."""
import urllib.request
from pathlib import Path

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin

MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
             "hand_landmarker/float16/latest/hand_landmarker.task")
TASK_PATH = Path(__file__).with_name("hand_landmarker.task")


class LandmarkNormalizer(BaseEstimator, TransformerMixin):
    """(n, 63) raw landmarks -> wrist at origin, hand size scaled to 1."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        pts = np.asarray(X, dtype=np.float32).reshape(-1, 21, 3)
        pts = pts - pts[:, :1, :]  # translation: wrist = (0, 0, 0)
        size = np.linalg.norm(pts[:, :, :2], axis=2).max(axis=1)
        size = np.maximum(size, 1e-6)[:, None, None]
        return (pts / size).reshape(len(pts), -1)


def create_detector():
    import mediapipe as mp

    if not TASK_PATH.exists():
        tmp = TASK_PATH.with_suffix(".part")
        urllib.request.urlretrieve(MODEL_URL, tmp)
        tmp.rename(TASK_PATH)

    options = mp.tasks.vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(TASK_PATH)),
        num_hands=1,
    )
    return mp.tasks.vision.HandLandmarker.create_from_options(options)


def extract_landmarks(detector, rgb):
    """rgb: uint8 HxWx3. Returns (63 features, 21 pixel points) or None."""
    import mediapipe as mp

    rgb = np.ascontiguousarray(rgb, dtype=np.uint8)
    result = detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
    if not result.hand_landmarks:
        return None

    h, w = rgb.shape[:2]
    # pixel units, so the image aspect ratio does not distort the hand
    pts = np.array([[p.x * w, p.y * h, p.z * w] for p in result.hand_landmarks[0]],
                   dtype=np.float32)
    pixels = pts[:, :2].copy()

    # mirror left hands so both hands share one representation
    if result.handedness[0][0].category_name == "Left":
        pts[:, 0] *= -1

    return pts.ravel(), pixels
