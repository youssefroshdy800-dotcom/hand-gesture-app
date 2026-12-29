"""Train from a folder of images: data/<class_name>/*.jpg"""
from pathlib import Path

import joblib
import numpy as np
from PIL import Image, ImageOps
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import SVC

from features import LandmarkNormalizer, create_detector, extract_landmarks


def load_dataset(root="data"):
    detector = create_detector()
    X, labels = [], []
    for path in sorted(Path(root).glob("*/*")):
        if path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
            continue
        img = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
        found = extract_landmarks(detector, np.array(img))
        if found is None:
            print("no hand found:", path)
            continue
        X.append(found[0])
        labels.append(path.parent.name)
    return np.array(X), np.array(labels)


def train(X, labels, out="model.joblib"):
    encoder = LabelEncoder()  # target encoder: class name -> integer
    y = encoder.fit_transform(labels)
    if len(encoder.classes_) < 2 or np.bincount(y).min() < 10:
        raise SystemExit("Need at least 2 classes with 10+ usable images each.")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42)

    model = Pipeline([
        ("normalize", LandmarkNormalizer()),
        ("scale", StandardScaler()),
        ("clf", CalibratedClassifierCV(SVC(C=10), ensemble=False)),
    ])
    model.fit(X_train, y_train)
    print(classification_report(y_test, model.predict(X_test),
                                labels=range(len(encoder.classes_)),
                                target_names=encoder.classes_))
    joblib.dump({"model": model, "encoder": encoder}, out)
    print("saved", out)


if __name__ == "__main__":
    train(*load_dataset())
