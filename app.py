from pathlib import Path

import joblib
import numpy as np
import streamlit as st
from PIL import Image, ImageDraw, ImageOps

from features import create_detector, extract_landmarks

MODEL_PATH = Path(__file__).with_name("model.joblib")

st.set_page_config(page_title="Hand Gesture Recognition")
st.title("Hand Gesture Recognition")


@st.cache_resource
def get_detector():
    return create_detector()


@st.cache_resource
def get_bundle(mtime):
    return joblib.load(MODEL_PATH)


source = st.radio("Input", ["Camera", "Upload image"], horizontal=True)
if source == "Camera":
    file = st.camera_input("Show your hand")
else:
    file = st.file_uploader("Image", type=["jpg", "jpeg", "png"])

if file:
    img = ImageOps.exif_transpose(Image.open(file)).convert("RGB")
    found = extract_landmarks(get_detector(), np.array(img))
    if found is None:
        st.warning("No hand detected. Try better light and keep the whole hand visible.")
        st.stop()

    features, pixels = found
    draw = ImageDraw.Draw(img)
    r = max(3, img.width // 150)
    for x, y in pixels:
        draw.ellipse((x - r, y - r, x + r, y + r), fill=(0, 255, 0))
    st.image(img)

    if not MODEL_PATH.exists():
        st.info("Landmarks only: run train.py to create model.joblib.")
        st.stop()

    bundle = get_bundle(MODEL_PATH.stat().st_mtime)
    probs = bundle["model"].predict_proba([features])[0]
    names = bundle["encoder"].inverse_transform(bundle["model"].classes_)
    best = int(probs.argmax())
    st.metric("Prediction", names[best], f"{probs[best]:.0%} confidence", delta_color="off")
    st.bar_chart({"class": list(names), "probability": probs}, x="class", y="probability")
