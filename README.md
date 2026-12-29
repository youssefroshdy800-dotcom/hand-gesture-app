# Hand Gesture Recognition

Use Python 3.12.

## 1. Data
One folder per gesture, 50+ photos each (at least 10 usable ones are required):

    data/open/*.jpg
    data/fist/*.jpg
    data/peace/*.jpg

## 2. Train
    pip install -r requirements.txt
    python train.py

The first run downloads `hand_landmarker.task`. Training saves `model.joblib`.

## 3. Run locally
    streamlit run app.py

## 4. Deploy (Streamlit Community Cloud)
1. Push all files, including `model.joblib`, to a GitHub repo (keep them in the repo root).
2. Go to https://share.streamlit.io, sign in with GitHub, and create a new app.
3. Choose the repo, set the main file to `app.py`, pick Python 3.12 in the advanced settings, then deploy.

Train with the same library versions that the server installs; `pip freeze`
shows yours, and you can pin them in `requirements.txt`.
