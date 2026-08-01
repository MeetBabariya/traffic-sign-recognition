"""Streamlit demo: upload a traffic-sign image and classify it.

Run:
    streamlit run app.py
"""
from pathlib import Path

import streamlit as st
from PIL import Image

from src.predict import predict

st.set_page_config(page_title="Traffic Sign Recognition", page_icon="🚦", layout="centered")

st.title("🚦 German Traffic Sign Recognition")
st.caption(
    "A convolutional neural network (PyTorch) trained on the GTSRB dataset to classify "
    "German traffic signs into 43 categories — the kind of perception model used in "
    "driver-assistance systems."
)

ckpt = Path("models/gtsrb_cnn.pth")
if not ckpt.exists():
    st.warning("No trained model found. Train one first: `python -m src.train`.")
    st.stop()

uploaded = st.file_uploader("Upload a traffic-sign image", type=["png", "jpg", "jpeg", "ppm"])

if uploaded:
    image = Image.open(uploaded)
    col1, col2 = st.columns([1, 1.3])
    with col1:
        st.image(image, caption="Input", use_container_width=True)
    with col2:
        results = predict(image, top_k=3)
        name, prob = results[0]
        st.markdown(f"### {name}")
        st.markdown(f"**Confidence: {prob*100:.1f}%**")
        st.divider()
        st.caption("Top predictions")
        for n, p in results:
            st.write(f"{p*100:5.1f}%  —  {n}")
            st.progress(p)
