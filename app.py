import streamlit as st
import tensorflow as tf
from tensorflow import keras
from PIL import Image
import numpy as np
import pandas as pd

# ----------------- CONFIG -----------------
IMG_SIZE = (128, 128)   # use same as training
MODEL_PATH = "models/simple_cnn_cifake.h5"

# ----------------- LOAD MODEL -----------------
@st.cache_resource
def load_model():
    model = keras.models.load_model(MODEL_PATH)
    return model

model = load_model()

# We assume class 1 = real, class 0 = fake (AI)
def predict_image(pil_img):
    img = pil_img.convert("RGB").resize(IMG_SIZE)
    arr = np.array(img)              # model has Rescaling(1./255)
    arr = np.expand_dims(arr, 0)     # (1, H, W, 3)
    pred = model.predict(arr, verbose=0)[0][0]
    prob_real = float(pred)
    prob_ai = 1.0 - prob_real
    label = "Real photo" if prob_real >= 0.5 else "AI-generated"
    return label, prob_real, prob_ai

# ----------------- PAGE SETUP -----------------
st.set_page_config(
    page_title="AI Image Authenticity Detector",
    layout="wide",
    page_icon="🔍",
)

# Sidebar
st.sidebar.title("AI Detector")
st.sidebar.write(
    "This tool checks if an image is more likely **real** or **AI-generated**.\n\n"
    "It uses a convolutional neural network trained on CIFAKE dataset and can be "
    "extended with more real/fake images."
)
st.sidebar.markdown("---")
st.sidebar.write("**Note:** Results are probabilistic and not 100% accurate.")

# Main header
st.markdown(
    "<h1 style='text-align: center;'>AI Image Authenticity Detector</h1>",
    unsafe_allow_html=True,
)
st.markdown(
    "<p style='text-align: center;'>Upload photos or AI pictures and get a prediction "
    "with real vs AI probabilities.</p>",
    unsafe_allow_html=True,
)

tab_detect, tab_about = st.tabs(["🔎 Detector", "ℹ️ About Project"])

# ----------------- DETECTOR TAB -----------------
with tab_detect:
    col_single, col_multi = st.columns(2)

    # ---- Single image ----
    with col_single:
        st.subheader("Single image")
        file_single = st.file_uploader(
            "Upload one image", type=["jpg", "jpeg", "png"], key="single"
        )

        if file_single is not None:
            img = Image.open(file_single)
            st.image(img, caption=file_single.name, use_column_width=True)

            label, prob_real, prob_ai = predict_image(img)

            st.markdown("### Result")
            if label == "Real photo":
                st.success(f"Prediction: {label}")
            else:
                st.error(f"Prediction: {label}")

            st.progress(int(prob_real * 100))
            st.write(f"Real probability: **{prob_real:.3f}**")
            st.write(f"AI probability: **{prob_ai:.3f}**")

    # ---- Multiple images ----
    with col_multi:
        st.subheader("Multiple images")
        files_multi = st.file_uploader(
            "Upload multiple images", type=["jpg", "jpeg", "png"],
            accept_multiple_files=True, key="multi"
        )

        if files_multi:
            results = []
            cols = st.columns(3)
            idx = 0

            for file in files_multi:
                img = Image.open(file)
                label, prob_real, prob_ai = predict_image(img)

                # small gallery
                with cols[idx % 3]:
                    if label == "Real photo":
                        color = "green"
                    else:
                        color = "red"
                    st.image(img, caption=file.name, use_column_width=True)
                    st.markdown(
                        f"<p style='color:{color}; font-weight:bold;'>{label}</p>",
                        unsafe_allow_html=True,
                    )
                idx += 1

                results.append({
                    "File": file.name,
                    "Prediction": label,
                    "Real_prob": round(prob_real, 3),
                    "AI_prob": round(prob_ai, 3),
                })

            st.markdown("### Summary")
            df = pd.DataFrame(results)
            st.dataframe(df, use_container_width=True)

# ----------------- ABOUT TAB -----------------
with tab_about:
    st.subheader("About this project")
    st.write(
        "- **Goal:** Detect whether an input image is a real camera photo or AI-generated.\n"
        "- **Model:** Simple CNN trained on the CIFAKE dataset (60k real, 60k synthetic images) "
        "with binary classification (real vs fake).\n"
        "- **Tech stack:** Python, TensorFlow/Keras, Streamlit.\n"
        "- **Usage:** Can be extended with more real and AI images (faces, scenes, etc.) "
        "to improve generalization."
    )
    st.write(
        "In your final year project report, you can describe the dataset, CNN architecture, "
        "training process, evaluation metrics, and this web interface as the user-facing component."
    )
