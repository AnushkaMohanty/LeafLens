import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

import streamlit as st
import numpy as np
import json
import gdown

from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
from tensorflow.keras.applications.efficientnet import preprocess_input
from PIL import Image

IMG_SIZE = (160, 160)

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="Crop Disease Detector",
    page_icon="🌿",
    layout="centered"
)

# ---------------- DOWNLOAD MODEL ----------------
MODEL_PATH = "effnet_final_plant_disease_recog_model_pwp.keras"

if not os.path.exists(MODEL_PATH):

    file_id = "12t6Al-bX5W9aHx02GlHvzrxanYNxSAVB"

    url = f"https://drive.google.com/uc?id={file_id}"

    with st.spinner("Downloading AI model... Please wait."):
        gdown.download(url, MODEL_PATH, quiet=False)

# ---------------- LOAD MODEL ----------------
@st.cache_resource
def load_my_model():
    return load_model(MODEL_PATH)

model = load_my_model()

# ---------------- LOAD CLASS NAMES ----------------
with open("class_names.json", "r") as f:
    class_names = json.load(f)

# Hide background class from UI
EXCLUDED_CLASSES = ["Background_without_leaves"]

plants = sorted(list(set([
    name.split("___")[0]
    for name in class_names
    if name not in EXCLUDED_CLASSES
])))

# ---------------- UI ----------------
st.title("🌿 LeafLens")
st.caption("AI-Powered Plant Disease Detection System")

st.write(
    "Upload a leaf image and the AI model will predict the plant disease."
)

st.warning(
    "⚠️ Please upload clear leaf images from supported plants for accurate predictions."
)

# ---------------- SUPPORTED PLANTS ----------------
with st.expander("🌱 See Supported Plants"):
    for plant in plants:
        st.markdown(f"- {plant}")

# ---------------- FILE UPLOADER ----------------
uploaded_file = st.file_uploader(
    "Upload a leaf image",
    type=["jpg", "jpeg", "png"]
)

# ---------------- PREDICTION ----------------
if uploaded_file is not None:

    # Display image
    img = Image.open(uploaded_file).convert("RGB")

    st.image(
        img,
        caption="Uploaded Image",
        width="stretch"
    )

    # ---------------- SUBMIT BUTTON ----------------
    analyze_clicked = st.button(
        "🔍 Analyze Leaf",
        width="stretch",
        type="primary"
    )

    if analyze_clicked:
        with st.spinner("🌿 Analyzing leaf... please wait."):
            # Preprocess image
            img_proc = img.resize(IMG_SIZE)

            img_array = image.img_to_array(img_proc)
            img_array = preprocess_input(img_array)
            img_array = np.expand_dims(img_array, axis=0)

            # Predict
            prediction = model.predict(img_array)[0]

        predicted_index = np.argmax(prediction)
        predicted_class = class_names[predicted_index]
        confidence = float(np.max(prediction)) * 100

        # ---------------- BACKGROUND CHECK ----------------
        if predicted_class == "Background_without_leaves":
            st.error(
                "❌ No leaf detected. Please upload a clear leaf image."
            )
            st.stop()

        # ---------------- LOW CONFIDENCE WARNING ----------------
        if confidence < 40:
            st.warning(
                "⚠️ Low confidence prediction. Try uploading a clearer leaf image."
            )

        # ---------------- SPLIT PLANT + DISEASE ----------------
        if "___" in predicted_class:
            plant, disease = predicted_class.split("___")
        else:
            plant = predicted_class
            disease = "Healthy / Unknown"

        # ---------------- RESULT ----------------
        st.success("✅ Prediction Complete!")

        st.markdown("## 🌿 Detected Result")

        col1, col2 = st.columns(2)

        col1.metric("🌱 Plant", plant)
        col2.metric("🦠 Disease", disease)

        st.progress(int(confidence))

        st.write(f"### Confidence: {confidence:.2f}%")