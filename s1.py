import streamlit as st
import numpy as np
from PIL import Image
import tensorflow as tf
from tensorflow.keras.models import load_model

# Constants
IMG_SIZE = 64
class_name = ["Normal", "Tumor"]

# Load the model (ensure the .h5 file path is correct)
model = load_model("brain_tumor.h5")

# Define prediction function
def predict(img):
    img = img.convert("RGB")  # Ensure image has 3 channels
    img = img.resize((IMG_SIZE, IMG_SIZE))  # Resize to model input size
    img = np.array(img) / 255.0  # Normalize to [0,1]
    img = np.expand_dims(img, axis=0)  # Add batch dimension
    prediction = model.predict(img)
    return class_name[int(prediction[0][0] > 0.5)]  # Threshold at 0.5

# Streamlit UI
st.title("🧠 Brain Tumor Detector")
st.write("Upload a brain scan image to predict if it is **Normal** or **Tumor**.")

# Image upload
uploaded_image = st.file_uploader("Choose an image...", type=["jpg", "png", "jpeg"])

# If an image is uploaded
if uploaded_image is not None:
    img = Image.open(uploaded_image)
    st.image(img, caption="Uploaded Image", use_column_width=True)
    st.write("Classifying...")

    # Prediction
    result = predict(img)
    st.markdown(f"### 🩺 Prediction: `{result}`")
