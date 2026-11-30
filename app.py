
import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image

st.set_page_config(page_title="Animal AI", page_icon="🐾")

ANIMALS = [
    "cat", "cow", "dog", "elephant",
    "goat", "horse", "rabbit", "sheep"
]

@st.cache_resource
def load_model():
    return tf.keras.models.load_model("animal_model.keras")

st.title("🐾 Animal AI")
st.subheader("Animal Recognition System")
st.write("Upload an animal picture to let AI recognize it.")

uploaded = st.file_uploader(
    "Choose an animal picture",
    type=["jpg", "jpeg", "png"]
)

if uploaded:
    image = Image.open(uploaded).convert("RGB")
    st.image(image, caption="Selected picture", width=300)

    if st.button("Predict Animal"):
        with st.spinner("Analyzing picture..."):
            model = load_model()
            resized = image.resize((128, 128))
            array = np.array(resized) / 255.0
            array = np.expand_dims(array, axis=0)

            result = model.predict(array, verbose=0)[0]
            index = int(np.argmax(result))

        st.success(f"Predicted Animal: {ANIMALS[index].title()}")
        st.write(f"Confidence: {result[index] * 100:.2f}%")

st.caption("Animal AI | Animal Recognition Project")

