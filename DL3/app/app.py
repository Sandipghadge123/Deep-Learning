
import streamlit as st
import pickle
import numpy as np
from pathlib import Path

from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences

# File paths
APP_DIR = Path(__file__).resolve().parent
BASE_DIR = APP_DIR.parent

# Load model and files
@st.cache_resource
def load_resources():

    model = load_model(APP_DIR / "lstm_model.h5")

    # Build model with the actual sequence length
    with open(BASE_DIR / "max_len.pkl", "rb") as f:
        max_len = pickle.load(f)

    model.build((None, max_len))

    with open(APP_DIR / "tokenizer.pkl", "rb") as f:
        tokenizer = pickle.load(f)

    return model, tokenizer, max_len


model, tokenizer, max_len = load_resources()

# Prediction function
def predict_next_word(text):

    sequence = tokenizer.texts_to_sequences([text])

    if not sequence[0]:
        return None

    sequence = pad_sequences(
        sequence,
        maxlen=max_len,
        padding="pre"
    )

    prediction = model.predict(sequence, verbose=0)

    predicted_index = int(np.argmax(prediction))

    return tokenizer.index_word.get(predicted_index)


# Streamlit page
st.set_page_config(
    page_title="Next Word Prediction",
    page_icon="🧠",
    layout="centered"
)

st.title("🧠 Next Word Prediction (LSTM)")

st.write("Enter a sentence and the model will predict the next word.")

st.divider()

user_input = st.text_input(
    "✍️ Enter your sentence:",
    placeholder="Example: are you a"
)

if st.button("Predict Next Word", use_container_width=True):

    if not user_input.strip():
        st.warning("Please enter some text.")

    else:
        next_word = predict_next_word(user_input)

        if next_word:
            st.success(f"Predicted Next Word: **{next_word}**")
        else:
            st.warning("Could not predict. Please enter words from the training vocabulary.")

st.divider()

st.caption(
    "LSTM-based Next Word Prediction using TensorFlow and Streamlit"
)
