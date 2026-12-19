
import streamlit as st
import joblib
import re
import string
from pathlib import Path

# Page configuration
st.set_page_config(
    page_title="Spam Message Detector",
    page_icon="📩",
    layout="centered"
)

# Load trained model
BASE_DIR = Path(__file__).resolve().parent

model = joblib.load(BASE_DIR / "models" / "spam_model.pkl")
tfidf = joblib.load(BASE_DIR / "models" / "tfidf_vectorizer.pkl")


# Text cleaning function
def clean_text(text):
    text = text.lower()
    text = re.sub(r'http\S+|www\S+', '', text)
    text = re.sub(r'\S+@\S+', '', text)
    text = re.sub(r'\d+', '', text)
    text = text.translate(
        str.maketrans('', '', string.punctuation)
    )
    text = re.sub(r'\s+', ' ', text).strip()

    return text


# Application title
st.title("📩 Spam Message Detection System")

st.write(
    "Enter an SMS message below to check whether "
    "it is Spam or a Normal message."
)

st.divider()

# User input
message = st.text_area(
    "Enter your message:",
    placeholder="Example: Congratulations! You won a free prize!",
    height=120
)

# Prediction button
if st.button("Detect Message", type="primary"):

    if message.strip() == "":
        st.warning("Please enter a message first.")

    else:
        cleaned_message = clean_text(message)

        message_vector = tfidf.transform([cleaned_message])

        prediction = model.predict(message_vector)[0]

        st.divider()

        if prediction == 1:
            st.error("🚨 SPAM MESSAGE DETECTED!")
            st.write("This message is classified as spam.")

        else:
            st.success("✅ NORMAL MESSAGE")
            st.write("This message is classified as legitimate.")

st.divider()

st.caption("Machine Learning Project | NLP + TF-IDF")
st.caption("Built using Python, Scikit-learn and Streamlit")
