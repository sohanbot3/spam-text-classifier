import streamlit as st
import joblib

# Load model and vectorizer
model = joblib.load("models/spam_model.pkl")
vectorizer = joblib.load("models/tfidf_vectorizer.pkl")

st.title("Spam Text Classifier")
st.write("Type a message below and click Predict.")

# Text box for user input
msg = st.text_area("Your message:")

# Button
if st.button("Predict"):
    if msg.strip() == "":
        st.warning("Please type a message first.")
    else:
        vec = vectorizer.transform([msg])
        pred = model.predict(vec)[0]
        if pred == "spam":
            st.error("🚨 SPAM")
        else:
            st.success("✅ HAM (Not Spam)")