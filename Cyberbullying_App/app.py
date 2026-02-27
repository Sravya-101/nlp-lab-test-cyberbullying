# Streamlit app for cyberbullying detection
import streamlit as st
from model import predict_text

st.title("Cyberbullying Detection using NLP")

text_input = st.text_area("Enter text to analyze:")

if st.button("Predict"):
    if text_input:
        label, prob = predict_text(text_input)
        pct = f"{prob*100:.1f}%"
        st.write("**Prediction:**", label)
        st.write("**Confidence:**", pct)
    else:
        st.write("Please enter some text to analyze.")
