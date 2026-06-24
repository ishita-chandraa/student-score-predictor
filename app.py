import streamlit as st
import pandas as pd
import joblib

# Load trained model
model = joblib.load("student_score_model.pkl")

st.title("🎓 Student Score Predictor")

hours = st.slider(
    "Hours Studied",
    0.0,
    10.0,
    5.0
)

if st.button("Predict Score"):

    prediction = model.predict(
        pd.DataFrame({"Hours": [hours]})
    )

    st.metric(
        label="Predicted Score",
        value=f"{prediction[0]:.2f}"
    )