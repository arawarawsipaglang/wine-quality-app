import streamlit as st
import joblib
import numpy as np

# Load model and scaler
model = joblib.load('wine_model.pkl')
scaler = joblib.load('scaler.pkl')

# Feature names
feature_names = ['fixed acidity', 'volatile acidity', 'citric acid', 'residual sugar',
                 'chlorides', 'free sulfur dioxide', 'total sulfur dioxide', 'density',
                 'pH', 'sulphates', 'alcohol']

st.title("🍷 Wine Quality Predictor")
st.write("Enter the chemical attributes of a wine sample to predict its quality.")

# Input fields
user_input = []
for feature in feature_names:
    value = st.number_input(f"{feature}", min_value=0.0, format="%.4f")
    user_input.append(value)

# Predict button
if st.button("Predict Quality"):
    scaled_input = scaler.transform([user_input])
    prediction = model.predict(scaled_input)[0]
    confidence = model.predict_proba(scaled_input)[0][prediction]

    st.subheader("Prediction Result")
    st.write(f"**Quality:** {'Good' if prediction == 1 else 'Not Good'}")
    st.write(f"**Confidence Score:** {confidence:.2f}")