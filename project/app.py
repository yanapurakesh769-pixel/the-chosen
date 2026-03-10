To create PulseGuard AI, we will build a Streamlit application that uses a Machine Learning approach for blood pressure (BP) prediction. Since you requested the use of Groq, we will use it as an "Intelligent Medical Consultant" that explains the predictions and provides health recommendations, while a Scikit-Learn model handles the numerical estimation.

1. Requirements File (requirements.txt)
Create a file named requirements.txt and paste the following:

Plaintext
streamlit
pandas
numpy
scikit-learn
groq
python-dotenv
2. PulseGuard AI – Application Code (app.py)
This script includes a mock trained model (Random Forest) for prediction and integrates the Groq API (using llama-3.3-70b-versatile or similar) to provide AI-driven insights.

Python
import streamlit as st
import pandas as pd
import numpy as np
from groq import Groq
from sklearn.ensemble import RandomForestRegressor
import os

# --- PAGE CONFIG ---
st.set_page_config(page_title="PulseGuard AI", page_icon="❤️", layout="centered")

# --- INITIALIZE GROQ CLIENT ---
# Make sure to set your GROQ_API_KEY in your environment variables or Streamlit secrets
client = Groq(api_key="YOUR_GROQ_API_KEY")

# --- MOCK MODEL TRAINING (For Demonstration) ---
# In a real app, you would load a pre-trained .pkl file
def get_mock_model():
    # Features: [Age, BMI, Heart Rate, Daily Steps/1000, Sleep Hours]
    X = np.array([[25, 22, 70, 8, 8], [50, 30, 85, 2, 5], [40, 26, 75, 5, 7], [65, 28, 80, 3, 6]])
    y = np.array([[115, 75], [145, 95], [125, 82], [140, 90]]) # [Systolic, Diastolic]
    model = RandomForestRegressor(n_estimators=100)
    model.fit(X, y)
    return model

model = get_mock_model()

# --- APP UI ---
st.title("❤️ PulseGuard AI")
st.subheader("Intelligent Blood Pressure Prediction System")
st.write("Enter your health metrics below to get an AI-powered BP estimation and health advice.")

with st.container():
    col1, col2 = st.columns(2)
    with col1:
        age = st.number_input("Age", min_value=1, max_value=120, value=30)
        weight = st.number_input("Weight (kg)", min_value=10.0, max_value=200.0, value=70.0)
        height = st.number_input("Height (cm)", min_value=50.0, max_value=250.0, value=170.0)
    with col2:
        hr = st.number_input("Resting Heart Rate (bpm)", min_value=40, max_value=150, value=72)
        steps = st.number_input("Daily Steps", min_value=0, max_value=50000, value=5000)
        sleep = st.slider("Average Sleep (Hours)", 0.0, 12.0, 7.0)

# Calculate BMI
bmi = weight / ((height / 100) ** 2)

if st.button("Predict & Analyze"):
    # 1. Numerical Prediction
    input_data = np.array([[age, bmi, hr, steps/1000, sleep]])
    prediction = model.predict(input_data)[0]
    sbp, dbp = round(prediction[0]), round(prediction[1])
    
    # Display Results
    st.markdown("---")
    st.header(f"Estimated BP: **{sbp}/{dbp} mmHg**")
    
    # 2. Groq AI Analysis
    with st.spinner("PulseGuard AI is analyzing your data..."):
        prompt = f"""
        As a medical AI assistant, analyze the following health profile:
        - Age: {age}
        - BMI: {bmi:.1f}
        - Heart Rate: {hr} bpm
        - Daily Activity: {steps} steps
        - Sleep: {sleep} hours
        - Predicted BP: {sbp}/{dbp} mmHg
        
        Provide a brief summary of the risk level (Normal, Elevated, Hypertension) 
        and 3 actionable lifestyle tips. Keep it concise and professional.
        Include a disclaimer that this is not a clinical diagnosis.
        """
        
        try:
            chat_completion = client.chat.completions.create(
                messages=[{"role": "user", "content": prompt}],
                model="llama-3.3-70b-versatile",
            )
            ai_response = chat_completion.choices[0].message.content
            st.info(ai_response)
        except Exception as e:
            st.error(f"Groq API Error: {e}")

st.sidebar.markdown("### About PulseGuard AI")
st.sidebar.info("PulseGuard uses Machine Learning and LLMs (Groq) to provide early insights into cardiovascular health.")
3. How it Works
Streamlit Frontend: Provides a clean UI for users to input age, weight, height, heart rate, and lifestyle data.

ML Model: Uses a RandomForestRegressor to map user features to Systolic and Diastolic values.

Groq Integration: The app sends the numerical prediction and user data to Groq's LLM to generate a personalized health interpretation.

Health Classification: It uses the calculated BMI and user activity to provide context-aware feedback.


Shutterstock
Explore
4. Setup Instructions
Install the requirements: pip install -r requirements.txt

Get a free API key from Groq Cloud.

Replace "YOUR_GROQ_API_KEY" in the code with your actual key.

Run the app: streamlit run app.py

Would you like me to refine the prompt for Groq to include specific medical guidelines (like AHA/ACC standards) in the analysis?