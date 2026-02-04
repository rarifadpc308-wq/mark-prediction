import streamlit as st
import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression

# Page Configuration
st.set_page_config(page_title="EduPredict AI", page_icon="🎓", layout="centered")

# Custom CSS for a cleaner look
st.markdown("""
    <style>
    .main { background-color: #f5f7f9; }
    .stButton>button { width: 100%; border-radius: 5px; height: 3em; background-color: #007bff; color: white; }
    </style>
    """, unsafe_allow_html=True)

# --- DATA & MODEL ---
@st.cache_data
def train_model():
    data = {
        "StudyHours": [1,2,3,4,5,6,7,8,2,3,6,7],
        "Attendance": [50,55,60,65,70,80,90,95,40,45,85,88],
        "Result": [0,0,0,0,1,1,1,1,0,0,1,1]
    }
    df = pd.DataFrame(data)
    X = df[["StudyHours", "Attendance"]]
    y = df["Result"]
    model = LogisticRegression()
    model.fit(X, y)
    return model

model = train_model()

# --- SIDEBAR INPUTS ---
st.sidebar.header("📋 Student Metrics")
st.sidebar.info("Adjust the sliders below to see the real-time prediction.")
study_hours = st.sidebar.slider("Daily Study Hours", 0, 12, 5)
attendance = st.sidebar.slider("Attendance Percentage", 0, 100, 75)

# --- MAIN UI ---
st.title("🎓 Student Success Predictor")
st.markdown("This AI tool uses **Logistic Regression** to estimate the likelihood of a student passing based on their engagement metrics.")

col1, col2 = st.columns(2)

with col1:
    st.subheader("Input Summary")
    st.write(f"📖 Study Time: **{study_hours} hrs/day**")
    st.write(f"🏫 Attendance: **{attendance}%**")

# --- PREDICTION LOGIC ---
new_data = pd.DataFrame([[study_hours, attendance]], columns=["StudyHours", "Attendance"])
prediction = model.predict(new_data)
# Get probability (returns [fail_prob, pass_prob])
prob = model.predict_proba(new_data)[0]

with col2:
    st.subheader("AI Verdict")
    if prediction[0] == 1:
        st.success(f"### PASSING")
    else:
        st.error(f"### AT RISK")

st.divider()

# --- PROBABILITY CHART ---
st.subheader("📊 Confidence Breakdown")
prob_df = pd.DataFrame({
    'Outcome': ['Fail', 'Pass'],
    'Probability (%)': [prob[0] * 100, prob[1] * 100]
})

st.bar_chart(data=prob_df, x='Outcome', y='Probability (%)', color="#007bff")

st.info(f"The model is **{max(prob)*100:.1f}%** confident in this prediction.")
