import streamlit as st
import pandas as pd

st.set_page_config(page_title="No-Show Predictor", layout="wide")

st.title("📊 Appointment No-Show Dashboard")

df = pd.read_csv("data/predictions.csv")

st.metric("Total Appointments", len(df))
st.metric("Predicted No-Shows (score ≥ 0.6)", (df["risk_score"] >= 0.6).sum())

st.subheader("Predictions Table")
st.dataframe(df.sort_values("risk_score", ascending=False))

st.subheader("Risk Score Distribution")
st.bar_chart(df["risk_score"])
