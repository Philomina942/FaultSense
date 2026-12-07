import streamlit as st
import pandas as pd
import os

st.title("📊 FaultSense – Visualization Dashboard")
st.caption("Analyze fault trends, severity distribution, and feature insights")
st.markdown("---")

if os.path.exists("fault_history.csv"):
    df = pd.read_csv("fault_history.csv")

    # =========================
    # RAW DATA TABLE
    # =========================
    st.subheader("📜 Data")
    st.dataframe(df, use_container_width=True)

    # =========================
    # FAULT TREND BY FEATURE
    # =========================
    st.subheader("📈 Fault Trend by Feature")

    features = df["feature"].unique().tolist()
    selected = st.selectbox("Select Feature", features)

    df_feat = df[df["feature"] == selected].copy()
    df_feat["time"] = pd.to_datetime(df_feat["time"])
    df_feat = df_feat.set_index("time").sort_index()

    st.line_chart(df_feat["value"])

    # =========================
    # SEVERITY DISTRIBUTION
    # =========================
    st.subheader("🔥 Severity Distribution")
    st.bar_chart(df["severity"].value_counts())

    # =========================
    # FEATURE FREQUENCY
    # =========================
    st.subheader("⚠️ Feature Frequency")
    st.bar_chart(df["feature"].value_counts())

    # =========================
    # MOST FREQUENT FAULT FEATURE
    # =========================
    st.subheader("🏆 Most Frequent Fault Feature")

    feature_counts = df["feature"].value_counts()
    most_common = feature_counts.idxmax()

    st.success(f"Most frequent fault is caused by: {most_common}")

    # =========================
    # PERCENTAGE CONTRIBUTION
    # =========================
    percentage = (feature_counts.max() / feature_counts.sum()) * 100

    st.info(f"{most_common} contributes {round(percentage, 2)}% of total faults")

else:
    st.info("No fault data available yet. Run an analysis from the main page first.")