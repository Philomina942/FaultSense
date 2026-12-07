import streamlit as st
import numpy as np
import joblib
import shap
import matplotlib.pyplot as plt
import plotly.graph_objects as go
import pandas as pd
import datetime
import os
import warnings

warnings.filterwarnings("ignore")

# =========================
# THRESHOLDS
# =========================
THRESHOLDS = {
    "CPU Utilization":   (55, 75),
    "Memory Usage":      (55, 75),
    "Disk I/O":          (30, 42),
    "Network Latency":   (80, 200),
    "Process Count":     (600, 800),
    "Core Temperature":  (60, 75),
    "Power Consumption": (200, 280),
}

RECOMMENDATIONS = {
    "Core Temperature":  "Initiate secondary coolant cycle immediately. Check heat-sink and fans.",
    "CPU Utilization":   "Reduce CPU load by closing unnecessary processes or scaling workload.",
    "Memory Usage":      "Close background applications or increase available RAM.",
    "Disk I/O":          "Check disk health, reduce heavy read/write operations.",
    "Network Latency":   "Investigate network congestion or bandwidth issues.",
    "Process Count":     "Kill unnecessary processes to reduce system load.",
    "Power Consumption": "Optimize power settings or check for power anomalies.",
}

def get_severity(feature, value):
    low, high = THRESHOLDS.get(feature, (60, 80))
    if value > high:
        return "HIGH"
    elif value > low:
        return "MEDIUM"
    return "LOW"

def get_recommendation(feature):
    return RECOMMENDATIONS.get(feature, "Investigate and optimize this parameter.")

# =========================
# LOG FAULT
# =========================
def log_fault(feature, value, severity):
    history_file = "fault_history.csv"
    new_row = {
        "time":     datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "feature":  feature,
        "value":    round(float(value), 2),
        "severity": severity
    }
    df_new = pd.DataFrame([new_row])
    if os.path.exists(history_file):
        try:
            df_history = pd.read_csv(history_file)
            df_history = df_history.loc[:, ~df_history.columns.str.contains('SI No', case=False)]
            df_history = pd.concat([df_history, df_new], ignore_index=True)
        except Exception:
            df_history = df_new
    else:
        df_history = df_new
    df_history[['time', 'feature', 'value', 'severity']].to_csv(history_file, index=False)

# =========================
# RULE-BASED FAULT CHECK
# Fault if ANY parameter is HIGH or 2+ are MEDIUM
# =========================
def rule_based_fault(values_dict):
    severities   = {feat: get_severity(feat, val) for feat, val in values_dict.items()}
    high_count   = sum(1 for s in severities.values() if s == "HIGH")
    medium_count = sum(1 for s in severities.values() if s == "MEDIUM")
    return high_count >= 1 or medium_count >= 2, severities

# =========================
# PAGE CONFIG & CSS
# =========================
st.set_page_config(page_title="FaultSense", layout="wide", initial_sidebar_state="collapsed")

st.markdown("""
<style>
    [data-testid="stAppViewContainer"] { background: #020617; color: #e2e8f0; }
    .main .block-container { max-width: 1350px; padding-top: 1rem; }
    .card {
        background: rgba(15, 23, 42, 0.95);
        border-radius: 12px;
        padding: 22px;
        border: 1px solid rgba(255,255,255,0.08);
        margin-bottom: 20px;
    }
    .fault-box { border: 2px solid #ef4444; }
    .stButton>button {
        background: linear-gradient(90deg, #06b6d4, #22d3ee);
        color: #0f172a;
        font-weight: bold;
        border-radius: 8px;
        height: 52px;
        font-size: 16px;
    }
</style>
""", unsafe_allow_html=True)

# =========================
# HEADER
# =========================
col1, col2 = st.columns([3, 1])
with col1:
    st.image("faultsense-logo.png", width=400)
with col2:
    st.markdown(
        '<div style="margin-top:20px;">'
        '<span style="color:#22c55e; font-size:17px; font-weight:600;">● SYSTEM MONITORING ACTIVE</span>'
        '</div>',
        unsafe_allow_html=True
    )

# =========================
# LOAD MODEL
# =========================
@st.cache_resource
def load_model():
    model  = joblib.load("System.joblib")
    scaler = joblib.load("scaler.joblib")
    return model, scaler

model, scaler = load_model()

feature_names = [
    "CPU Utilization", "Memory Usage", "Disk I/O",
    "Network Latency", "Process Count", "Core Temperature", "Power Consumption"
]

# =========================
# MAIN LAYOUT — SLIDERS
# =========================
left_col, right_col = st.columns([2, 1.15])

with left_col:
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.subheader("⚙️ System Parameters")

    c1, c2 = st.columns(2)
    with c1:
        cpu           = st.slider("CPU Usage (%)",                0,   100,  47)
        disk_io       = st.slider("Disk I/O (utilization score)", 0,    50,  25)
        process_count = st.slider("Process Count",                0,   999, 300)
        power         = st.slider("Power Consumption (W)",        0,   500, 210)
    with c2:
        memory        = st.slider("Memory Usage (%)",             0,   100,  60)
        network       = st.slider("Network Latency (ms)",         0,   500,  90)
        core_temp     = st.slider("Core Temperature (°C)",       30,   110,  65)

    st.markdown('</div>', unsafe_allow_html=True)
    analyze_btn = st.button("🚀 ANALYZE SYSTEM", use_container_width=True, type="primary")

# =========================
# HEALTH SCORE GAUGE
# =========================
with right_col:
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.subheader("SYSTEM HEALTH SCORE")

    def param_penalty(feat, val):
        low, high = THRESHOLDS[feat]
        if val <= low:
            return 0
        if val <= high:
            return (val - low) / (high - low) * 15
        return 15 + (val - high) / max(high, 1) * 20

    penalty      = sum(param_penalty(f, v) for f, v in zip(
        feature_names, [cpu, memory, disk_io, network, process_count, core_temp, power]
    ))
    health_score = max(5, int(100 - penalty))
    color        = "#22c55e" if health_score >= 70 else ("#f59e0b" if health_score >= 40 else "#ef4444")

    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=health_score,
        number={'font': {'size': 72, 'color': color}},
        title={'text': "HEALTH SCORE"},
        gauge={
            'axis': {'range': [0, 100]},
            'bar':  {'color': color},
            'steps': [
                {'range': [0,  40], 'color': "#7f1d1d"},
                {'range': [40, 70], 'color': "#92400e"},
                {'range': [70,100], 'color': "#166534"},
            ]
        }
    ))
    fig.update_layout(height=320, paper_bgcolor="rgba(0,0,0,0)")
    st.plotly_chart(fig, use_container_width=True)
    st.markdown('</div>', unsafe_allow_html=True)

# =========================
# LIVE PARAMETER STATUS (always visible)
# =========================
st.markdown("### 📊 Parameter Status")

param_vals = {
    "CPU Utilization":   cpu,
    "Memory Usage":      memory,
    "Disk I/O":          disk_io,
    "Network Latency":   network,
    "Process Count":     process_count,
    "Core Temperature":  core_temp,
    "Power Consumption": power,
}

severity_icon = {"LOW": "🟢", "MEDIUM": "🟠", "HIGH": "🔴"}
cols = st.columns(7)
for col, (feat, val) in zip(cols, param_vals.items()):
    sev = get_severity(feat, val)
    col.metric(label=f"{severity_icon[sev]} {feat.split()[0]}", value=f"{val:.0f}", delta=sev)

# =========================
# ANALYSIS RESULT
# =========================
if analyze_btn:
    input_data   = np.array([[cpu, memory, disk_io, network, process_count, core_temp, power]])
    scaled_input = scaler.transform(input_data)
    prediction   = model.predict(scaled_input)[0]

    try:
        fault_prob = model.predict_proba(scaled_input)[0][1]
    except Exception:
        fault_prob = 0.0

    rule_fault, severities = rule_based_fault(param_vals)

    # Fault if model predicts 1, OR probability > 25%, OR rule triggers
    is_fault = (prediction == 1) or (fault_prob > 0.25) or rule_fault

    st.markdown("---")

    # ── FAULT DETECTED ───────────────────────────────────────────
    if is_fault:
        st.markdown('<div class="card fault-box">', unsafe_allow_html=True)
        st.markdown("### ⚠️ SYSTEM FAULT DETECTED")

        # Show detection reason
        if prediction == 1:
            st.info(f"🤖 ML Model detected a fault with **{fault_prob*100:.1f}%** probability.")
        elif fault_prob > 0.25:
            st.info(f"🤖 ML Model fault probability: **{fault_prob*100:.1f}%** — exceeds safe threshold.")
        else:
            st.info("📏 Rule-based detection: one or more parameters exceed safe thresholds.")

        # SHAP values
        shap_failed = False
        try:
            explainer   = shap.Explainer(model)
            shap_values = explainer(scaled_input)
            shap_vals   = (
                shap_values.values[0, :, 1]
                if len(shap_values.values.shape) == 3
                else shap_values.values[0]
            )
        except Exception:
            shap_vals   = np.zeros(len(feature_names))
            shap_failed = True

        # Build issues list
        issues = []
        for i, feat in enumerate(feature_names):
            val = input_data[0][i]
            sev = get_severity(feat, val)
            if sev in ["MEDIUM", "HIGH"]:
                issues.append({
                    "feature":        feat,
                    "value":          val,
                    "severity":       sev,
                    "recommendation": get_recommendation(feat)
                })

        # If no individual threshold crossed, pick the worst parameter
        if not issues:
            worst = max(param_vals, key=lambda f: param_vals[f] / THRESHOLDS[f][1])
            issues.append({
                "feature":        worst,
                "value":          param_vals[worst],
                "severity":       "MEDIUM",
                "recommendation": get_recommendation(worst)
            })

        # Pick primary cause using severity + SHAP
        primary = max(issues, key=lambda x: (
            x["severity"] == "HIGH",
            abs(shap_vals[feature_names.index(x["feature"])]) if x["feature"] in feature_names else 0
        ))

        # Summary metrics
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("SEVERITY LEVEL", primary["severity"], "🔴")
        with col2:
            st.metric("PRIMARY CAUSE", primary["feature"])
        with col3:
            st.metric("VALUE", f"{primary['value']:.1f}")

        # Log all faults
        for issue in issues:
            log_fault(issue["feature"], issue["value"], issue["severity"])

        # Detected issues list
        st.markdown("### 🔍 All Detected Issues")
        for issue in issues:
            emoji = "🔴" if issue["severity"] == "HIGH" else "🟠"
            limit = THRESHOLDS.get(issue["feature"], (0, 0))[1]
            st.markdown(f"""
**{emoji} {issue['feature']}** — **{issue['severity']}**
**Value:** `{issue['value']:.1f}` &nbsp;|&nbsp; **Safe Limit:** `{limit:.0f}`
**Action:** {issue['recommendation']}
""")

        st.error("**Immediate Action Required:** Address the above issues to prevent hardware damage.")

        # SHAP chart
        st.markdown("### 📊 Explainability (SHAP)")
        if shap_failed:
            st.warning("SHAP explainability unavailable for this prediction.")
        else:
            try:
                exp = shap.Explanation(
                    values=shap_vals,
                    base_values=0,
                    data=scaled_input[0],
                    feature_names=feature_names
                )
                plt.figure(figsize=(10, 5))
                shap.plots.bar(exp, show=False)
                plt.tight_layout()
                st.pyplot(plt, use_container_width=True)
                plt.clf()
            except Exception:
                st.warning("Could not render SHAP chart.")

        st.markdown('</div>', unsafe_allow_html=True)

    # ── SYSTEM NORMAL ─────────────────────────────────────────────
    else:
        st.success("✅ SYSTEM IS OPERATING NORMALLY — All parameters within safe range.", icon="✅")
        st.info("No action required. Continue monitoring the system.")