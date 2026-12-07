import streamlit as st
import pandas as pd
import os
import datetime

from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet

st.set_page_config(page_title="FaultSense Detection", layout="wide")

st.title("🚨 FaultSense - Real-time Fault Alerts")

# PDF Generation
def generate_pdf(data):
    file_path = "fault_report.pdf"
    doc = SimpleDocTemplate(file_path)
    styles = getSampleStyleSheet()
    elements = []

    elements.append(Paragraph("System Fault Detection Report", styles['Title']))
    elements.append(Spacer(1, 12))
    elements.append(Paragraph(f"Generated on: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", styles['Normal']))
    elements.append(Spacer(1, 20))

    table_data = [["SI No.", "Time", "Feature", "Value", "Severity"]]
    for i, row in enumerate(data, 1):
        table_data.append([
            str(i),
            str(row.get("time", "")),
            row.get("feature", ""),
            str(row.get("value", "")),
            row.get("severity", "")
        ])

    table = Table(table_data, colWidths=[50, 140, 160, 80, 80])
    table.setStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.grey),
        ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
        ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
        ('GRID', (0, 0), (-1, -1), 1, colors.black),
    ])
    elements.append(table)
    doc.build(elements)
    return file_path


# =========================
# HELPER: Add clean SI No. to a DataFrame for display
# Always call this right before st.dataframe(), never store SI No. in CSV
# =========================
def add_si_no(df):
    """Returns a copy of df with a clean SI No. column starting from 1."""
    display_df = df.reset_index(drop=True).copy()
    display_df.insert(0, "SI No.", range(1, len(display_df) + 1))
    return display_df


# =========================
# LOAD DATA
# CSV stores only: time, feature, value, severity (NO SI No.)
# =========================
history_file = "fault_history.csv"

if os.path.exists(history_file):
    try:
        df = pd.read_csv(history_file)
        # Drop any accidentally stored SI No. columns
        df = df.loc[:, ~df.columns.str.contains('SI No', case=False)]

        if 'time' in df.columns:
            df['time'] = pd.to_datetime(df['time'], errors='coerce')

        # Ensure correct column order (no SI No. yet)
        raw_cols = ['time', 'feature', 'value', 'severity']
        df = df[[c for c in raw_cols if c in df.columns]]
        df = df.reset_index(drop=True)

    except Exception:
        df = pd.DataFrame(columns=['time', 'feature', 'value', 'severity'])
else:
    df = pd.DataFrame(columns=['time', 'feature', 'value', 'severity'])

# Today's faults (filtered, no SI No. yet)
today = datetime.date.today()
if not df.empty and 'time' in df.columns:
    df_today = df[df['time'].dt.date == today].reset_index(drop=True).copy()
else:
    df_today = pd.DataFrame(columns=['time', 'feature', 'value', 'severity'])


# =========================
# LIVE ALERTS
# =========================
st.subheader("🚨 LIVE FAULT ALERTS")

if df_today.empty:
    st.success("✅ No active faults detected today. System is running normally.")
else:
    st.error(f"⚠️ **{len(df_today)} fault(s)** detected today!")

    high_faults = df_today[df_today["severity"] == "HIGH"]
    if not high_faults.empty:
        st.markdown("### 🔴 CRITICAL FAULTS")
        for _, fault in high_faults.iterrows():
            st.markdown(f"**🔴 {fault['feature']}** — **{fault['severity']}** | Value: `{fault['value']}` | Time: {fault['time'].strftime('%H:%M:%S')}")

    medium_faults = df_today[df_today["severity"] == "MEDIUM"]
    if not medium_faults.empty:
        st.markdown("### 🟠 MEDIUM FAULTS")
        for _, fault in medium_faults.iterrows():
            st.markdown(f"**🟠 {fault['feature']}** — **{fault['severity']}** | Value: `{fault['value']}` | Time: {fault['time'].strftime('%H:%M:%S')}")

if st.button("🔄 Refresh Now"):
    st.rerun()


# =========================
# TABS
# =========================
tab1, tab2 = st.tabs(["📅 Today's Faults", "📜 Full Fault History"])

with tab1:
    st.subheader(f"📅 Faults Detected Today ({today})")
    if df_today.empty:
        st.info("No faults recorded today.")
    else:
        # Sort descending, then add clean SI No., hide Streamlit's default index
        sorted_today = df_today.sort_values(by='time', ascending=False).reset_index(drop=True)
        display_today = add_si_no(sorted_today)
        st.dataframe(display_today, use_container_width=True, hide_index=True)

with tab2:
    st.subheader("📜 Full Fault History")
    if df.empty:
        st.info("No fault history available.")
    else:
        # Sort descending, then add clean SI No., hide Streamlit's default index
        sorted_all = df.sort_values(by='time', ascending=False).reset_index(drop=True)
        display_all = add_si_no(sorted_all)
        st.dataframe(display_all, use_container_width=True, hide_index=True)


# =========================
# SUMMARY
# =========================
st.subheader("📊 Summary Insights")
col1, col2, col3, col4 = st.columns(4)
with col1:
    st.metric("Total Faults", len(df))
with col2:
    st.metric("Today's Faults", len(df_today))
with col3:
    most_common = df["feature"].value_counts().idxmax() if not df.empty else "—"
    st.metric("Most Common Fault", most_common)
with col4:
    high_count = len(df[df["severity"] == "HIGH"]) if not df.empty else 0
    st.metric("High Severity Faults", high_count)


# =========================
# PDF
# =========================
if st.button("📄 Generate PDF Report"):
    if df.empty:
        st.warning("No data available.")
    else:
        # For PDF, use chronological order with clean SI No.
        sorted_for_pdf = df.sort_values(by='time', ascending=True).reset_index(drop=True)
        pdf_file = generate_pdf(sorted_for_pdf.to_dict("records"))
        with open(pdf_file, "rb") as f:
            st.download_button(
                label="⬇️ Download PDF Report",
                data=f,
                file_name=f"fault_report_{today}.pdf",
                mime="application/pdf"
            )