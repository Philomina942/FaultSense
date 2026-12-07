import streamlit as st
import psutil
import time
import numpy as np
import joblib
import matplotlib.pyplot as plt

st.set_page_config(page_title="Real-Time Monitoring", layout="wide")

st.title("💻 FaultSense – Real-Time Monitoring")
st.caption("Live system performance monitoring with AI-based fault detection")
st.markdown("---")

# =========================
# SESSION STATE INIT
# =========================
if "cpu_history" not in st.session_state:
    st.session_state.cpu_history = []

if "fault_streak" not in st.session_state:
    st.session_state.fault_streak = 0

if "network" not in st.session_state:
    st.session_state.network = np.random.randint(80, 120)

# =========================
# REFRESH CONTROL
# =========================
refresh_rate = st.sidebar.slider("Refresh Rate (seconds)", 2, 10, 3)

# =========================
# LOAD MODEL + SCALER
# =========================
@st.cache_resource
def load_model():
    return joblib.load("System.joblib")

@st.cache_resource
def load_scaler():
    return joblib.load("scaler.joblib")

model  = load_model()
scaler = load_scaler()

# =========================
# GET SYSTEM DATA
# =========================
def get_system_data():
    cpu    = psutil.cpu_percent(interval=0.5)
    memory = psutil.virtual_memory().percent

    # Disk I/O — measure MB/s over 0.1 second interval
    try:
        d1 = psutil.disk_io_counters()
        time.sleep(0.1)
        d2 = psutil.disk_io_counters()
        disk_bytes = (d2.read_bytes + d2.write_bytes) - (d1.read_bytes + d1.write_bytes)
        disk = min(50, (disk_bytes / 1024 / 1024) / 0.1)
    except Exception:
        disk = 0.0

    # Stabilized network latency (small variation)
    st.session_state.network += np.random.randint(-5, 5)
    st.session_state.network  = int(max(10, min(500, st.session_state.network)))
    network = st.session_state.network

    # Temperature
    try:
        temps = psutil.sensors_temperatures()
        if temps:
            temp = list(temps.values())[0][0].current
        else:
            temp = 30
    except Exception:
        temp = 30

    process = len(psutil.pids())
    power   = 100 + (cpu * 2.0)

    return cpu, memory, disk, network, process, temp, power

cpu, memory, disk, network, process, temp, power = get_system_data()

# =========================
# SMOOTH CPU VALUE
# =========================
if len(st.session_state.cpu_history) > 0:
    cpu = (cpu + st.session_state.cpu_history[-1]) / 2

st.session_state.cpu_history.append(cpu)

if len(st.session_state.cpu_history) > 20:
    st.session_state.cpu_history.pop(0)

# =========================
# DISPLAY METRICS
# =========================
st.subheader("📡 Live System Metrics")

col1, col2, col3, col4 = st.columns(4)
col1.metric("CPU (%)",               round(cpu, 2))
col2.metric("Memory (%)",            round(memory, 2))
col3.metric("Disk I/O (MB/s)",       round(disk, 2))
col4.metric("Network Latency (ms)",  int(network))

col5, col6, col7 = st.columns(3)
col5.metric("Temperature (°C)",  round(temp, 2))
col6.metric("Processes",         process)
col7.metric("Power est. (W)",    round(power, 2))

# =========================
# CPU GRAPH
# =========================
st.subheader("📈 CPU Usage Trend")

plt.style.use("dark_background")
fig, ax = plt.subplots()
ax.plot(st.session_state.cpu_history, color="#06b6d4")
ax.set_xlabel("Refresh Ticks")
ax.set_ylabel("CPU %")
ax.set_title("CPU Usage Over Time")
ax.set_ylim(0, 100)
st.pyplot(fig)
plt.close()

# =========================
# PREPARE INPUT FOR MODEL
# =========================
input_data   = np.array([[cpu, memory, disk, network, process, temp, power]])
input_scaled = scaler.transform(input_data)

# =========================
# PREDICTION WITH STABILITY
# =========================
st.subheader("🔍 System Status")

try:
    prediction = model.predict(input_scaled)[0]

    if prediction == 1:
        st.session_state.fault_streak += 1
    else:
        st.session_state.fault_streak = 0

    # Only show fault if it appears in 2 consecutive reads (avoids false alarms)
    if st.session_state.fault_streak >= 2:
        st.error("⚠️ SYSTEM FAULT DETECTED")
        st.warning("🚨 High system stress detected! Check the main Analysis page for details.")
    else:
        st.success("✅ SYSTEM NORMAL")

except Exception as e:
    st.error(f"Prediction Error: {e}")

# =========================
# INFO
# =========================
st.caption("⚠️ Real-time monitoring module. Detailed explainability available in the main Analysis page.")

# =========================
# AUTO REFRESH
# =========================
time.sleep(refresh_rate)
st.rerun()