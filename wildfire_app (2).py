import streamlit as st
import pandas as pd
import numpy as np

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="WildFireOS — Prediction & Response",
    page_icon="🔥",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Share+Tech+Mono&family=Rajdhani:wght@400;500;600;700&family=Exo+2:wght@300;400;600;800&display=swap');

/* ── Root tokens ── */
:root {
    --bg-deep:    #080c10;
    --bg-panel:   #0d1520;
    --bg-card:    #111c2a;
    --border:     #1e3a5f;
    --border-hi:  #2a5298;
    --text-pri:   #d0e8ff;
    --text-sec:   #6b9cc7;
    --text-dim:   #3a5f80;
    --amber:      #ff9f1c;
    --red:        #ff3c3c;
    --green:      #00e5a0;
    --cyan:       #00c8ff;
    --mono:       'Share Tech Mono', monospace;
    --head:       'Exo 2', sans-serif;
    --body:       'Rajdhani', sans-serif;
}

/* ── Global ── */
html, body, [class*="css"] {
    background-color: var(--bg-deep) !important;
    color: var(--text-pri) !important;
    font-family: var(--body) !important;
    letter-spacing: 0.02em;
}

/* ── Sidebar ── */
[data-testid="stSidebar"] {
    background: var(--bg-panel) !important;
    border-right: 1px solid var(--border) !important;
}
[data-testid="stSidebar"] * { color: var(--text-pri) !important; }

/* ── Sliders ── */
[data-testid="stSlider"] > div > div > div { background: var(--border-hi) !important; }

/* ── Metric cards ── */
[data-testid="stMetric"] {
    background: var(--bg-card) !important;
    border: 1px solid var(--border) !important;
    border-radius: 8px !important;
    padding: 16px 20px !important;
}
[data-testid="stMetricLabel"] { color: var(--text-sec) !important; font-family: var(--mono) !important; font-size: 0.72rem !important; }
[data-testid="stMetricValue"] { color: var(--cyan) !important; font-family: var(--head) !important; font-weight: 800 !important; }

/* ── DataFrame ── */
[data-testid="stDataFrame"] { border: 1px solid var(--border) !important; border-radius: 8px !important; }

/* ── Section headings ── */
h1 { font-family: var(--head) !important; font-weight: 800 !important; color: var(--cyan) !important; letter-spacing: 0.06em !important; }
h2, h3 { font-family: var(--head) !important; font-weight: 600 !important; color: var(--text-pri) !important; letter-spacing: 0.04em !important; }

/* ── Divider ── */
hr { border-color: var(--border) !important; }

/* ── Scrollbar ── */
::-webkit-scrollbar { width: 6px; }
::-webkit-scrollbar-track { background: var(--bg-panel); }
::-webkit-scrollbar-thumb { background: var(--border-hi); border-radius: 3px; }
</style>
""", unsafe_allow_html=True)

# ── Helper functions ──────────────────────────────────────────────────────────

def predict_risk(wind_speed: float, temperature: float, humidity: float) -> str:
    """Rule-based risk classifier."""
    score = 0
    # Wind score
    if wind_speed >= 35:   score += 3
    elif wind_speed >= 20: score += 2
    else:                  score += 1
    # Temp score
    if temperature >= 42:  score += 3
    elif temperature >= 33: score += 2
    else:                  score += 1
    # Humidity score (inverted – low humidity = high risk)
    if humidity <= 20:     score += 3
    elif humidity <= 40:   score += 2
    else:                  score += 1

    if score >= 7:   return "High Risk"
    elif score >= 5: return "Medium Risk"
    else:            return "Low Risk"


def allocate_resources(risk: str) -> dict:
    """Return recommended resources based on risk level."""
    table = {
        "High Risk":   {"Fire Trucks": 3, "Air Tankers": 2, "Ground Crews": 4, "Helicopters": 2},
        "Medium Risk": {"Fire Trucks": 2, "Air Tankers": 1, "Ground Crews": 2, "Helicopters": 1},
        "Low Risk":    {"Fire Trucks": 1, "Air Tankers": 0, "Ground Crews": 1, "Helicopters": 0},
    }
    return table[risk]


RISK_COLOR  = {"High Risk": "#ff3c3c", "Medium Risk": "#ff9f1c", "Low Risk": "#00e5a0"}
RISK_ICON   = {"High Risk": "🔴", "Medium Risk": "🟠", "Low Risk": "🟢"}
RISK_BADGE  = {
    "High Risk":   "background:#3a0a0a;border:1px solid #ff3c3c;color:#ff3c3c",
    "Medium Risk": "background:#2e1a00;border:1px solid #ff9f1c;color:#ff9f1c",
    "Low Risk":    "background:#001f14;border:1px solid #00e5a0;color:#00e5a0",
}

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style='text-align:center;padding:10px 0 20px'>
        <div style='font-family:"Exo 2",sans-serif;font-size:1.5rem;font-weight:800;
                    color:#00c8ff;letter-spacing:0.1em'>🔥 WildFireOS</div>
        <div style='font-family:"Share Tech Mono",monospace;font-size:0.65rem;
                    color:#3a5f80;letter-spacing:0.15em;margin-top:4px'>
            EMERGENCY MONITORING SYSTEM v2.4
        </div>
    </div>
    <hr style='border-color:#1e3a5f;margin-bottom:20px'>
    """, unsafe_allow_html=True)

    st.markdown("### 🛰 Environmental Inputs")
    wind_speed  = st.slider("💨 Wind Speed (km/h)",   0,  50, 25, step=1)
    temperature = st.slider("🌡 Temperature (°C)",    20,  50, 35, step=1)
    humidity    = st.slider("💧 Humidity (%)",         0, 100, 30, step=1)

    st.markdown("<hr style='border-color:#1e3a5f'>", unsafe_allow_html=True)
    st.markdown("""
    <div style='font-family:"Share Tech Mono",monospace;font-size:0.62rem;color:#3a5f80;
                line-height:1.8;padding:10px 0'>
        LAT : 34.0522° N<br>
        LON : 118.2437° W<br>
        ZONE: SECTOR-7 ALPHA<br>
        FEED: LIVE NOAA + MODIS
    </div>
    """, unsafe_allow_html=True)

# ── Compute predictions ───────────────────────────────────────────────────────
risk      = predict_risk(wind_speed, temperature, humidity)
resources = allocate_resources(risk)
r_color   = RISK_COLOR[risk]
r_badge   = RISK_BADGE[risk]
r_icon    = RISK_ICON[risk]

# ── Dashboard header ──────────────────────────────────────────────────────────
st.markdown(f"""
<div style='display:flex;align-items:center;justify-content:space-between;
            padding:18px 24px;background:#0d1520;border:1px solid #1e3a5f;
            border-radius:10px;margin-bottom:24px'>
    <div>
        <div style='font-family:"Exo 2",sans-serif;font-size:1.9rem;font-weight:800;
                    color:#00c8ff;letter-spacing:0.08em'>🔥 WILDFIRE RESPONSE DASHBOARD</div>
        <div style='font-family:"Share Tech Mono",monospace;font-size:0.68rem;
                    color:#3a5f80;margin-top:4px'>
            AGENTIC AI · REAL-TIME MONITORING · RESOURCE ORCHESTRATION
        </div>
    </div>
    <div style='text-align:right'>
        <div style='font-family:"Share Tech Mono",monospace;font-size:0.68rem;color:#3a5f80'>SYSTEM STATUS</div>
        <div style='font-family:"Exo 2",sans-serif;font-weight:700;color:#00e5a0;font-size:1rem'>● OPERATIONAL</div>
    </div>
</div>
""", unsafe_allow_html=True)

# ── Risk alert banner ─────────────────────────────────────────────────────────
st.markdown(f"""
<div style='padding:20px 28px;{r_badge};border-radius:10px;margin-bottom:24px;
            display:flex;align-items:center;gap:16px'>
    <div style='font-size:2.4rem'>{r_icon}</div>
    <div>
        <div style='font-family:"Exo 2",sans-serif;font-size:0.72rem;
                    letter-spacing:0.15em;opacity:0.7;margin-bottom:4px'>PREDICTED FIRE RISK LEVEL</div>
        <div style='font-family:"Exo 2",sans-serif;font-size:2rem;
                    font-weight:800;letter-spacing:0.06em'>{risk.upper()}</div>
    </div>
</div>
""", unsafe_allow_html=True)

# ── Environmental metrics ─────────────────────────────────────────────────────
st.markdown("#### 📡 Environmental Conditions")
c1, c2, c3 = st.columns(3)
c1.metric("💨 Wind Speed",  f"{wind_speed} km/h")
c2.metric("🌡 Temperature", f"{temperature} °C")
c3.metric("💧 Humidity",    f"{humidity} %")

st.markdown("<br>", unsafe_allow_html=True)

# ── Resource allocation ───────────────────────────────────────────────────────
st.markdown("#### 🚒 Recommended Resource Deployment")

res_cols = st.columns(4)
icons    = ["🚒", "✈️", "👷", "🚁"]
for col, (label, val), icon in zip(res_cols, resources.items(), icons):
    col.markdown(f"""
    <div style='background:#0d1520;border:1px solid #1e3a5f;border-radius:8px;
                padding:18px;text-align:center'>
        <div style='font-size:1.8rem'>{icon}</div>
        <div style='font-family:"Share Tech Mono",monospace;font-size:1.8rem;
                    font-weight:700;color:{r_color}'>{val}</div>
        <div style='font-family:"Rajdhani",sans-serif;font-size:0.78rem;
                    color:#6b9cc7;letter-spacing:0.05em;margin-top:4px'>{label.upper()}</div>
    </div>
    """, unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# ── Data table + map side by side ─────────────────────────────────────────────
left, right = st.columns([1, 1], gap="large")

with left:
    st.markdown("#### 📋 Input & Prediction Summary")
    df = pd.DataFrame({
        "Parameter":   ["Wind Speed", "Temperature", "Humidity", "Predicted Risk",
                        "Fire Trucks", "Air Tankers", "Ground Crews", "Helicopters"],
        "Value":       [f"{wind_speed} km/h", f"{temperature} °C", f"{humidity} %", risk,
                        resources["Fire Trucks"], resources["Air Tankers"],
                        resources["Ground Crews"], resources["Helicopters"]],
        "Status":      ["Measured", "Measured", "Measured", risk,
                        "Dispatched", "Dispatched", "Dispatched", "Dispatched"],
    })
    st.dataframe(df, use_container_width=True, hide_index=True)

with right:
    st.markdown("#### 🗺 Incident Location — Sector 7A")
    # Simulated fire hotspot near Los Angeles wilderness
    fire_map_df = pd.DataFrame({
        "lat": [34.2020 + np.random.uniform(-0.03, 0.03) for _ in range(8)],
        "lon": [-118.1500 + np.random.uniform(-0.05, 0.05) for _ in range(8)],
    })
    st.map(fire_map_df, zoom=10, use_container_width=True)

st.markdown("<br>", unsafe_allow_html=True)

# ── Agentic AI workflow ───────────────────────────────────────────────────────
st.markdown("#### 🤖 Agentic AI Workflow")

agents = [
    {
        "icon": "🛰",
        "name": "Scout Agent",
        "role": "DATA COLLECTION",
        "desc": "Continuously ingests satellite imagery, weather feeds (NOAA/MODIS), IoT sensor grids, and historical fire datasets to build a real-time environmental state.",
        "status": "ACTIVE",
        "color": "#00c8ff",
    },
    {
        "icon": "🧠",
        "name": "Prediction Agent",
        "role": "RISK ANALYSIS",
        "desc": "Runs multi-factor ML models on collected data — wind, temperature, humidity, terrain — to classify wildfire spread probability and generate threat vectors.",
        "status": "RUNNING",
        "color": "#ff9f1c",
    },
    {
        "icon": "♟",
        "name": "Strategist Agent",
        "role": "DECISION MAKING",
        "desc": "Evaluates risk classifications against geographic constraints, population density, and asset availability to determine optimal containment strategy.",
        "status": "STANDBY",
        "color": "#b47eff",
    },
    {
        "icon": "📦",
        "name": "Logistics Agent",
        "role": "RESOURCE ALLOCATION",
        "desc": "Executes deployment orders — dispatching trucks, air tankers, and crews — while monitoring asset status and dynamically reallocating as conditions evolve.",
        "status": "DEPLOYED",
        "color": "#00e5a0",
    },
]

a_cols = st.columns(4)
for col, agent in zip(a_cols, agents):
    with col:
        st.markdown(f"""
        <div style='background:#0d1520;border:1px solid #1e3a5f;border-radius:10px;
                    padding:20px;height:100%'>
            <div style='display:flex;align-items:center;justify-content:space-between;
                        margin-bottom:12px'>
                <span style='font-size:1.6rem'>{agent["icon"]}</span>
                <span style='font-family:"Share Tech Mono",monospace;font-size:0.6rem;
                             padding:3px 8px;border-radius:4px;
                             background:{agent["color"]}22;color:{agent["color"]};
                             border:1px solid {agent["color"]}55'>{agent["status"]}</span>
            </div>
            <div style='font-family:"Exo 2",sans-serif;font-weight:700;
                        font-size:1rem;color:{agent["color"]};margin-bottom:2px'>
                {agent["name"]}
            </div>
            <div style='font-family:"Share Tech Mono",monospace;font-size:0.58rem;
                        color:#3a5f80;letter-spacing:0.1em;margin-bottom:10px'>
                {agent["role"]}
            </div>
            <div style='font-family:"Rajdhani",sans-serif;font-size:0.82rem;
                        color:#6b9cc7;line-height:1.55'>
                {agent["desc"]}
            </div>
        </div>
        """, unsafe_allow_html=True)

# ── Footer ────────────────────────────────────────────────────────────────────
st.markdown("<br>", unsafe_allow_html=True)
st.markdown("""
<div style='text-align:center;font-family:"Share Tech Mono",monospace;
            font-size:0.6rem;color:#1e3a5f;padding:16px 0'>
    WildFireOS · AGENTIC EMERGENCY RESPONSE PLATFORM ·
    DATA: NOAA / NASA-MODIS / COPERNICUS · ALL RIGHTS RESERVED
</div>
""", unsafe_allow_html=True)
