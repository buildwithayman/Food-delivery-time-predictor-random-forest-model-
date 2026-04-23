import streamlit as st
import joblib
import numpy as np
import pandas as pd
import time

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="🚀 Delivery Time Predictor",
    page_icon="🛵",
    layout="centered",
)

# ── Chamkela (sparkling / glitter) CSS + animations ───────────────────────────
st.markdown("""
<style>
/* ---- Google Font ---- */
@import url('https://fonts.googleapis.com/css2?family=Poppins:wght@400;600;700;900&display=swap');

/* ---- Base ---- */
html, body, [class*="css"] {
    font-family: 'Poppins', sans-serif;
}

/* ---- Animated gradient background ---- */
.stApp {
    background: linear-gradient(135deg, #0f0c29, #302b63, #24243e);
    background-size: 400% 400%;
    animation: bgShift 8s ease infinite;
}
@keyframes bgShift {
    0%   { background-position: 0% 50%; }
    50%  { background-position: 100% 50%; }
    100% { background-position: 0% 50%; }
}

/* ---- Floating sparkle particles ---- */
.sparkle-container {
    position: fixed;
    top: 0; left: 0;
    width: 100%; height: 100%;
    pointer-events: none;
    z-index: 0;
    overflow: hidden;
}
.spark {
    position: absolute;
    border-radius: 50%;
    animation: floatUp linear infinite;
    opacity: 0;
}
@keyframes floatUp {
    0%   { transform: translateY(100vh) scale(0); opacity: 0; }
    10%  { opacity: 1; }
    90%  { opacity: 0.8; }
    100% { transform: translateY(-10vh) scale(1.2); opacity: 0; }
}

/* ---- Hero title ---- */
.hero-title {
    text-align: center;
    font-size: 2.8rem;
    font-weight: 900;
    background: linear-gradient(90deg, #f7971e, #ffd200, #f7971e, #ff6a00);
    background-size: 300% auto;
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    animation: shimmer 3s linear infinite;
    margin-bottom: 0;
}
@keyframes shimmer {
    0%   { background-position: 0% center; }
    100% { background-position: 300% center; }
}
.hero-sub {
    text-align: center;
    color: #c9d1d9;
    font-size: 1rem;
    margin-top: 0.2rem;
    margin-bottom: 1.5rem;
}

/* ---- Glowing card wrapper ---- */
.glass-card {
    background: rgba(255,255,255,0.07);
    border: 1px solid rgba(255,255,255,0.15);
    border-radius: 20px;
    padding: 2rem 2.5rem;
    box-shadow: 0 0 30px rgba(255, 210, 0, 0.12),
                0 0 60px rgba(247, 151, 30, 0.08);
    backdrop-filter: blur(12px);
    margin-bottom: 1.5rem;
}

/* ---- Section headers ---- */
.section-header {
    color: #ffd200;
    font-size: 1.1rem;
    font-weight: 700;
    letter-spacing: 0.05em;
    border-left: 4px solid #f7971e;
    padding-left: 0.7rem;
    margin-bottom: 1rem;
}

/* ---- Streamlit widget labels ---- */
label, .stSlider label, .stSelectbox label, .stRadio label {
    color: #e6edf3 !important;
    font-weight: 600 !important;
}

/* ---- Predict button ---- */
div.stButton > button {
    background: linear-gradient(90deg, #f7971e, #ffd200, #f7971e);
    background-size: 200% auto;
    color: #1a1a2e;
    font-weight: 800;
    font-size: 1.1rem;
    border: none;
    border-radius: 50px;
    padding: 0.75rem 2.5rem;
    width: 100%;
    cursor: pointer;
    box-shadow: 0 0 20px rgba(255, 210, 0, 0.5);
    animation: btnShimmer 2s linear infinite;
    transition: transform 0.2s;
}
div.stButton > button:hover {
    transform: scale(1.04);
    box-shadow: 0 0 35px rgba(255, 210, 0, 0.8);
}
@keyframes btnShimmer {
    0%   { background-position: 0% center; }
    100% { background-position: 200% center; }
}

/* ---- Result box ---- */
.result-box {
    background: linear-gradient(135deg, #1a1a2e, #16213e);
    border: 2px solid #ffd200;
    border-radius: 16px;
    padding: 1.5rem;
    text-align: center;
    box-shadow: 0 0 40px rgba(255, 210, 0, 0.35),
                inset 0 0 20px rgba(255, 210, 0, 0.05);
    animation: pulse 2s ease-in-out infinite;
}
@keyframes pulse {
    0%, 100% { box-shadow: 0 0 30px rgba(255,210,0,0.3), inset 0 0 15px rgba(255,210,0,0.03); }
    50%       { box-shadow: 0 0 55px rgba(255,210,0,0.6), inset 0 0 25px rgba(255,210,0,0.08); }
}
.result-label {
    color: #c9d1d9;
    font-size: 1rem;
    margin-bottom: 0.3rem;
}
.result-value {
    font-size: 3.5rem;
    font-weight: 900;
    background: linear-gradient(90deg, #f7971e, #ffd200);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    line-height: 1.1;
}
.result-unit {
    color: #8b949e;
    font-size: 1rem;
    margin-top: 0.2rem;
}

/* ---- Feature importance bar ---- */
.fi-row {
    display: flex;
    align-items: center;
    margin-bottom: 0.5rem;
}
.fi-label {
    color: #e6edf3;
    width: 180px;
    font-size: 0.85rem;
    flex-shrink: 0;
}
.fi-bar-bg {
    flex: 1;
    background: rgba(255,255,255,0.08);
    border-radius: 99px;
    height: 10px;
    overflow: hidden;
}
.fi-bar-fill {
    height: 100%;
    border-radius: 99px;
    background: linear-gradient(90deg, #f7971e, #ffd200);
}
.fi-pct {
    color: #ffd200;
    font-size: 0.78rem;
    width: 50px;
    text-align: right;
    flex-shrink: 0;
}

/* ---- Divider ---- */
hr { border-color: rgba(255,255,255,0.1); }

/* ---- Slider track accent ---- */
.stSlider .st-bv { background: #ffd200 !important; }
.stSlider .st-bu { background: rgba(255,210,0,0.25) !important; }

/* ---- Style the main form area block ---- */
section.main > div.block-container {
    background: rgba(255,255,255,0.04);
    border: 1px solid rgba(255,255,255,0.1);
    border-radius: 20px;
    padding: 2rem 2.5rem !important;
    box-shadow: 0 0 30px rgba(255,210,0,0.08);
    backdrop-filter: blur(12px);
}
</style>

<!-- Floating sparkle particles -->
<div class="sparkle-container" id="sparks"></div>
<script>
(function(){
    const colors = ['#ffd200','#f7971e','#ff6a00','#ffffff','#ffe066','#ffb347'];
    const container = document.getElementById('sparks');
    for(let i = 0; i < 55; i++){
        const s = document.createElement('div');
        s.className = 'spark';
        const size = Math.random()*6 + 2;
        s.style.cssText = [
            'width:'+size+'px',
            'height:'+size+'px',
            'left:'+(Math.random()*100)+'%',
            'background:'+colors[Math.floor(Math.random()*colors.length)],
            'animation-duration:'+(Math.random()*10+6)+'s',
            'animation-delay:'+(Math.random()*10)+'s',
            'box-shadow: 0 0 '+(size*2)+'px '+colors[Math.floor(Math.random()*colors.length)]
        ].join(';');
        container.appendChild(s);
    }
})();
</script>
""", unsafe_allow_html=True)


# ── Load model ────────────────────────────────────────────────────────────────
@st.cache_resource
def load_model():
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return joblib.load("rf_model.pkl")

model = load_model()

FEATURE_COLS = [
    'Distance_km', 'Preparation_Time_min', 'Courier_Experience_yrs',
    'Weather_Clear', 'Weather_Foggy', 'Weather_Rainy', 'Weather_Snowy', 'Weather_Windy',
    'Traffic_Level_High', 'Traffic_Level_Low', 'Traffic_Level_Medium',
    'Time_of_Day_Afternoon', 'Time_of_Day_Evening', 'Time_of_Day_Morning', 'Time_of_Day_Night',
    'Vehicle_Type_Bike', 'Vehicle_Type_Car', 'Vehicle_Type_Scooter',
]
# The model has 21 features; 3 are the "mode" dummy columns that are always 0
ALL_COLS = list(model.feature_names_in_)

# ── Hero ──────────────────────────────────────────────────────────────────────
st.markdown('<div class="hero-title">🛵 Delivery Time Predictor</div>', unsafe_allow_html=True)
st.markdown('<div class="hero-sub">AI-Powered · Random Forest · Real-Time Estimation</div>', unsafe_allow_html=True)
st.markdown("---")

# ── Input form ────────────────────────────────────────────────────────────────
st.markdown('<div class="section-header">📦 Order & Route Details</div>', unsafe_allow_html=True)

col1, col2 = st.columns(2)
with col1:
    distance    = st.slider("📍 Distance (km)", 1.0, 50.0, 10.0, 0.5)
    prep_time   = st.slider("🍳 Preparation Time (min)", 1, 60, 15)
with col2:
    experience  = st.slider("👨‍💼 Courier Experience (yrs)", 0.0, 10.0, 3.0, 0.5)
    vehicle     = st.selectbox("🚗 Vehicle Type", ["Bike", "Scooter", "Car"])

st.markdown('<div class="section-header" style="margin-top:1rem">🌦️ Conditions</div>', unsafe_allow_html=True)
col3, col4, col5 = st.columns(3)
with col3:
    weather     = st.selectbox("Weather", ["Clear", "Windy", "Foggy", "Rainy", "Snowy"])
with col4:
    traffic     = st.selectbox("Traffic Level", ["Low", "Medium", "High"])
with col5:
    time_of_day = st.selectbox("Time of Day", ["Morning", "Afternoon", "Evening", "Night"])


# ── Predict ───────────────────────────────────────────────────────────────────
if st.button("⚡ Predict Delivery Time"):
    with st.spinner("🔮 Calculating..."):
        time.sleep(0.6)   # tiny dramatic pause for effect

    # Build input row — all 21 columns, default 0
    row = {c: 0 for c in ALL_COLS}
    row['Distance_km']            = distance
    row['Preparation_Time_min']   = prep_time
    row['Courier_Experience_yrs'] = experience
    row[f'Weather_{weather}']             = 1
    row[f'Traffic_Level_{traffic}']       = 1
    row[f'Time_of_Day_{time_of_day}']     = 1
    row[f'Vehicle_Type_{vehicle}']        = 1

    X = pd.DataFrame([row])[ALL_COLS]
    pred = model.predict(X)[0]

    st.markdown(f"""
    <div class="result-box">
        <div class="result-label">⏱️ Estimated Delivery Time</div>
        <div class="result-value">{pred:.1f}</div>
        <div class="result-unit">minutes</div>
    </div>
    """, unsafe_allow_html=True)

    # ── Contextual insight ────────────────────────────────────────────────────
    st.markdown("<br>", unsafe_allow_html=True)
    if pred < 25:
        emoji, msg = "🟢", "Express delivery — order is on its way fast!"
    elif pred < 45:
        emoji, msg = "🟡", "Standard delivery — estimated on time."
    else:
        emoji, msg = "🔴", "Delayed delivery — heavy traffic or long distance."
    st.info(f"{emoji}  {msg}")

st.markdown("---")

# ── Feature Importance ────────────────────────────────────────────────────────
st.markdown('<div class="section-header">📊 What Drives Delivery Time?</div>', unsafe_allow_html=True)

importance_map = {
    'Distance (km)':          model.feature_importances_[ALL_COLS.index('Distance_km')],
    'Prep Time (min)':        model.feature_importances_[ALL_COLS.index('Preparation_Time_min')],
    'Courier Experience':     model.feature_importances_[ALL_COLS.index('Courier_Experience_yrs')],
    'Traffic: High':          model.feature_importances_[ALL_COLS.index('Traffic_Level_High')],
    'Traffic: Medium':        model.feature_importances_[ALL_COLS.index('Traffic_Level_Medium')],
    'Weather: Rainy':         model.feature_importances_[ALL_COLS.index('Weather_Rainy')],
    'Weather: Snowy':         model.feature_importances_[ALL_COLS.index('Weather_Snowy')],
    'Time: Evening':          model.feature_importances_[ALL_COLS.index('Time_of_Day_Evening')],
    'Vehicle: Car':           model.feature_importances_[ALL_COLS.index('Vehicle_Type_Car')],
}
sorted_fi = sorted(importance_map.items(), key=lambda x: x[1], reverse=True)
max_fi = sorted_fi[0][1]

bars_html = ""
for label, val in sorted_fi:
    pct  = val / max_fi * 100
    bars_html += f"""
    <div class="fi-row">
        <div class="fi-label">{label}</div>
        <div class="fi-bar-bg"><div class="fi-bar-fill" style="width:{pct:.1f}%"></div></div>
        <div class="fi-pct">{val*100:.1f}%</div>
    </div>"""

st.markdown(f'<div class="glass-card">{bars_html}</div>', unsafe_allow_html=True)

# ── Footer ────────────────────────────────────────────────────────────────────
st.markdown("""
<div style="text-align:center;color:#8b949e;font-size:0.8rem;margin-top:1rem;">
    Powered by 🌲 RandomForestRegressor (200 trees) &nbsp;|&nbsp; scikit-learn
</div>
""", unsafe_allow_html=True)
