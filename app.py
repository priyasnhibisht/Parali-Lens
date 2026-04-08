"""
app.py — ParaliLens Streamlit Dashboard

A comprehensive dashboard for predicting crop stubble burn risk, finding
biomass buyers, and tracking collective environmental impact.
"""

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import folium
import json
from streamlit_folium import st_folium

from utils import get_data_path, get_model_path, DISTRICTS

# ── setup ───────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="ParaliLens",
    page_icon="🌾",
    layout="wide"
)

# ── Custom CSS (Glassmorphism) ──────────────────────────────────────────────
st.markdown("""
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap" rel="stylesheet">

<style>
/* ── Reset and Fonts ── */
* {
    font-family: 'Inter', sans-serif !important;
}

/* ── Global Background ── */
[data-testid="stAppViewContainer"] {
    background: radial-gradient(circle at 10% 10%, #FDFEFF 0%, #F5F7FA 100%) !important;
}

/* ── Floating Sidebar ── */
[data-testid="stSidebar"] {
    background: rgba(255, 255, 255, 0.6) !important;
    backdrop-filter: blur(20px) !important;
    border-right: 1px solid rgba(255, 255, 255, 0.3) !important;
    padding: 1rem !important;
}
[data-testid="stSidebar"] section {
    width: 260px !important;
}

/* ── Glass Cards ── */
.glass-container {
    background: rgba(255, 255, 255, 0.45) !important;
    backdrop-filter: blur(12px) !important;
    border: 1px solid rgba(255, 255, 255, 0.5) !important;
    border-radius: 28px !important;
    padding: 24px !important;
    box-shadow: 0 8px 32px 0 rgba(31, 38, 135, 0.05) !important;
    margin-bottom: 20px !important;
}

/* ── Metrics ── */
[data-testid="stMetric"] {
    background: rgba(255, 255, 255, 0.55) !important;
    backdrop-filter: blur(8px) !important;
    border: 1px solid rgba(255, 255, 255, 0.6) !important;
    border-radius: 24px !important;
    padding: 20px !important;
    box-shadow: 0 4px 15px rgba(0,0,0,0.02) !important;
}
[data-testid="stMetricLabel"] {
    color: #64748B !important;
    font-size: 0.85rem !important;
    font-weight: 600 !important;
    text-transform: uppercase !important;
    letter-spacing: 0.05em !important;
}
[data-testid="stMetricValue"] {
    color: #1E293B !important;
    font-size: 2.2rem !important;
    font-weight: 800 !important;
}

/* ── Tabs (Floating Navigation) ── */
[data-testid="stTabs"] {
    background: transparent !important;
}
[data-testid="stTabs"] [data-baseweb="tab-list"] {
    background: rgba(255, 255, 255, 0.5) !important;
    backdrop-filter: blur(12px) !important;
    border: 1px solid rgba(255, 255, 255, 0.6) !important;
    border-radius: 100px !important;
    padding: 6px 12px !important;
    margin: 0 auto 30px auto !important;
    width: max-content !important;
    display: flex !important;
    gap: 5px !important;
}
[data-testid="stTabs"] [data-baseweb="tab"] {
    border-radius: 100px !important;
    height: 42px !important;
    padding: 0 24px !important;
    background: transparent !important;
    color: #64748B !important;
    font-size: 14px !important;
    font-weight: 600 !important;
    transition: all 0.3s ease !important;
}
[data-testid="stTabs"] [aria-selected="true"] {
    background: #FFFFFF !important;
    color: #1a1a2e !important;
    box-shadow: 0 4px 12px rgba(0,0,0,0.06) !important;
}

/* ── Buttons ── */
button {
    border-radius: 16px !important;
    padding: 0.6rem 2rem !important;
    font-weight: 700 !important;
    letter-spacing: -0.01em !important;
    transition: all 0.2s cubic-bezier(0.4, 0, 0.2, 1) !important;
}
button:hover {
    transform: scale(1.02) !important;
}

/* ── Dataframes ── */
[data-testid="stDataFrame"] {
    border: none !important;
    border-radius: 20px !important;
    overflow: hidden !important;
    background: rgba(255, 255, 255, 0.6) !important;
}

/* ── Hide decorations ── */
#MainMenu, footer, [data-testid="stHeader"] { visibility: hidden; }

/* ── Large Text ── */
h1 { font-weight: 800 !important; letter-spacing: -0.03em !important; }
h2 { font-weight: 700 !important; letter-spacing: -0.02em !important; }

/* ── Sidebar Banner ── */
.sidebar-banner {
    background: linear-gradient(135deg, #FF6B6B 0%, #EE5253 100%) !important;
    color: white !important;
    padding: 16px !important;
    border-radius: 20px !important;
    text-align: center !important;
    margin: 10px 0 !important;
    box-shadow: 0 10px 20px rgba(238, 82, 83, 0.15) !important;
}
</style>
""", unsafe_allow_html=True)

# ── load resources ───────────────────────────────────────────────────────────
@st.cache_resource
def load_model():
    try:
        return joblib.load(get_model_path('burn_model.pkl'))
    except Exception as e:
        st.error(f"Error loading model: {e}")
        return None

@st.cache_resource
def load_encoder():
    try:
        return joblib.load(get_model_path('label_encoder.pkl'))
    except Exception as e:
        st.error(f"Error loading label encoder: {e}")
        return None

@st.cache_data
def load_data():
    try:
        return pd.read_csv(get_data_path('parali_master.csv'))
    except Exception as e:
        st.error(f"Error loading data: {e}")
        return None

# ── feature engineering ──────────────────────────────────────────────────────
FEATURES = [
    "temp_max_mean",
    "wind_speed_max_mean",
    "precipitation_sum_mean",
    "relative_humidity_mean",
    "rice_area_ha",
    "farm_holdings",
    "fire_per_area",
    "brightness_per_fire",
    "high_conf_ratio",
    "is_november",
    "year",
]

def make_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add same engineered features as train.py"""
    eps = 1e-6
    df = df.copy()
    
    df["is_november"]         = (df["month"] == 11).astype(int)
    df["fire_per_area"]       = df["fire_count"] / (df["rice_area_ha"] + eps)
    df["brightness_per_fire"] = df["avg_brightness"] / (df["fire_count"] + 1)
    df["high_conf_ratio"]     = df["high_confidence_count"] / (df["fire_count"] + 1)
    
    return df

# ── sidebar ──────────────────────────────────────────────────────────────────
st.sidebar.title("🌾 ParaliLens")
st.sidebar.markdown("""
<div class="sidebar-banner">
    <p style="font-size: 13px; margin: 0; font-weight: 500;">
        🌾 35M tonnes burned/year<br>
        <span style="opacity: 0.8">Help farmers find an alternative</span>
    </p>
</div>
""", unsafe_allow_html=True)
st.sidebar.caption("Predicting crop stubble burn risk across North India")
st.sidebar.markdown("---")
st.sidebar.markdown("### Filters")

state_filter = st.sidebar.multiselect(
    "Select States",
    options=["Punjab", "Haryana", "UP"],
    default=["Punjab", "Haryana", "UP"]
)

risk_filter = st.sidebar.multiselect(
    "Show Risk Levels",
    options=["HIGH", "MEDIUM", "LOW"],
    default=["HIGH", "MEDIUM", "LOW"]
)

year_slider = st.sidebar.slider(
    "Prediction Year",
    min_value=2018,
    max_value=2024,
    value=2024
)

st.sidebar.markdown("---")
st.sidebar.markdown("Built with NASA FIRMS data + XGBoost")

# ── main tabs ────────────────────────────────────────────────────────────────
tab1, tab2, tab3 = st.tabs([
    "🗺️ Burn Risk Map",
    "🤝 Find Buyers",
    "📊 Impact Counter"
])

# ── tab 1: burn risk map ─────────────────────────────────────────────────────
with tab1:
    st.markdown("""
<div style="background: rgba(255, 255, 255, 0.45); backdrop-filter: blur(12px); border-radius: 28px; padding: 40px; margin-bottom: 24px;">
    <h1 style="color: #1E293B !important; margin: 0; font-size: 42px;">🔥 Burn Risk Predictor</h1>
    <p style="color: #64748B; margin: 8px 0 0 0; font-size: 18px; font-weight: 500;">
        Advanced satellite-driven stubble monitoring for 2018–2024
    </p>
</div>
""", unsafe_allow_html=True)
    
    model = load_model()
    le    = load_encoder()
    data  = load_data()
    
    if model is None or le is None or data is None:
        st.warning("⚠️ Critical resources missing (model/data). Check your deployment.")
        st.stop()
        
    # Process for selected year
    year_data = data[data["year"] == year_slider].copy()
    
    if year_data.empty:
        st.warning(f"No data available for year {year_slider}.")
    else:
        # Group by district to get latest state for each district in that year
        # (usually month 11 or latest available)
        latest_month_idx = year_data.groupby("district")["month"].idxmax()
        display_df = year_data.loc[latest_month_idx].copy()
        
        # Apply feature engineering
        display_df = make_features(display_df)
        
        # Predict
        X = display_df[FEATURES]
        preds = model.predict(X)
        display_df["predicted_risk"] = le.inverse_transform(preds)
        
        # Sidebar filtering
        filtered_df = display_df[
            (display_df["state"].isin(state_filter)) &
            (display_df["predicted_risk"].isin(risk_filter))
        ]
        
        # Map view
        m = folium.Map(location=[28.5, 78.5], zoom_start=6, tiles="CartoDB positron")
        
        colors = {
            "HIGH":   "#E85D24",
            "MEDIUM": "#EF9F27",
            "LOW":    "#1D9E75"
        }
        
        for _, row in filtered_df.iterrows():
            d_name = row["district"]
            if d_name in DISTRICTS:
                coords = DISTRICTS[d_name]
                risk   = row["predicted_risk"]
                color  = colors.get(risk, "gray")
                
                popup_html = f"""
                <div style='font-family: sans-serif; min-width: 150px;'>
                    <b>{d_name}, {row['state']}</b><br>
                    Predicted Risk: <span style='color: {color}; font-weight: bold;'>{risk}</span><br>
                    Fire Count: {int(row['fire_count'])}
                </div>
                """
                
                folium.CircleMarker(
                    location=[coords["lat"], coords["lon"]],
                    radius=10,
                    color=color,
                    fill=True,
                    fill_color=color,
                    fill_opacity=0.75,
                    popup=folium.Popup(popup_html, max_width=300),
                    tooltip=d_name
                ).add_to(m)
                
        st_folium(m, width=None, height=500)
        
        # Table view
        st.subheader("Predictions Table")
        
        def color_risk(val):
            color = colors.get(val, "black")
            return f"color: {color}; font-weight: bold"
            
        st.dataframe(
            filtered_df[["district", "state", "predicted_risk", "fire_count", "temp_max_mean", "wind_speed_max_mean"]]
            .style.applymap(color_risk, subset=["predicted_risk"]),
            use_container_width=True
        )
        
        # Metrics
        m1, m2, m3 = st.columns(3)
        m1.metric("🔴 High Risk Districts", len(filtered_df[filtered_df["predicted_risk"] == "HIGH"]))
        m2.metric("🟡 Medium Risk Districts", len(filtered_df[filtered_df["predicted_risk"] == "MEDIUM"]))
        m3.metric("🟢 Low Risk Districts", len(filtered_df[filtered_df["predicted_risk"] == "LOW"]))

# ── tab 2: find buyers ───────────────────────────────────────────────────────
with tab2:
    st.markdown("""
<div style="background: rgba(255, 255, 255, 0.45); backdrop-filter: blur(12px); border-radius: 28px; padding: 40px; margin-bottom: 24px;">
    <h1 style="color: #1E293B !important; margin: 0; font-size: 42px;">🤝 Stubble Marketplace</h1>
    <p style="color: #64748B; margin: 8px 0 0 0; font-size: 18px; font-weight: 500;">
        Directly connect your field to sustainable industries
    </p>
</div>
""", unsafe_allow_html=True)
    
    c1, c2 = st.columns([1, 2])
    
    with c1:
        st.markdown("🔍 **Search**")
        district_input = st.selectbox("Your District", options=sorted(DISTRICTS.keys()))
        quantity = st.number_input("Stubble Quantity (tonnes)", min_value=1, max_value=1000, value=10)
        calculate_btn = st.button("Find Buyers", type="primary")
        
    with c2:
        if calculate_btn:
            st.success(f"Found 3 compatible buyers near {district_input}!")
            
            mock_buyers = pd.DataFrame([
                {"Name": "Punjab Biogas Plant", "Type": "Biogas", "Distance (km)": 12.3, "Price (₹/t)": 1200},
                {"Name": "Green Mushroom Farm", "Type": "Mushroom Farm", "Distance (km)": 24.7, "Price (₹/t)": 800},
                {"Name": "Karnal Brick Kiln", "Type": "Brick Kiln", "Distance (km)": 38.1, "Price (₹/t)": 600},
            ])
            mock_buyers["Total Earnings (₹)"] = mock_buyers["Price (₹/t)"] * quantity
            
            st.dataframe(mock_buyers, use_container_width=True, hide_index=True)
            st.metric(label="💰 Best Offer", value=f"₹{1200 * quantity:,}", delta="vs burning = ₹0")
            st.caption("Note: Buyer data is simulated. Real production integrates OpenStreetMap Overpass API.")

# ── tab 3: impact counter ────────────────────────────────────────────────────
with tab3:
    st.markdown("""
<div style="background: rgba(255, 255, 255, 0.45); backdrop-filter: blur(12px); border-radius: 28px; padding: 40px; margin-bottom: 24px;">
    <h1 style="color: #1E293B !important; margin: 0; font-size: 42px;">📈 Global Impact</h1>
    <p style="color: #64748B; margin: 8px 0 0 0; font-size: 18px; font-weight: 500;">
        Real-time tracking of avoided emissions and generated income
    </p>
</div>
""", unsafe_allow_html=True)
    
    # Session state
    if "total_tonnes" not in st.session_state:
        st.session_state.total_tonnes = 0
    if "farmers_helped" not in st.session_state:
        st.session_state.farmers_helped = 0
    if "sales_recorded" not in st.session_state:
        st.session_state.sales_recorded = []
        
    # Metrics
    i1, i2, i3, i4 = st.columns(4)
    i1.metric("🌾 Tonnes Matched", st.session_state.total_tonnes)
    i2.metric("👨‍🌾 Farmers Helped", st.session_state.farmers_helped)
    i3.metric("🌿 CO₂ Avoided (t)", round(st.session_state.total_tonnes * 1.5, 1))
    i4.metric("💰 Revenue (₹)", f"₹{st.session_state.total_tonnes * 1000:,}")
    
    st.markdown("---")
    sc1, sc2 = st.columns(2)
    
    with sc1:
        st.subheader("Record a Sale")
        sale_dist = st.selectbox("District", options=sorted(DISTRICTS.keys()), key="sale_district")
        sale_qty = st.number_input("Quantity sold (tonnes)", min_value=1, max_value=500, value=5, key="sale_qty")
        if st.button("✅ Record Sale", type="primary"):
            st.session_state.total_tonnes += sale_qty
            st.session_state.farmers_helped += 1
            st.session_state.sales_recorded.append({
                "District": sale_dist, 
                "Tonnes": sale_qty, 
                "Revenue (₹)": sale_qty * 1000
            })
            st.success(f"Successfully recorded {sale_qty} tonnes from {sale_dist}!")
            st.balloons()
            st.rerun()
            
    with sc2:
        if st.session_state.sales_recorded:
            st.markdown("**Recent Transactions**")
            recent = pd.DataFrame(st.session_state.sales_recorded[::-1][:5])
            st.dataframe(recent, use_container_width=True, hide_index=True)
        else:
            st.info("No sales recorded yet. Use the form to start tracking impact.")
