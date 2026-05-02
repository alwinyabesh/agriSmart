import os
import time
from datetime import datetime, timedelta
import json

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests
import streamlit as st
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import StackingClassifier

# Import base estimators for the fusion ensemble
import xgboost as xgb
from xgboost import XGBClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC

# For interactive map + forum
import folium
from streamlit_folium import st_folium
from streamlit_js_eval import get_geolocation
import re

# Import climate modules (unchanged)
from climate_scenarios import CLIMATE_SCENARIOS, apply_scenario_to_features, get_scenario_description
from resilience_scoring import calculate_resilience_scores, get_resilient_recommendation, format_resilience_scores
from disease_engine import calculate_batch_disease_risk, get_disease_alerts, get_prevention_recommendations

# ============================================================
# THINGSPEAK SENSOR INTEGRATION MODULE
# ============================================================

def fetch_thingspeak_data(channel_id=None, read_api_key=None, timeout=10):
    """
    Fetch sensor data from ThingSpeak IoT channel.
    
    Args:
        channel_id: ThingSpeak Channel ID
        read_api_key: ThingSpeak Read API Key
        timeout: Request timeout in seconds
    
    Returns:
        dict with sensor data or None if failed
    """
    if not channel_id or not read_api_key:
        return None
    
    try:
        url = f"https://api.thingspeak.com/channels/{channel_id}/feeds.json"
        params = {"api_key": read_api_key, "results": 1}
        response = requests.get(url, params=params, timeout=timeout)
        
        if response.status_code == 200:
            data = response.json()
            if data.get("feeds") and len(data["feeds"]) > 0:
                latest = data["feeds"][-1]
                fields = data.get("channel", {})
                
                sensor_data = {
                    "temperature": None,
                    "humidity": None,
                    "soil_moisture": None,
                    "rainfall": None,
                    "pH": None,
                    "timestamp": latest.get("created_at"),
                    "source": "ThingSpeak",
                    "reliability": 0.95,
                    "channel_id": channel_id
                }
                
                for i in range(1, 9):
                    field_key = f"field{i}"
                    if field_key in latest and latest[field_key]:
                        field_name = fields.get(field_key, "").lower()
                        value = float(latest[field_key])
                        
                        if "temperature" in field_name or "temp" in field_name:
                            sensor_data["temperature"] = value
                        elif "humidity" in field_name or "humid" in field_name:
                            sensor_data["humidity"] = value
                        elif "soil" in field_name or "moisture" in field_name or "moist" in field_name:
                            sensor_data["soil_moisture"] = value
                        elif "rain" in field_name or "rainfall" in field_name or "precip" in field_name:
                            sensor_data["rainfall"] = value
                        elif "ph" in field_name or "pH" in field_name:
                            sensor_data["pH"] = value
                
                return sensor_data
        return None
    except Exception as e:
        print(f"ThingSpeak fetch error: {e}")
        return None

def get_sensor_status(sensor_data):
    """Determine sensor reliability status based on data freshness and completeness"""
    if sensor_data is None:
        return {"status": "offline", "reliability": 0, "missing_fields": ["all"]}
    
    missing = []
    for field in ["temperature", "humidity", "soil_moisture", "rainfall"]:
        if sensor_data.get(field) is None:
            missing.append(field)
    
    if not missing:
        return {"status": "online", "reliability": sensor_data.get("reliability", 0.95), "missing_fields": []}
    elif len(missing) <= 2:
        return {"status": "partial", "reliability": 0.7, "missing_fields": missing}
    else:
        return {"status": "degraded", "reliability": 0.4, "missing_fields": missing}

def get_fallback_values():
    """Get default fallback values when sensors are unavailable"""
    return {
        "temperature": 28.0,
        "humidity": 65.0,
        "soil_moisture": 50.0,
        "rainfall": 150.0,
        "pH": 6.5,
        "source": "Fallback Defaults",
        "reliability": 0.5
    }

def merge_sensor_with_manual(sensor_data, manual_inputs):
    """
    Merge ThingSpeak sensor data with manual inputs.
    Sensor data takes priority, manual inputs fill gaps.
    """
    if sensor_data is None:
        return {**get_fallback_values(), **manual_inputs}
    
    result = get_fallback_values()
    
    for key in ["temperature", "humidity", "soil_moisture", "rainfall", "pH"]:
        if sensor_data.get(key) is not None:
            result[key] = sensor_data[key]
        elif manual_inputs.get(key) is not None:
            result[key] = manual_inputs[key]
    
    result["source"] = sensor_data.get("source", "Merged")
    result["reliability"] = sensor_data.get("reliability", 0.5)
    
    return result

def calculate_sensor_reliability_score(sensor_status, data_freshness_hours=1):
    """
    Calculate comprehensive sensor reliability score for intelligence metrics.
    
    Args:
        sensor_status: Status dict from get_sensor_status
        data_freshness_hours: Hours since last data update
    
    Returns:
        float reliability score 0-1
    """
    base_reliability = sensor_status.get("reliability", 0)
    
    freshness_factor = max(0, 1 - (data_freshness_hours / 24))
    
    missing_penalty = len(sensor_status.get("missing_fields", [])) * 0.1
    
    if sensor_status["status"] == "offline":
        return 0.3
    elif sensor_status["status"] == "degraded":
        return max(0.3, base_reliability * 0.5)
    elif sensor_status["status"] == "partial":
        return max(0.5, base_reliability * 0.8 - missing_penalty)
    else:
        return min(1.0, base_reliability * freshness_factor)

def calculate_intelligence_metrics(model_probability, sensor_reliability, climate_stability, disease_resistance, consistency=0.5, edge_score=0):
    """
    Calculate comprehensive Intelligence Metrics (v2.0).
    
    Args:
        model_probability: ML model confidence for best crop (0-1)
        sensor_reliability: Sensor data reliability (0-1)
        climate_stability: Climate stability score (0-1)
        disease_resistance: Disease resistance score (1 - risk)
        consistency: Score consistency across top crops (0-1)
        edge_score: Advantage over runner-up crop (0-100%)
    
    Returns:
        dict with all v2.0 Intelligence Metrics
    """
    confidence = (
        model_probability * 0.40 +
        sensor_reliability * 0.20 +
        climate_stability * 0.25 +
        disease_resistance * 0.15
    )
    
    return {
        "confidence": confidence,
        "model_score": model_probability,
        "sensor_score": sensor_reliability,
        "climate_score": climate_stability,
        "disease_score": disease_resistance,
        "consistency": consistency,
        "edge_score": edge_score,
        "model_contribution": model_probability * 0.40,
        "sensor_contribution": sensor_reliability * 0.20,
        "climate_contribution": climate_stability * 0.25,
        "disease_contribution": disease_resistance * 0.15,
    }

def generate_ai_tradeoff_reasoning(best_crop, all_crops_data, intelligence_metrics, selected_crops):
    """
    Generate comprehensive AI trade-off reasoning for selected crop.
    
    Returns dict with:
        - winner_analysis: Why the best crop wins
        - rejection_reasons: Why other crops fail
        - key_insights: Actionable insights
    """
    best_data = all_crops_data[best_crop]
    
    winner_analysis = []
    winner_analysis.append(f"**{best_crop}** is the optimal choice because:")
    
    if best_data.get("stability", 0) >= 0.7:
        winner_analysis.append(f"• Excellent climate stability ({best_data['stability']:.0%}) - performs well across weather scenarios")
    if best_data.get("disease_risk", 1) <= 0.4:
        winner_analysis.append(f"• Low disease risk ({best_data['disease_risk']*100:.0f}%) - safer investment")
    if best_data.get("normalized_profit", 0) >= 0.6:
        winner_analysis.append(f"• Strong profit potential (normalized score: {best_data['normalized_profit']:.2f})")
    
    confidence = intelligence_metrics.get("confidence", 0)
    winner_analysis.append(f"• v2.0 Intelligence Confidence: **{confidence:.0%}**")
    winner_analysis.append(f"• Consistency Score: **{intelligence_metrics.get('consistency', 0):.0%}**")
    winner_analysis.append(f"• Edge Over Runner-up: **{intelligence_metrics.get('edge_score', 0):.1f}%**")
    
    winner_analysis.append(f"• Final composite score: {best_data.get('final_score', 0):.1%}")
    
    rejection_reasons = {}
    sorted_crops = sorted(all_crops_data.items(), key=lambda x: x[1].get('final_score', 0), reverse=True)
    
    for crop, data in sorted_crops:
        if crop == best_crop:
            continue
        
        reasons = []
        
        if data.get('stability', 0) < best_data.get('stability', 0) - 0.1:
            reasons.append(f"lower climate stability ({data['stability']:.0%} vs {best_data['stability']:.0%})")
        
        if data.get('disease_risk', 0) > best_data.get('disease_risk', 0) + 0.15:
            reasons.append(f"higher disease vulnerability ({data['disease_risk']*100:.0f}% vs {best_data['disease_risk']*100:.0f}%)")
        
        if data.get('normalized_profit', 0) < best_data.get('normalized_profit', 0) - 0.2:
            reasons.append(f"lower profit potential (score: {data['normalized_profit']:.2f} vs {best_data['normalized_profit']:.2f})")
        
        if len(reasons) >= 2 or (reasons and data.get('final_score', 0) < best_data.get('final_score', 0) - 0.15):
            rejection_reasons[crop] = reasons
    
    key_insights = {
        "best_profit": max(all_crops_data.items(), key=lambda x: x[1].get('adjusted_profit', 0)),
        "safest": max(all_crops_data.items(), key=lambda x: 1 - x[1].get('disease_risk', 0)),
        "most_stable": max(all_crops_data.items(), key=lambda x: x[1].get('stability', 0)),
        "highest_confidence": best_crop
    }
    
    return {
        "winner_analysis": "\n".join(winner_analysis),
        "rejection_reasons": rejection_reasons,
        "key_insights": key_insights,
        "intelligence_metrics": intelligence_metrics
    }

def calculate_consistency_from_top_scores(all_scores, top_n=3):
    """
    Calculate consistency score based on spread of top N scores.
    Lower spread = higher consistency.
    """
    if len(all_scores) < 2:
        return 1.0
    
    sorted_scores = sorted(all_scores.values(), reverse=True)[:top_n]
    
    if len(sorted_scores) < 2:
        return 1.0
    
    std_dev = np.std(sorted_scores)
    return max(0, 1 - std_dev)

def calculate_edge_score(best_score, second_score):
    """Calculate the edge/advantage of best crop over second best"""
    if second_score == 0:
        return float('inf')
    return (best_score - second_score) / best_score * 100

def format_currency(value):
    """Format value as Indian Rupees"""
    if abs(value) >= 100000:
        return f"₹{value/100000:.2f}L"
    elif abs(value) >= 1000:
        return f"₹{value/1000:.1f}K"
    return f"₹{value:.0f}"

# ============================================================
# 1. BASIC CONFIG (unchanged)
# ============================================================

st.set_page_config(
    page_title="AgriSmart - Intelligent Crop Recommendation",
    page_icon="🌾",
    layout="wide",
    initial_sidebar_state="expanded",
)

APP_LOGO_URL = "https://images.unsplash.com/photo-1501004318641-b39e6451bec6?w=256&q=80"

# ============================================================
# PREMIUM DARK SAAS UI - CSS SYSTEM
# ============================================================
st.markdown("""
<style>
/* ─── DESIGN TOKENS ─────────────────────────────────────── */
:root {
    --bg-base:        #0F172A;
    --bg-surface:     #1E293B;
    --bg-elevated:    #263347;
    --primary:        #6366F1;
    --primary-glow:   rgba(99,102,241,0.35);
    --primary-soft:   rgba(99,102,241,0.12);
    --accent:         #22C55E;
    --accent-glow:    rgba(34,197,94,0.35);
    --accent-soft:    rgba(34,197,94,0.10);
    --sky:            #38BDF8;
    --sky-soft:       rgba(56,189,248,0.12);
    --danger:         #EF4444;
    --warning:        #F59E0B;
    --border:         rgba(255,255,255,0.08);
    --border-hover:   rgba(255,255,255,0.18);
    --text-primary:   #F1F5F9;
    --text-secondary: #94A3B8;
    --text-muted:     #64748B;
    --glass:          rgba(255,255,255,0.04);
    --glass-hover:    rgba(255,255,255,0.07);
    --radius-sm:      8px;
    --radius-md:      14px;
    --radius-lg:      20px;
    --radius-xl:      28px;
    --shadow-sm:      0 2px 8px rgba(0,0,0,0.4);
    --shadow-md:      0 8px 24px rgba(0,0,0,0.5);
    --shadow-lg:      0 20px 48px rgba(0,0,0,0.6);
    --shadow-glow-p:  0 0 32px rgba(99,102,241,0.25);
    --shadow-glow-a:  0 0 32px rgba(34,197,94,0.25);
    --transition:     all 0.22s cubic-bezier(0.4,0,0.2,1);
    --font-sans:      'Inter', 'Poppins', system-ui, -apple-system, sans-serif;
}

/* ─── GLOBAL RESET ──────────────────────────────────────── */
html, body, [class*="css"] {
    font-family: var(--font-sans) !important;
    color: var(--text-primary);
}

body {
    background: var(--bg-base) !important;
    animation: pageFade 0.5s ease-out;
}

@keyframes pageFade {
    from { opacity: 0; transform: translateY(6px); }
    to   { opacity: 1; transform: translateY(0); }
}

/* ─── STREAMLIT OVERRIDES ───────────────────────────────── */
section.main > div {
    padding-top: 0.25rem !important;
    background: transparent !important;
}

.stApp {
    background: var(--bg-base) !important;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background: var(--bg-surface) !important;
    border-right: 1px solid var(--border) !important;
    backdrop-filter: blur(20px);
}

[data-testid="stSidebar"] .stMarkdown p,
[data-testid="stSidebar"] label,
[data-testid="stSidebar"] span {
    color: var(--text-secondary) !important;
}

/* Tabs */
.stTabs [data-baseweb="tab-list"] {
    background: var(--bg-surface) !important;
    border-radius: var(--radius-md) var(--radius-md) 0 0 !important;
    border-bottom: 1px solid var(--border) !important;
    gap: 4px;
    padding: 4px 8px 0;
}

.stTabs [data-baseweb="tab"] {
    background: transparent !important;
    border: none !important;
    color: var(--text-muted) !important;
    border-radius: var(--radius-sm) var(--radius-sm) 0 0 !important;
    padding: 10px 18px !important;
    font-size: 0.85rem !important;
    font-weight: 500 !important;
    transition: var(--transition) !important;
}

.stTabs [aria-selected="true"] {
    background: var(--primary-soft) !important;
    color: var(--primary) !important;
    border-bottom: 2px solid var(--primary) !important;
}

.stTabs [data-baseweb="tab-panel"] {
    background: var(--bg-surface) !important;
    border-radius: 0 0 var(--radius-md) var(--radius-md) !important;
    border: 1px solid var(--border) !important;
    border-top: none !important;
    padding: 20px !important;
}

/* Inputs */
.stTextInput > div > div > input,
.stNumberInput > div > div > input,
.stTextArea > div > div > textarea,
.stSelectbox > div > div > div {
    background: var(--bg-elevated) !important;
    border: 1px solid var(--border) !important;
    border-radius: var(--radius-sm) !important;
    color: var(--text-primary) !important;
    transition: var(--transition) !important;
}

.stTextInput > div > div > input:focus,
.stNumberInput > div > div > input:focus,
.stTextArea > div > div > textarea:focus {
    border-color: var(--primary) !important;
    box-shadow: 0 0 0 3px var(--primary-soft) !important;
}

/* Sliders */
.stSlider > div > div > div {
    background: var(--border) !important;
}

.stSlider > div > div > div > div {
    background: var(--primary) !important;
}

/* Metrics */
[data-testid="metric-container"] {
    background: var(--glass) !important;
    border: 1px solid var(--border) !important;
    border-radius: var(--radius-md) !important;
    padding: 16px 20px !important;
    transition: var(--transition) !important;
}

[data-testid="metric-container"]:hover {
    background: var(--glass-hover) !important;
    border-color: var(--border-hover) !important;
    transform: translateY(-2px);
    box-shadow: var(--shadow-md);
}

[data-testid="metric-container"] [data-testid="stMetricValue"] {
    font-size: 1.8rem !important;
    font-weight: 700 !important;
    color: var(--text-primary) !important;
}

[data-testid="metric-container"] label {
    color: var(--text-muted) !important;
    font-size: 0.78rem !important;
    text-transform: uppercase;
    letter-spacing: 0.08em;
}

/* DataFrames */
.stDataFrame {
    border: 1px solid var(--border) !important;
    border-radius: var(--radius-md) !important;
    overflow: hidden !important;
}

/* Expanders */
.streamlit-expanderHeader {
    background: var(--glass) !important;
    border: 1px solid var(--border) !important;
    border-radius: var(--radius-md) !important;
    color: var(--text-primary) !important;
    font-weight: 500 !important;
}

.streamlit-expanderContent {
    background: var(--bg-surface) !important;
    border: 1px solid var(--border) !important;
    border-top: none !important;
    border-radius: 0 0 var(--radius-md) var(--radius-md) !important;
}

/* Alerts */
.stSuccess, .stInfo, .stWarning, .stError {
    border-radius: var(--radius-md) !important;
    border: none !important;
}

/* Divider */
hr {
    border-color: var(--border) !important;
    margin: 1.5rem 0 !important;
}

/* Plotly charts background */
.js-plotly-plot .plotly .main-svg {
    background: transparent !important;
}

/* ─── PRIMARY BUTTONS ───────────────────────────────────── */
.stButton > button {
    background: linear-gradient(135deg, var(--primary), #818CF8) !important;
    color: white !important;
    border: none !important;
    border-radius: 999px !important;
    font-weight: 600 !important;
    font-size: 0.88rem !important;
    letter-spacing: 0.02em !important;
    padding: 0.55rem 1.4rem !important;
    box-shadow: var(--shadow-sm), 0 0 0 0 var(--primary-glow) !important;
    transition: var(--transition) !important;
    cursor: pointer !important;
}

.stButton > button:hover {
    transform: translateY(-2px) scale(1.02) !important;
    box-shadow: var(--shadow-md), var(--shadow-glow-p) !important;
    background: linear-gradient(135deg, #818CF8, var(--primary)) !important;
}

.stButton > button:active {
    transform: translateY(0) scale(0.99) !important;
}

/* Sidebar buttons smaller shadow */
[data-testid="stSidebar"] .stButton > button {
    background: var(--glass) !important;
    color: var(--text-secondary) !important;
    border: 1px solid var(--border) !important;
    border-radius: var(--radius-sm) !important;
    box-shadow: none !important;
    font-size: 0.82rem !important;
    padding: 0.45rem 1rem !important;
    text-align: left !important;
    width: 100% !important;
}

[data-testid="stSidebar"] .stButton > button:hover {
    background: var(--primary-soft) !important;
    border-color: var(--primary) !important;
    color: var(--primary) !important;
    transform: translateX(3px) !important;
    box-shadow: none !important;
}

/* ─── HERO BANNER ───────────────────────────────────────── */
.agri-hero {
    position: relative;
    overflow: hidden;
    border-radius: var(--radius-xl);
    padding: 32px 36px;
    background: linear-gradient(135deg, #1a1f3a 0%, #0f172a 50%, #0d1f2a 100%);
    border: 1px solid var(--border);
    box-shadow: var(--shadow-lg);
    display: grid;
    grid-template-columns: auto 1fr;
    gap: 24px;
    align-items: center;
    animation: heroSlide 0.6s cubic-bezier(0.4,0,0.2,1);
    margin-bottom: 1.5rem;
}

.agri-hero::before {
    content: "";
    position: absolute;
    inset: 0;
    background:
        radial-gradient(ellipse at top left, rgba(99,102,241,0.20) 0%, transparent 60%),
        radial-gradient(ellipse at bottom right, rgba(34,197,94,0.15) 0%, transparent 60%);
    pointer-events: none;
}

.agri-hero::after {
    content: "";
    position: absolute;
    top: -1px; left: 0; right: 0;
    height: 2px;
    background: linear-gradient(90deg, transparent, var(--primary), var(--accent), transparent);
    border-radius: 2px 2px 0 0;
}

@keyframes heroSlide {
    from { opacity: 0; transform: translateY(16px); }
    to   { opacity: 1; transform: translateY(0); }
}

.agri-logo {
    width: 64px;
    height: 64px;
    border-radius: 18px;
    object-fit: cover;
    border: 2px solid rgba(99,102,241,0.4);
    box-shadow: 0 0 24px rgba(99,102,241,0.3);
    animation: logoPulse 3s ease-in-out infinite alternate;
}

@keyframes logoPulse {
    from { box-shadow: 0 0 16px rgba(99,102,241,0.25); }
    to   { box-shadow: 0 0 32px rgba(99,102,241,0.5); }
}

.agri-hero-title {
    font-size: clamp(1.6rem, 3vw, 2.4rem);
    font-weight: 800;
    letter-spacing: -0.02em;
    margin: 0 0 6px 0;
    background: linear-gradient(135deg, #e0e7ff 0%, #a5b4fc 40%, #22c55e 100%);
    -webkit-background-clip: text;
    background-clip: text;
    color: transparent;
    line-height: 1.2;
}

.agri-hero-subtitle {
    font-size: 0.95rem;
    color: var(--text-secondary);
    line-height: 1.5;
    margin: 0;
    max-width: 520px;
}

.agri-hero-badges {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    margin-top: 14px;
}

/* ─── GLASS CARDS ───────────────────────────────────────── */
.glass-card {
    background: var(--glass);
    backdrop-filter: blur(16px);
    -webkit-backdrop-filter: blur(16px);
    border: 1px solid var(--border);
    border-radius: var(--radius-lg);
    padding: 24px;
    transition: var(--transition);
    position: relative;
    overflow: hidden;
}

.glass-card::before {
    content: "";
    position: absolute;
    inset: 0;
    background: radial-gradient(circle at top right, rgba(99,102,241,0.08), transparent 60%);
    opacity: 0;
    transition: opacity 0.3s ease;
    pointer-events: none;
}

.glass-card:hover {
    background: var(--glass-hover);
    border-color: var(--border-hover);
    transform: translateY(-3px);
    box-shadow: var(--shadow-lg);
}

.glass-card:hover::before {
    opacity: 1;
}

/* ─── KPI CARDS ─────────────────────────────────────────── */
.kpi-card {
    background: var(--glass);
    border: 1px solid var(--border);
    border-radius: var(--radius-lg);
    padding: 22px 24px;
    display: flex;
    flex-direction: column;
    gap: 8px;
    transition: var(--transition);
    position: relative;
    overflow: hidden;
    animation: kpiIn 0.5s ease-out;
}

.kpi-card::after {
    content: "";
    position: absolute;
    bottom: 0; left: 0; right: 0;
    height: 2px;
    background: linear-gradient(90deg, var(--primary), var(--accent));
    transform: scaleX(0);
    transform-origin: left;
    transition: transform 0.3s ease;
}

.kpi-card:hover {
    background: var(--glass-hover);
    border-color: rgba(99,102,241,0.3);
    transform: translateY(-4px);
    box-shadow: var(--shadow-lg), var(--shadow-glow-p);
}

.kpi-card:hover::after {
    transform: scaleX(1);
}

@keyframes kpiIn {
    from { opacity: 0; transform: scale(0.92) translateY(12px); }
    to   { opacity: 1; transform: scale(1) translateY(0); }
}

.kpi-icon {
    font-size: 1.8rem;
    margin-bottom: 4px;
    display: inline-block;
}

.kpi-label {
    font-size: 0.72rem;
    font-weight: 600;
    letter-spacing: 0.10em;
    text-transform: uppercase;
    color: var(--text-muted);
}

.kpi-value {
    font-size: 2rem;
    font-weight: 800;
    color: var(--text-primary);
    letter-spacing: -0.03em;
    line-height: 1;
}

.kpi-delta {
    font-size: 0.75rem;
    font-weight: 500;
    padding: 2px 8px;
    border-radius: 999px;
    display: inline-flex;
    align-items: center;
    gap: 3px;
    width: fit-content;
}

.kpi-delta.up {
    background: var(--accent-soft);
    color: var(--accent);
}

.kpi-delta.neutral {
    background: var(--sky-soft);
    color: var(--sky);
}

.kpi-delta.down {
    background: rgba(239,68,68,0.12);
    color: var(--danger);
}

/* ─── BADGE / CHIP ──────────────────────────────────────── */
.badge {
    display: inline-flex;
    align-items: center;
    gap: 5px;
    padding: 4px 12px;
    border-radius: 999px;
    font-size: 0.72rem;
    font-weight: 600;
    letter-spacing: 0.06em;
    text-transform: uppercase;
    border: 1px solid var(--border);
    background: var(--glass);
    color: var(--text-secondary);
    backdrop-filter: blur(8px);
}

.badge-primary {
    background: var(--primary-soft);
    border-color: rgba(99,102,241,0.3);
    color: #a5b4fc;
}

.badge-accent {
    background: var(--accent-soft);
    border-color: rgba(34,197,94,0.3);
    color: #86efac;
}

.badge-sky {
    background: var(--sky-soft);
    border-color: rgba(56,189,248,0.3);
    color: #7dd3fc;
}

.dot-pulse {
    width: 7px;
    height: 7px;
    border-radius: 50%;
    background: var(--accent);
    box-shadow: 0 0 0 0 var(--accent-glow);
    animation: dotPulse 1.4s ease-in-out infinite;
}

@keyframes dotPulse {
    0%   { box-shadow: 0 0 0 0 var(--accent-glow); }
    70%  { box-shadow: 0 0 0 8px transparent; }
    100% { box-shadow: 0 0 0 0 transparent; }
}

/* ─── PAGE TITLE ────────────────────────────────────────── */
.page-title {
    font-size: 1.8rem;
    font-weight: 800;
    letter-spacing: -0.025em;
    color: var(--text-primary);
    margin: 0 0 4px 0;
    display: flex;
    align-items: center;
    gap: 12px;
}

.page-subtitle {
    font-size: 0.88rem;
    color: var(--text-muted);
    margin: 0 0 24px 0;
}

/* ─── SECTION HEADER ────────────────────────────────────── */
.section-header {
    display: flex;
    align-items: center;
    gap: 10px;
    margin: 24px 0 16px;
}

.section-title {
    font-size: 1.05rem;
    font-weight: 700;
    color: var(--text-primary);
    letter-spacing: -0.01em;
}

.section-divider {
    flex: 1;
    height: 1px;
    background: var(--border);
}

/* ─── FEATURE CARDS ─────────────────────────────────────── */
.feature-card {
    border-radius: var(--radius-lg);
    padding: 24px;
    background: var(--glass);
    border: 1px solid var(--border);
    transition: var(--transition);
    height: 100%;
}

.feature-card:hover {
    background: var(--glass-hover);
    border-color: var(--border-hover);
    transform: translateY(-4px);
    box-shadow: var(--shadow-lg);
}

.feature-icon {
    font-size: 2rem;
    margin-bottom: 14px;
    display: inline-block;
}

.feature-card h3 {
    font-size: 1rem;
    font-weight: 700;
    color: var(--text-primary);
    margin: 0 0 8px 0;
}

.feature-card p {
    font-size: 0.85rem;
    color: var(--text-secondary);
    line-height: 1.6;
    margin: 0;
}

/* ─── SUMMARY / INFO CARDS ──────────────────────────────── */
.summary-card {
    background: var(--glass);
    border: 1px solid var(--border);
    border-radius: var(--radius-lg);
    padding: 24px;
    height: 100%;
    transition: var(--transition);
}

.summary-card:hover {
    border-color: var(--border-hover);
}

.summary-card h3 {
    color: var(--sky);
    margin: 0 0 16px 0;
    font-size: 0.95rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.06em;
}

.summary-card ul {
    list-style: none;
    padding: 0;
    margin: 0;
    display: flex;
    flex-direction: column;
    gap: 10px;
}

.summary-card li {
    font-size: 0.85rem;
    color: var(--text-secondary);
    padding-left: 16px;
    position: relative;
    line-height: 1.5;
}

.summary-card li::before {
    content: "▹";
    position: absolute;
    left: 0;
    color: var(--accent);
}

/* ─── FORUM POSTS ───────────────────────────────────────── */
.forum-post {
    background: var(--glass);
    border: 1px solid var(--border);
    border-radius: var(--radius-md);
    padding: 18px 20px;
    margin: 10px 0;
    border-left: 3px solid var(--primary);
    transition: var(--transition);
}

.forum-post:hover {
    background: var(--glass-hover);
    border-left-color: var(--accent);
}

.forum-post h4 {
    margin: 0 0 4px 0;
    font-size: 0.95rem;
    font-weight: 700;
    color: var(--text-primary);
}

.forum-post .meta {
    font-size: 0.75rem;
    color: var(--text-muted);
    margin: 0 0 10px 0;
}

.forum-post p {
    font-size: 0.85rem;
    color: var(--text-secondary);
    margin: 0;
    line-height: 1.6;
}

/* ─── FIELD CARD ────────────────────────────────────────── */
.field-card {
    background: var(--glass);
    border: 1px solid var(--border);
    border-radius: var(--radius-md);
    padding: 18px;
    border-left: 3px solid var(--accent);
    transition: var(--transition);
    margin-bottom: 12px;
}

.field-card:hover {
    background: var(--glass-hover);
    border-left-color: var(--primary);
    transform: translateX(3px);
}

.field-card h4 {
    margin: 0 0 8px 0;
    font-size: 0.95rem;
    font-weight: 700;
    color: var(--text-primary);
}

/* ─── SIDEBAR LOGO ──────────────────────────────────────── */
.sidebar-logo {
    display: flex;
    align-items: center;
    gap: 12px;
    padding: 8px 4px 16px;
}

.sidebar-logo-img {
    width: 38px;
    height: 38px;
    border-radius: 10px;
    object-fit: cover;
    border: 1.5px solid rgba(99,102,241,0.4);
}

.sidebar-logo-title {
    font-weight: 800;
    font-size: 1rem;
    color: var(--text-primary);
    line-height: 1.2;
}

.sidebar-logo-sub {
    font-size: 0.68rem;
    color: var(--text-muted);
}

.nav-label {
    font-size: 0.68rem;
    font-weight: 700;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    color: var(--text-muted);
    padding: 12px 4px 6px;
    display: block;
}

/* ─── PRICE BADGES ──────────────────────────────────────── */
.price-up   { color: #22c55e; font-weight: 700; }
.price-down { color: #ef4444; font-weight: 700; }
.price-stable { color: #38bdf8; font-weight: 700; }

/* ─── MAP CONTAINER ─────────────────────────────────────── */
.map-container {
    border-radius: var(--radius-md);
    overflow: hidden;
    border: 1px solid var(--border);
    margin: 12px 0;
}

/* ─── FOOTER ────────────────────────────────────────────── */
.agri-footer {
    font-size: 0.78rem;
    color: var(--text-muted);
    text-align: center;
    padding: 1rem 0;
    border-top: 1px solid var(--border);
    margin-top: 1rem;
}

/* ─── ANIMATIONS ────────────────────────────────────────── */
@keyframes fadeUp {
    from { opacity: 0; transform: translateY(12px); }
    to   { opacity: 1; transform: translateY(0); }
}

@keyframes fadeScale {
    from { opacity: 0; transform: scale(0.94); }
    to   { opacity: 1; transform: scale(1); }
}

.animate-fade-up  { animation: fadeUp   0.45s ease-out; }
.animate-fade-scale { animation: fadeScale 0.35s ease-out; }

/* ─── CHART PANELS ──────────────────────────────────────── */
.chart-panel {
    background: var(--glass);
    border: 1px solid var(--border);
    border-radius: var(--radius-lg);
    padding: 20px;
    transition: var(--transition);
}

.chart-panel:hover {
    border-color: var(--border-hover);
}

/* ─── RECOMMENDATION PANEL ──────────────────────────────── */
.rec-panel {
    background: linear-gradient(135deg, rgba(99,102,241,0.10), rgba(34,197,94,0.06));
    border: 1px solid rgba(99,102,241,0.25);
    border-radius: var(--radius-lg);
    padding: 20px 24px;
    margin: 8px 0;
    transition: var(--transition);
}

.rec-panel:hover {
    border-color: rgba(99,102,241,0.45);
    box-shadow: var(--shadow-md), var(--shadow-glow-p);
}

/* ─── INSIGHT CARD ──────────────────────────────────────── */
.insight-card {
    background: linear-gradient(135deg, rgba(34,197,94,0.08), rgba(56,189,248,0.05));
    border: 1px solid rgba(34,197,94,0.2);
    border-radius: var(--radius-lg);
    padding: 24px;
    margin: 12px 0;
}

/* ─── SCROLLBAR ─────────────────────────────────────────── */
::-webkit-scrollbar { width: 6px; }
::-webkit-scrollbar-track { background: transparent; }
::-webkit-scrollbar-thumb { background: var(--border-hover); border-radius: 3px; }
::-webkit-scrollbar-thumb:hover { background: var(--text-muted); }

/* ─── MARKET CARD ───────────────────────────────────────── */
.market-card {
    background: linear-gradient(135deg, var(--glass), rgba(34,197,94,0.06));
    border: 1px solid rgba(34,197,94,0.2);
    border-left: 3px solid var(--accent);
    border-radius: var(--radius-md);
    padding: 16px 20px;
}
</style>
""", unsafe_allow_html=True)

# Use Streamlit secrets if available, else fallback demo users
try:
    USER_CREDENTIALS = dict(st.secrets["users"])
except Exception:
    USER_CREDENTIALS = {
        "admin": "admin123",
        "farmer": "farmer123",
        "user": "user123",
        "test": "test123",
    }

THINGSPEAK_CHANNEL_ID = "2927020"
THINGSPEAK_READ_API_KEY = "HFDHBHXEYSKZT5QL"
THINGSPEAK_URL = f"https://api.thingspeak.com/channels/{THINGSPEAK_CHANNEL_ID}/feeds.json"

# Market API - CORRECTLY CONFIGURED (will use real API now)
MARKET_API_KEY = "579b464db66ec23bdd000001f2bac007d042419c4d977968958ed3c7"
MARKET_API_URL = "https://api.data.gov.in/resource/35985678-0d79-46b4-9ed6-6f13308a1d24"

ACTIVITY_FILE = "user_activities.xlsx"
MODEL_DIR = "saved_models"
USERS_FILE = "users.xlsx"

# NEW FILES (yield, prices, fields, forum)
YIELD_FILE = "yield_history.xlsx"
PRICE_FILE = "market_prices.xlsx"
FIELDS_FILE = "fields.xlsx"
FORUM_FILE = "forum_posts.xlsx"
EVALUATION_FILE = "model_evaluation_results.xlsx"

os.makedirs(MODEL_DIR, exist_ok=True)

# ============================================================
# 2. PASSWORD STRENGTH VALIDATION HELPER FUNCTION (unchanged)
# ============================================================

def is_strong_password(password):
    """Check if password meets strength requirements"""
    if len(password) < 8:
        return False, "Password must be at least 8 characters"
    if not re.search(r"[A-Z]", password):
        return False, "Add at least one uppercase letter"
    if not re.search(r"[a-z]", password):
        return False, "Add at least one lowercase letter"
    if not re.search(r"[0-9]", password):
        return False, "Add at least one number"
    if not re.search(r"[@$!%*?&]", password):
        return False, "Add at least one special character (@$!%*?&)"
    return True, ""

# ============================================================
# 3. FILE INITIALIZATION & LOGGING (unchanged)
# ============================================================

def init_activity_file():
    if not os.path.exists(ACTIVITY_FILE):
        df = pd.DataFrame(
            columns=["username", "timestamp", "action", "page", "details"]
        )
        df.to_excel(ACTIVITY_FILE, index=False)

def log_activity(username, action, page, details=""):
    try:
        ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        row = {
            "username": username,
            "timestamp": ts,
            "action": action,
            "page": page,
            "details": details,
        }
        try:
            df = pd.read_excel(ACTIVITY_FILE)
        except Exception:
            df = pd.DataFrame(
                columns=["username", "timestamp", "action", "page", "details"]
            )
        df = pd.concat([df, pd.DataFrame([row])], ignore_index=True)
        df.to_excel(ACTIVITY_FILE, index=False)
    except Exception as e:
        print(f"Error logging activity: {e}")

def init_users_file():
    if not os.path.exists(USERS_FILE):
        df = pd.DataFrame(columns=["email", "username", "password"])
        df.to_excel(USERS_FILE, index=False)

def load_users():
    try:
        return pd.read_excel(USERS_FILE)
    except Exception:
        return pd.DataFrame(columns=["email", "username", "password"])

def save_user(email, username, password):
    df = load_users()
    if (df["username"] == username).any():
        return False, "Username already exists"
    if (df["email"] == email).any():
        return False, "Email already registered"
    new = pd.DataFrame([{"email": email, "username": username, "password": password}])
    df = pd.concat([df, new], ignore_index=True)
    df.to_excel(USERS_FILE, index=False)
    return True, ""

def init_extra_files():
    """Create extra Excel files for yield, price, fields, forum."""
    files_and_cols = [
        (YIELD_FILE, ["username", "field_name", "crop", "season", "year", "yield_t_ha"]),
        (PRICE_FILE, ["date", "crop", "market", "price_per_quintal"]),
        (FIELDS_FILE, ["username", "field_name", "latitude", "longitude", "area_ha", "address"]),
        (FORUM_FILE, ["timestamp", "username", "title", "message"]),
        (EVALUATION_FILE, ["timestamp", "model_name", "accuracy", "precision", "recall", "f1_score", "cv_scores"]),
        ("simulation_history.xlsx", [
            "username", "field_name", "crop", "scenario",
            "probability", "timestamp", "success"
        ]),
        ("climate_scenarios.xlsx", [
            "scenario_id", "scenario_name", "rainfall_change",
            "temp_change", "humidity_change", "description", "risk_level"
        ])
    ]
    for path, cols in files_and_cols:
        if not os.path.exists(path):
            pd.DataFrame(columns=cols).to_excel(path, index=False)

# ============================================================
# 4. LOGIN / SIGNUP (unchanged)
# ============================================================

def login_system():
    if "logged_in" not in st.session_state:
        st.session_state.logged_in = False
        st.session_state.username = None

    if st.session_state.logged_in:
        return True

    # Premium login UI
    st.markdown(f"""
<div class="agri-hero">
  <figure style="margin:0;">
    <img src="{APP_LOGO_URL}" alt="AgriSmart logo" class="agri-logo" style="width:72px;height:72px;border-radius:20px;"/>
  </figure>
  <article>
    <h1 class="agri-hero-title">Welcome to AgriSmart</h1>
    <p class="agri-hero-subtitle">AI-powered crop intelligence platform for smarter farming decisions.</p>
    <div class="agri-hero-badges">
      <span class="badge badge-primary"><span class="dot-pulse"></span> AgriSmart Fusion™</span>
      <span class="badge badge-accent">IoT Sensors</span>
      <span class="badge badge-sky">Live Market Data</span>
      <span class="badge">Climate Resilience</span>
    </div>
  </article>
</div>
""", unsafe_allow_html=True)

    col_login, col_spacer = st.columns([1, 1])
    with col_login:
        login_tab, signup_tab = st.tabs(["🔐 Sign In", "✨ Create Account"])

        with login_tab:
            username = st.text_input("Username", key="login_user", placeholder="Enter username")
            password = st.text_input("Password", type="password", key="login_pass", placeholder="Enter password")
            if st.button("Sign In →", use_container_width=True):
                users_df = load_users()
                user_row = users_df[
                    (users_df["username"] == username)
                    & (users_df["password"] == password)
                ]

                if username in USER_CREDENTIALS and USER_CREDENTIALS[username] == password:
                    valid = True
                elif not user_row.empty:
                    valid = True
                else:
                    valid = False

                if valid:
                    st.session_state.logged_in = True
                    st.session_state.username = username
                    log_activity(username, "LOGIN", "Login", "User logged in")
                    st.toast(f"Welcome back, {username}! 🌾")
                    time.sleep(0.4)
                    st.rerun()
                else:
                    st.error("Invalid credentials. Please try again.")
                    log_activity(
                        username if username else "unknown",
                        "LOGIN_FAILED", "Login", "Failed login attempt",
                    )

        with signup_tab:
            email = st.text_input("Email", placeholder="your@email.com")
            new_user = st.text_input("Username", placeholder="Choose a username")
            new_pass = st.text_input("Password", type="password", placeholder="Min 8 chars, incl. uppercase, number, symbol")

            if st.button("Create Account →", use_container_width=True):
                valid, msg = is_strong_password(new_pass)
                if not valid:
                    st.error(msg)
                else:
                    success, err = save_user(email, new_user, new_pass)
                    if success:
                        st.success("Account created! You can now sign in.")
                    else:
                        st.error(err)

    return False

if not login_system():
    st.stop()

# ============================================================
# 5. TRANSLATIONS (COMPLETE)
# ============================================================

lang = st.sidebar.selectbox(
    "🌐 Language", ["English", "தமிழ்"]
)

T = {
    "Home": {"English": "Home", "தமிழ்": "முகப்பு"},
    "Dashboard": {"English": "Dashboard", "தமிழ்": "டாஷ்போர்டு"},
    "Algorithm": {"English": "Algorithm", "தமிழ்": "அல்காரிதம்"},
    "Testing": {"English": "Testing", "தமிழ்": "சோதனை"},
    "RealTime_Sensor": {"English": "Sensor Data (Simulated)", "தமிழ்": "சென்சார் தரவு (சிமுலேடட்)"},
    "Advanced_Options": {"English": "Advanced Options", "தமிழ்": "மேம்பட்ட விருப்பங்கள்"},
    "User_Activity": {"English": "User Activity", "தமிழ்": "பயனர் செயல்பாடு"},
    "Logout": {"English": "Logout", "தமிழ்": "வெளியேறு"},
    "Dataset_Analysis": {"English": "Dataset Analysis", "தமிழ்": "தரவுத்தொகுப்பு பகுப்பாய்வு"},
    "WelcomeTitle": {
        "English": "Welcome to AgriSmart",
        "தமிழ்": "பயிர் பரிந்துரை அமைப்புக்கு வரவேற்கிறோம்",
    },
    "WelcomeText": {
        "English": "This system uses Machine Learning and sensor data to recommend the most suitable crop based on soil and weather conditions.",
        "தமிழ்": "இந்த அமைப்பு மண் மற்றும் வானிலை நிலைமைகளை அடிப்படையாகக் கொண்டு, பொருத்தமான பயிரை பரிந்துரைக்க இயந்திரக் கற்றல் மற்றும் சென்சார் தரவை பயன்படுத்துகிறது.",
    },
    "GoToTesting": {
        "English": "Use the Testing page to try predictions, or Crop Details to see guidelines.",
        "தமிழ்": "சோதனை பக்கத்தில் கணிப்புகளை முயற்சிக்கவும், அல்லது பயிர் விவரங்கள் பக்கத்தில் வழிகாட்டுதல்களைப் பார்க்கவும்.",
    },
    "AlgorithmTitle": {
        "English": "Algorithm Details & Comparison",
        "தமிழ்": "அல்காரிதம் விவரங்கள் & ஒப்பீடு",
    },
    "TestingTitle": {
        "English": "Crop Prediction System",
        "தமிழ்": "பயிர் கணிப்பு அமைப்பு",
    },
    "InputInstruction": {
        "English": "Set soil nutrients and weather conditions:",
        "தமிழ்": "மண் ஊட்டச்சத்துகள் மற்றும் வானிலை நிலைகளை அமைக்கவும்:",
    },
    "SelectAlgorithm": {
        "English": "Select Algorithm",
        "தமிழ்": "அல்காரிதத்தை தேர்வு செய்யவும்",
    },
    "PredictButton": {
        "English": "Predict Crop",
        "தமிழ்": "பயிரை கணிக்கவும்",
    },
    "PredictionResult": {
        "English": "Recommended Crop using",
        "தமிழ்": "பரிந்துரைக்கப்படும் பயிர் -",
    },
    "Accuracy": {"English": "Accuracy", "தமிழ்": "துல்லியம்"},
    "Precision": {"English": "Precision", "தமிழ்": "துல்லியம்"},
    "Recall": {"English": "Recall", "தமிழ்": "நினைவு"},
    "F1_Score": {"English": "F1-Score", "தமிழ்": "எஃப்1-ஸ்கோர்"},
    "Confusion_Matrix": {"English": "Confusion Matrix", "தமிழ்": "குழப்ப அணி"},
    "Feature_Importance": {
        "English": "Feature Importance",
        "தமிழ்": "அம்ச முக்கியத்துவம்",
    },
    "Crop_Distribution": {"English": "Crop Distribution", "தமிழ்": "பயிர் விநியோகம்"},
    "Model_Performance": {
        "English": "Model Performance",
        "தமிழ்": "மாதிரி செயல்திறன்",
    },
    "Save_Model": {"English": "Save Model", "தமிழ்": "மாதிரியை சேமிக்கவும்"},
    "Load_Model": {"English": "Load Model", "தமிழ்": "மாதிரியை ஏற்றவும்"},
    "Model_Saved": {
        "English": "Model saved successfully!",
        "தமிழ்": "மாதிரி வெற்றிகரமாக சேமிக்கப்பட்டது!",
    },
    "Select_Crop_Guide": {
        "English": "Select a Crop for guidelines",
        "தமிழ்": "வழிகாட்டுதல்களுக்கு ஒரு பயிரைத் தேர்ந்தெடுக்கவும்",
    },
    "Guidelines_Header": {
        "English": "Cultivation Guidelines",
        "தமிழ்": "சாகுபடி வழிகாட்டுதல்கள்",
    },
    "Season": {"English": "Growing Season", "தமிழ்": "வளரும் பருவம்"},
    "Growth_Period": {"English": "Growth Period", "தமிழ்": "வளர்ச்சி காலம்"},
    "Weather_Alerts": {"English": "Weather & Alerts", "தமிழ்": "வானிலை மற்றும் எச்சரிக்கைகள்"},
    "Community_Learning": {"English": "Community & Learning", "தமிழ்": "சமூகம் மற்றும் கற்றல்"},
    "Crop_Details": {"English": "Crop Details", "தமிழ்": "பயிர் விவரங்கள்"},
    "Market_Prices": {"English": "Market Prices", "தமிழ்": "சந்தை விலைகள்"},
    "Yield_History": {"English": "Yield History", "தமிழ்": "மகசூல் வரலாறு"},
    "Field_Management": {"English": "Field Management", "தமிழ்": "வயல் மேலாண்மை"},
    "Temperature": {"English": "Temperature", "தமிழ்": "வெப்பநிலை"},
    "Humidity": {"English": "Humidity", "தமிழ்": "ஈரப்பதம்"},
    "Soil_Moisture": {"English": "Soil Moisture", "தமிழ்": "மண் ஈரப்பதம்"},
    "Rainfall": {"English": "Rainfall", "தமிழ்": "மழைப்பொழிவு"},
    "Soil_pH": {"English": "Soil pH", "தமிழ்": "மண் pH"},
    "Nitrogen": {"English": "Nitrogen (N)", "தமிழ்": "நைட்ரஜன் (N)"},
    "Phosphorus": {"English": "Phosphorus (P)", "தமிழ்": "பாஸ்பரஸ் (P)"},
    "Potassium": {"English": "Potassium (K)", "தமிழ்": "பொட்டாசியம் (K)"},
    "Soil_Nutrients": {"English": "Soil Nutrients", "தமிழ்": "மண் ஊட்டச்சத்துகள்"},
    "Weather_Conditions": {"English": "Weather Conditions", "தமிழ்": "வானிலை நிலைமைகள்"},
    "Top_Recommendations": {"English": "Top 3 Recommended Crops", "தமிழ்": "முதல் 3 பரிந்துரைக்கப்படும் பயிர்கள்"},
    "Get_Weather": {"English": "Get Weather Data", "தமிழ்": "வானிலை தரவைப் பெறுங்கள்"},
    "Current_Location": {"English": "Current Location", "தமிழ்": "தற்போதைய இடம்"},
    "Latitude": {"English": "Latitude", "தமிழ்": "அட்சரேகை"},
    "Longitude": {"English": "Longitude", "தமிழ்": "தீர்க்கரேகை"},
    "Precipitation": {"English": "Precipitation", "தமிழ்": "மழைப்பொழிவு"},
    "Wind_Speed": {"English": "Wind Speed", "தமிழ்": "காற்றின் வேகம்"},
    "Fetch_Market_Prices": {"English": "Fetch Market Prices", "தமிழ்": "சந்தை விலைகளைப் பெறுங்கள்"},
    "Select_Crop": {"English": "Select Crop", "தமிழ்": "பயிரைத் தேர்ந்தெடுக்கவும்"},
    "Select_State": {"English": "Select State", "தமிழ்": "மாநிலத்தைத் தேர்ந்தெடுக்கவும்"},
    "Select_Date": {"English": "Select Date", "தமிழ்": "தேதியைத் தேர்ந்தெடுக்கவும்"},
    "Number_of_Records": {"English": "Number of Records", "தமிழ்": "பதிவுகளின் எண்ணிக்கை"},
    "Advanced_Filters": {"English": "Advanced Filters", "தமிழ்": "மேம்பட்ட வடிப்பான்கள்"},
    "District": {"English": "District", "தமிழ்": "மாவட்டம்"},
    "Market": {"English": "Market", "தமிழ்": "சந்தை"},
    "Commodity": {"English": "Commodity", "தமிழ்": "விளைபொருள்"},
    "Variety": {"English": "Variety", "தமிழ்": "வகை"},
    "Grade": {"English": "Grade", "தமிழ்": "தரம்"},
    "Arrival_Date": {"English": "Arrival Date", "தமிழ்": "வரும் தேதி"},
    "Min_Price": {"English": "Min Price", "தமிழ்": "குறைந்த விலை"},
    "Max_Price": {"English": "Max Price", "தமிழ்": "அதிக விலை"},
    "Modal_Price": {"English": "Modal Price", "தமிழ்": "பொது விலை"},
    "Average_Price": {"English": "Average Price", "தமிழ்": "சராசரி விலை"},
    "Highest_Price": {"English": "Highest Price", "தமிழ்": "அதிகபட்ச விலை"},
    "Lowest_Price": {"English": "Lowest Price", "தமிழ்": "குறைந்தபட்ச விலை"},
    "Download_Market_Data": {"English": "Download Market Data (CSV)", "தமிழ்": "சந்தை தரவை பதிவிறக்கு (CSV)"},
    "Historical_Yield_Management": {"English": "Historical Yield Management", "தமிழ்": "வரலாற்று மகசூல் மேலாண்மை"},
    "Upload_Yield_Data": {"English": "Upload yield_history.xlsx / csv", "தமிழ்": "மகசூல் வரலாறு.xlsx / csv பதிவேற்று"},
    "Field_Name": {"English": "Field name", "தமிழ்": "வயல் பெயர்"},
    "Crop_Name": {"English": "Crop", "தமிழ்": "பயிர்"},
    "Year": {"English": "Year", "தமிழ்": "ஆண்டு"},
    "Yield_t_ha": {"English": "Yield (t/ha)", "தமிழ்": "மகசூல் (t/ha)"},
    "Add_Record": {"English": "Add record", "தமிழ்": "பதிவைச் சேர்க்கவும்"},
    "Your_Yield_History": {"English": "Your Yield History", "தமிழ்": "உங்கள் மகசூல் வரலாறு"},
    "Yield_Trend_Over_Years": {"English": "Yield Trend Over Years", "தமிழ்": "ஆண்டுகளில் மகசூல் போக்கு"},
    "Community_Forum": {"English": "Community Forum", "தமிழ்": "சமூக மன்றம்"},
    "Learning_Resources": {"English": "Learning Resources", "தமிழ்": "கற்றல் வளங்கள்"},
    "Topic_Title": {"English": "Topic / Title", "தமிழ்": "தலைப்பு / பொருள்"},
    "Message_Question": {"English": "Message / Question", "தமிழ்": "செய்தி / கேள்வி"},
    "Post": {"English": "Post", "தமிழ்": "இடுகை"},
    "Recent_Posts": {"English": "Recent Posts", "தமிழ்": "சமீபத்திய இடுகைகள்"},
    "Educational_Resources": {"English": "Educational Resources", "தமிழ்": "கல்வி வளங்கள்"},
    "Topics": {"English": "Topics", "தமிழ்": "தலைப்புகள்"},
    "Simple_Rules_of_Thumb": {"English": "Simple rules-of-thumb", "தமிழ்": "எளிய வழிகாட்டுதல்கள்"},
    "Live_Sensor_Values": {"English": "Simulated Sensor Values", "தமிழ்": "சிமுலேடட் சென்சார் மதிப்புகள்"},
    "Auto_Prediction": {"English": "Auto Prediction (Fusion Model)", "தமிழ்": "தானியங்கி கணிப்பு (Fusion மாதிரி)"},
    "Fertilization_Irrigation_hints": {"English": "Fertilization & Irrigation hints", "தமிழ்": "உரமிடுதல் மற்றும் பாசன குறிப்புகள்"},
    "Model_Insights": {"English": "Model Insights", "தமிழ்": "மாதிரி நுண்ணறிவுகள்"},
    "Model_Management": {"English": "Model Management", "தமிழ்": "மாதிரி மேலாண்மை"},
    "Save_Inspect_Models": {"English": "Save / Inspect Models", "தமிழ்": "மாதிரிகளை சேமிக்கவும் / ஆய்வு செய்யவும்"},
    "Dataset_Summary": {"English": "Dataset Summary", "தமிழ்": "தரவுத்தொகுப்பு சுருக்கம்"},
    "Correlation_Matrix": {"English": "Correlation Matrix", "தமிழ்": "தொடர்பு அணி"},
    "Cache_System_Settings": {"English": "Cache and System Settings", "தமிழ்": "கேச் மற்றும் கணினி அமைப்புகள்"},
    "Clear_All_Caches": {"English": "Clear All Caches", "தமிழ்": "அனைத்து கேச்களையும் அழிக்கவும்"},
    "Your_Activities": {"English": "Your Activities", "தமிழ்": "உங்கள் செயல்பாடுகள்"},
    "First_Activity": {"English": "First Activity", "தமிழ்": "முதல் செயல்பாடு"},
    "Last_Activity": {"English": "Last Activity", "தமிழ்": "கடைசி செயல்பாடு"},
    "Activity_Patterns": {"English": "Activity Patterns", "தமிழ்": "செயல்பாட்டு முறைகள்"},
    "Actions": {"English": "Actions", "தமிழ்": "செயல்கள்"},
    "Pages_Visited": {"English": "Pages Visited", "தமிழ்": "பார்வையிடப்பட்ட பக்கங்கள்"},
    "Admin_View_All_Users": {"English": "Admin View – All Users", "தமிழ்": "நிர்வாகி பார்வை - அனைத்து பயனர்களும்"},
    "Download_Activity_CSV": {"English": "Download Activity CSV", "தமிழ்": "செயல்பாடு CSV பதிவிறக்கு"},
    "Use_Current_Location": {"English": "Use My Current Location", "தமிழ்": "என் தற்போதைய இடத்தைப் பயன்படுத்தவும்"},
    "Enter_Coordinates_Manually": {"English": "Enter coordinates manually", "தமிழ்": "ஆயங்களை கைமுறையாக உள்ளிடவும்"},
    "Select_Field_Location_Map": {"English": "Select Field Location on Map", "தமிழ்": "வரைபடத்தில் வயல் இருப்பிடத்தைத் தேர்ந்தெடுக்கவும்"},
    "Selected_Location": {"English": "Selected Location", "தமிழ்": "தேர்ந்தெடுக்கப்பட்ட இடம்"},
    "Coordinates": {"English": "Coordinates", "தமிழ்": "ஆயங்கள்"},
    "Address": {"English": "Address", "தமிழ்": "முகவரி"},
    "Save_Field_Details": {"English": "Save Field Details", "தமிழ்": "வயல் விவரங்களை சேமிக்கவும்"},
    "Area_hectares": {"English": "Area (hectares)", "தமிழ்": "பரப்பளவு (ஹெக்டேர்)"},
    "Crop_History": {"English": "Crop History (optional)", "தமிழ்": "பயிர் வரலாறு (விரும்பினால்)"},
    "Your_Saved_Fields": {"English": "Your Saved Fields", "தமிழ்": "உங்கள் சேமிக்கப்பட்ட வயல்கள்"},
    "All_Fields_on_Map": {"English": "All Fields on Map", "தமிழ்": "வரைபடத்தில் அனைத்து வயல்களும்"},
    "Technology_Stack": {"English": "Technology Stack", "தமிழ்": "தொழில்நுட்ப ஸ்டாக்"},
    "Key_Benefits": {"English": "Key Benefits", "தமிழ்": "முக்கிய நன்மைகள்"},
    "Getting_Started": {"English": "Getting Started", "தமிழ்": "தொடங்குதல்"},
    "Dataset_Snapshot": {"English": "Dataset Snapshot", "தமிழ்": "தரவுத்தொகுப்பு பதிவு"},
    "Total_Samples": {"English": "Total Samples", "தமிழ்": "மொத்த மாதிரிகள்"},
    "Unique_Crops": {"English": "Unique Crops", "தமிழ்": "தனித்துவமான பயிர்கள்"},
    "Features": {"English": "Features", "தமிழ்": "அம்சங்கள்"},
    "Crops_in_Knowledge_Base": {"English": "Crops in Knowledge Base", "தமிழ்": "அறிவுத் தளத்தில் பயிர்கள்"},
    "Preview_Dataset": {"English": "Preview Dataset (First 10 Rows)", "தமிழ்": "தரவுத்தொகுப்பு முன்னோட்டம் (முதல் 10 வரிசைகள்)"},
    "Overview": {"English": "Overview", "தமிழ்": "மேலோட்டம்"},
    "Feature_Analysis": {"English": "Feature Analysis", "தமிழ்": "அம்ச பகுப்பாய்வு"},
    "Crop_Analytics": {"English": "Crop Analytics", "தமிழ்": "பயிர் பகுப்பாய்வு"},
    "Training_Samples": {"English": "Training Samples", "தமிழ்": "பயிற்சி மாதிரிகள்"},
    "Test_Samples": {"English": "Test Samples", "தமிழ்": "சோதனை மாதிரிகள்"},
    "Model_Actions": {"English": "Model Actions", "தமிழ்": "மாதிரி செயல்கள்"},
    "About_Crop": {"English": "About", "தமிழ்": "பற்றி"},
    "Weather": {"English": "Weather", "தமிழ்": "வானிலை"},
    "Soil": {"English": "Soil", "தமிழ்": "மண்"},
    "Planting_Sowing": {"English": "Planting / Sowing", "தமிழ்": "நடவு / விதைத்தல்"},
    "Water_Management": {"English": "Water Management", "தமிழ்": "நீர் மேலாண்மை"},
    "Harvesting": {"English": "Harvesting", "தமிழ்": "அறுவடை"},
    "Yield_Post_harvest": {"English": "Yield & Post-harvest", "தமிழ்": "மகசூல் மற்றும் அறுவடைக்குப் பிந்தைய"},
    "Real_time_Weather_Location": {"English": "Real-time Weather with Location", "தமிழ்": "இருப்பிடத்துடன் நிகழ்நேர வானிலை"},
    "Next_24_Hours_Forecast": {"English": "Next 24 Hours Forecast", "தமிழ்": "அடுத்த 24 மணி நேர முன்னறிவிப்பு"},
    "Temperature_Forecast": {"English": "Temperature Forecast", "தமிழ்": "வெப்பநிலை முன்னறிவிப்பு"},
    "Live_Market_Prices": {"English": "Live Market Prices from Government API", "தமிழ்": "அரசு API இலிருந்து நேரடி சந்தை விலைகள்"},
    "Filter_Options": {"English": "Filter Options", "தமிழ்": "வடிப்பான் விருப்பங்கள்"},
    "Price_Summary": {"English": "Price Summary", "தமிழ்": "விலை சுருக்கம்"},
    "Market_Price_Details": {"English": "Market Price Details", "தமிழ்": "சந்தை விலை விவரங்கள்"},
    "Price_Analysis": {"English": "Price Analysis", "தமிழ்": "விலை பகுப்பாய்வு"},
    "Price_Distribution_by_Crop": {"English": "Price Distribution by Crop", "தமிழ்": "பயிர் வாரியாக விலை பரவல்"},
    "Top_10_Markets_by_Price": {"English": "Top 10 Markets by Price", "தமிழ்": "விலை வாரியாக முதல் 10 சந்தைகள்"},
    "System_Overview": {"English": "System Overview", "தமிழ்": "கணினி மேலோட்டம்"},
    "Key_Features_of_AgriSmart": {"English": "Key Features of AgriSmart", "தமிழ்": "AgriSmart இன் முக்கிய அம்சங்கள்"},
    "XGBoost_Powered_Prediction": {"English": "Fusion Model Powered Prediction", "தமிழ்": "Fusion மாதிரி இயக்கப்பட்ட கணிப்பு"},
    "Real_time_IoT_Integration": {"English": "Simulated IoT Integration", "தமிழ்": "சிமுலேடட் IoT ஒருங்கிணைப்பு"},
    "Weather_Market_Intelligence": {"English": "Weather & Market Intelligence", "தமிழ்": "வானிலை மற்றும் சந்தை நுண்ணறிவு"},
    "Increased_Yield": {"English": "Increased Yield", "தமிழ்": "அதிகரித்த மகசூல்"},
    "Cost_Reduction": {"English": "Cost Reduction", "தமிழ்": "செலவு குறைப்பு"},
    "Risk_Management": {"English": "Risk Management", "தமிழ்": "இடர் மேலாண்மை"},
    "Market_Advantage": {"English": "Market Advantage", "தமிழ்": "சந்தை நன்மை"},
    "Knowledge_Sharing": {"English": "Knowledge Sharing", "தமிழ்": "அறிவு பகிர்வு"},
    "Test_Crop_Prediction": {"English": "Test Crop Prediction", "தமிழ்": "பயிர் கணிப்பை சோதிக்கவும்"},
    "Add_Your_Fields": {"English": "Add Your Fields", "தமிழ்": "உங்கள் வயல்களைச் சேர்க்கவும்"},
    "Monitor_Learn": {"English": "Monitor & Learn", "தமிழ்": "கண்காணித்தல் மற்றும் கற்றல்"},
    "What_is_XGBoost": {"English": "What is the Fusion Model?", "தமிழ்": "Fusion மாதிரி என்றால் என்ன?"},
    "Ensemble_Method": {"English": "Ensemble Method", "தமிழ்": "என்செம்பிள் முறை"},
    "Gradient_Boosting": {"English": "Gradient Boosting", "தமிழ்": "கிரேடியண்ட் பூஸ்டிங்"},
    "Regularization": {"English": "Regularization", "தமிழ்": "ஒழுங்குமுறை"},
    "Parallel_Processing": {"English": "Parallel Processing", "தமிழ்": "இணை செயலாக்கம்"},
    "Handling_Missing_Values": {"English": "Handling Missing Values", "தமிழ்": "விடுபட்ட மதிப்புகளைக் கையாளுதல்"},
    "Feature_Importance_metric": {"English": "Feature Importance", "தமிழ்": "அம்ச முக்கியத்துவம்"},
    "Why_XGBoost_for_Crop_Prediction": {"English": "Why Fusion Model for Crop Prediction?", "தமிழ்": "பயிர் கணிப்புக்கு ஏன் Fusion மாதிரி?"},
    "Handles_mixed_data_types": {"English": "Handles mixed data types well", "தமிழ்": "கலந்த தரவு வகைகளை நன்றாகக் கையாள்கிறது"},
    "Robust_to_outliers": {"English": "Robust to outliers in sensor data", "தமிழ்": "சென்சார் தரவில் உள்ள அவுட்லையர்களுக்கு வலிமையானது"},
    "Works_well_with_datasets": {"English": "Works well with small to medium datasets", "தமிழ்": "சிறிய முதல் நடுத்தர தரவுத்தொகுப்புகளுடன் நன்றாக வேலை செய்கிறது"},
    "Produces_interpretable_results": {"English": "Produces highly interpretable results", "தமிழ்": "மிகவும் விளக்கக்கூடிய முடிவுகளை உருவாக்குகிறது"},
    "Model_Architecture_Benefits": {"English": "Model Architecture & Benefits", "தமிழ்": "மாதிரி கட்டமைப்பு மற்றும் நன்மைகள்"},
    "Model_Architecture": {"English": "Model Architecture", "தமிழ்": "மாதிரி கட்டமைப்பு"},
    "Key_Parameters_Used": {"English": "Key Parameters Used", "தமிழ்": "பயன்படுத்தப்பட்ட முக்கிய அளவுருக்கள்"},
    "Parameter": {"English": "Parameter", "தமிழ்": "அளவுரு"},
    "Value": {"English": "Value", "தமிழ்": "மதிப்பு"},
    "Purpose": {"English": "Purpose", "தமிழ்": "நோக்கம்"},
    "Number_of_boosting_trees": {"English": "Number of boosting trees", "தமிழ்": "பூஸ்டிங் மரங்களின் எண்ணிக்கை"},
    "Controls_tree_complexity": {"English": "Controls tree complexity", "தமிழ்": "மர சிக்கலான தன்மையை கட்டுப்படுத்துகிறது"},
    "Step_size_shrinkage": {"English": "Step size shrinkage", "தமிழ்": "படி அளவு சுருக்கம்"},
    "Fraction_of_samples_used_per_tree": {"English": "Fraction of samples used per tree", "தமிழ்": "ஒரு மரத்திற்கு பயன்படுத்தப்பட்ட மாதிரிகளின் பின்னம்"},
    "Advantages_for_Agriculture": {"English": "Advantages for Agriculture", "தமிழ்": "விவசாயத்திற்கான நன்மைகள்"},
    "High_Accuracy": {"English": "High Accuracy", "தமிழ்": "உயர் துல்லியம்"},
    "Fast_Predictions": {"English": "Fast Predictions", "தமிழ்": "வேகமான கணிப்புகள்"},
    "Robustness": {"English": "Robustness", "தமிழ்": "வலிமை"},
    "Interpretability": {"English": "Interpretability", "தமிழ்": "விளக்கக்கூடிய தன்மை"},
    "Consistently_outperforms_traditional_algorithms": {"English": "Consistently outperforms traditional algorithms", "தமிழ்": "பாரம்பரிய வழிமுறைகளை விட தொடர்ந்து சிறப்பாக செயல்படுகிறது"},
    "Real_time_suitable_for_IoT_sensor_data": {"English": "Real-time suitable for IoT sensor data", "தமிழ்": "IoT சென்சார் தரவுகளுக்கு நிகழ்நேரம் பொருத்தமானது"},
    "Handles_noisy_sensor_readings_well": {"English": "Handles noisy sensor readings well", "தமிழ்": "சத்தமுள்ள சென்சார் வாசிப்புகளை நன்றாக கையாளுகிறது"},
    "Clear_feature_importance_for_decision_making": {"English": "Clear feature importance for decision making", "தமிழ்": "முடிவெடுப்பதற்கான தெளிவான அம்ச முக்கியத்துவம்"},
    "Simple_Local_Forum": {"English": "Simple Local Forum", "தமிழ்": "எளிய உள்ளூர் மன்றம்"},
    "Sustainable_crop_rotation": {"English": "Sustainable crop rotation", "தமிழ்": "நிலையான பயிர் சுழற்சி"},
    "Integrated_Nutrient_Management": {"English": "Integrated Nutrient Management (INM)", "தமிழ்": "ஒருங்கிணைந்த ஊட்டச்சத்து மேலாண்மை (INM)"},
    "Drip_sprinkler_irrigation_basics": {"English": "Drip and sprinkler irrigation basics", "தமிழ்": "டிரிப் மற்றும் தெளிப்பு பாசன அடிப்படைகள்"},
    "Using_IoT_sensors_in_fields": {"English": "Using IoT sensors in fields", "தமிழ்": "வயல்களில் IoT சென்சார்களைப் பயன்படுத்துதல்"},
    "Safe_pesticide_use_and_IPM": {"English": "Safe pesticide use and IPM", "தமிழ்": "பாதுகாப்பான பூச்சிக்கொல்லி பயன்பாடு மற்றும் IPM"},
    "Do_not_repeat_same_crop": {"English": "Do not repeat the same crop on the same field season after season.", "தமிழ்": "அதே பருவத்தில் அதே வயலில் அதே பயிரை மீண்டும் செய்யாதீர்கள்."},
    "Alternate_cereals_legumes_oilseeds": {"English": "Alternate cereals → legumes → oilseeds to keep soil healthy.", "தமிழ்": "மண்ணை ஆரோக்கியமாக வைத்திருக்க தானியங்கள் → பருப்பு வகைகள் → எண்ணெய் வித்துகளை மாற்றி மாற்றி பயிரிடுங்கள்."},
    "Split_fertilizer_doses": {"English": "Split fertilizer doses – do not apply all nitrogen at once.", "தமிழ்": "உரங்களை பிரித்து கொடுக்கவும் – அனைத்து நைட்ரஜனையும் ஒரே நேரத்தில் கொடுக்காதீர்கள்."},
    "Use_organic_matter": {"English": "Use organic matter (FYM, compost) at least once a year.", "தமிழ்": "ஆண்டிற்கு ஒருமுறையாவது கரிமப் பொருட்களை (FYM, கம்போஸ்ட்) பயன்படுத்தவும்."},
    "Check_soil_pH_every_2_3_years": {"English": "Check soil pH every 2–3 years and correct if needed.", "தமிழ்": "2-3 ஆண்டுகளுக்கு ஒருமுறை மண் pH ஐ சரிபார்க்கவும், தேவைப்பட்டால் சரிசெய்யவும்."},
    "ThingSpeak_Configuration": {"English": "ThingSpeak Configuration", "தமிழ்": "ThingSpeak உள்ளமைப்பு"},
    "Channel_ID": {"English": "Channel ID", "தமிழ்": "சேனல் ஐடி"},
    "Read_API_Key": {"English": "Read API Key", "தமிழ்": "படிக்க API விசை"},
    "Fetch_Latest_Sensor_Data": {"English": "Fetch Latest Sensor Data (Simulated)", "தமிழ்": "சமீபத்திய சென்சார் தரவைப் பெறுங்கள் (சிமுலேடட்)"},
    "Connect_to_IoT_channel": {"English": "Connect to IoT channel and reading sensors...", "தமிழ்": "IoT சேனலுடன் இணைத்து சென்சார்களை வாசிக்கிறது..."},
    "Live_Sensor_Values_display": {"English": "Simulated Sensor Values", "தமிழ்": "சிமுலேடட் சென்சார் மதிப்புகள்"},
    "Last_updated": {"English": "Last updated", "தமிழ்": "கடைசியாக புதுப்பிக்கப்பட்டது"},
    "Auto_Prediction_Fusion": {"English": "Auto Prediction (Fusion Model)", "தமிழ்": "தானியங்கி கணிப்பு (Fusion மாதிரி)"},
    "Recommended_Crop_Fusion": {"English": "Recommended Crop using Fusion Model:", "தமிழ்": "Fusion மாதிரி பயன்படுத்தி பரிந்துரைக்கப்பட்ட பயிர்:"},
    "Real_time_Fusion_recommendation": {"English": "Real-time Fusion recommendation:", "தமிழ்": "நிகழ்நேர Fusion பரிந்துரை:"},
    "Fertilization_Irrigation_hints_display": {"English": "Fertilization & Irrigation hints", "தமிழ்": "உரமிடுதல் மற்றும் பாசன குறிப்புகள்"},
    "Fusion_Model_Insights": {"English": "Fusion Model Insights", "தமிழ்": "Fusion மாதிரி நுண்ணறிவுகள்"},
    "Data_Analysis": {"English": "Data Analysis", "தமிழ்": "தரவு பகுப்பாய்வு"},
    "System": {"English": "System", "தமிழ்": "கணினி"},
    "No_activities_logged_yet": {"English": "No activities logged yet.", "தமிழ்": "இன்னும் எந்த செயல்பாடுகளும் பதிவு செய்யப்படவில்லை."},
    "Admin_View_All_Users_display": {"English": "Admin View – All Users", "தமிழ்": "நிர்வாகி பார்வை - அனைத்து பயனர்களும்"},
    "AgriSmart_Footer": {"English": "AgriSmart - ML + IoT Crop Decision Support", "தமிழ்": "AgriSmart - ML + IoT பயிர் முடிவெடுப்பு ஆதரவு"},
    "User": {"English": "User", "தமிழ்": "பயனர்"},
    "Cross_Validation": {"English": "Cross-Validation", "தமிழ்": "குறுக்கு சரிபார்ப்பு"},
    "CV_Scores": {"English": "CV Scores", "தமிழ்": "சிவி மதிப்பெண்கள்"},
    "Model_Configuration": {"English": "Model Configuration", "தமிழ்": "மாதிரி உள்ளமைப்பு"},
    "Dataset_Source": {"English": "Dataset Source", "தமிழ்": "தரவுத்தொகுப்பு மூல"},
    "Evaluation_Metrics": {"English": "Evaluation Metrics", "தமிழ்": "மதிப்பீட்டு அளவுகோல்கள்"},
    "Market_Weight": {"English": "Market Weight", "தமிழ்": "சந்தை எடை"},
    "Final_Score": {"English": "Final Score", "தமிழ்": "இறுதி மதிப்பெண்"},
    "ML_Score": {"English": "ML Score", "தமிழ்": "எம்.எல் மதிப்பெண்"},
    "AgriSmart_Fusion": {
        "English": "AgriSmart Fusion™ (Next-Gen Ensemble)",
        "தமிழ்": "AgriSmart Fusion™ (அடுத்த தலைமுறை கூட்டு வழிமுறை)"
    },
    "Select location method": {"English": "Select location method", "தமிழ்": "இருப்பிட முறையை தேர்ந்தெடுக்கவும்"},
    "Fetching weather data": {"English": "Fetching weather data", "தமிழ்": "வானிலை தரவை பெறுகிறது"},
}

def tr(key: str) -> str:
    return T.get(key, {}).get(lang, key)

# ============================================================
# 6. SIDEBAR (Premium Design)
# ============================================================

with st.sidebar:
    st.markdown(f"""
<div class="sidebar-logo">
  <img src="{APP_LOGO_URL}" class="sidebar-logo-img" alt="logo"/>
  <div>
    <div class="sidebar-logo-title">AgriSmart</div>
    <div class="sidebar-logo-sub">AI + IoT Platform</div>
  </div>
</div>
""", unsafe_allow_html=True)

    st.markdown("---")

    st.markdown(f"""
<div style="background:var(--glass);border:1px solid var(--border);border-radius:var(--radius-md);
            padding:12px 14px;margin-bottom:12px;">
  <div style="font-size:0.72rem;color:var(--text-muted);text-transform:uppercase;
              letter-spacing:0.08em;margin-bottom:4px;">Logged in as</div>
  <div style="font-weight:700;color:var(--text-primary);font-size:0.9rem;">
    👤 {st.session_state.username}</div>
  <div style="font-size:0.72rem;color:var(--text-muted);margin-top:2px;">
    {datetime.now().strftime("%b %d, %Y · %H:%M")}</div>
</div>
""", unsafe_allow_html=True)

    if st.button(f"🚪 {tr('Logout')}", use_container_width=True):
        log_activity(st.session_state.username, "LOGOUT", "System", "User logged out")
        st.session_state.logged_in = False
        st.session_state.username = None
        st.rerun()

    st.markdown('<span class="nav-label">Navigation</span>', unsafe_allow_html=True)

# ============================================================
# 7. NAVIGATION
# ============================================================

if "page" not in st.session_state:
    st.session_state.page = tr("Home")

def nav_button(label, key_suffix=""):
    if st.sidebar.button(label, use_container_width=True, key=f"nav_{label}_{key_suffix}"):
        st.session_state.page = label
        log_activity(st.session_state.username, "NAVIGATE", label, f"Navigate to {label}")

nav_button("🏠 " + tr("Home"), "home")
nav_button("📊 " + tr("Dashboard"), "dashboard")
nav_button("📈 " + tr("Dataset_Analysis"), "dataset_analysis")
nav_button("🤖 " + tr("Algorithm"), "algorithm")
nav_button("🧪 " + tr("Testing"), "testing")
nav_button("🌾 " + tr("Crop_Details"), "crop_details")
nav_button("🌤️ " + tr("Weather_Alerts"), "weather_alerts")
nav_button("👥 " + tr("Community_Learning"), "community_learning")
nav_button("📡 " + tr("RealTime_Sensor"), "realtime_sensor")
nav_button("🛡️ Climate-Resilient", "climate_resilient")
nav_button("🧠 Agri Decision Intelligence", "decision_intelligence")
nav_button("⚙️ " + tr("Advanced_Options"), "advanced_options")
nav_button("📈 " + tr("User_Activity"), "user_activity")
nav_button("🚀 System Flow", "system_flow")

page = st.session_state.page

# ============================================================
# 8. CROP KNOWLEDGE BASE (unchanged)
# ============================================================

crop_data = {
    "rice": {
        "image": "https://images.unsplash.com/photo-1527576539890-dfa815648363?w=800&h=600&fit=crop",
        "benefits": {"English": "Main staple crop rich in carbohydrates; supports food security. Good source of B vitamins and minerals.",
                     "தமிழ்": "முக்கிய நெல் பயிர்; கார்போஹைட்ரேட்டுகள் நிறைந்தது; உணவு பாதுகாப்பை ஆதரிக்கிறது."},
        "weather": {"English": "Hot and humid, 20–38°C; heavy rainfall regions.",
                    "தமிழ்": "சூடான மற்றும் ஈரப்பதமான, 20–38°C; அதிக மழைப்பொழிவு பகுதிகள்."},
        "soil": {"English": "Clayey or loamy soil with good water retention. pH 5.5-7.0.",
                 "தமிழ்": "நீர் தங்கும் தன்மை கொண்ட களிமண் அல்லது வண்டல் மண்."},
        "planting": {"English": "Transplanting or broadcasting in puddled fields (June–July).",
                     "தமிழ்": "நெல் வயல்களில் நாற்று நடுதல் அல்லது விதைத்தல் (ஜூன்–ஜூலை)."},
        "water": {"English": "2-5cm standing water throughout growth. Critical at tillering and flowering.",
                  "தமிழ்": "வளர்ச்சி காலத்தில் 2-5செம் நீர் நிறுத்தம்."},
        "harvest": {"English": "3–4 months after transplanting when grains are golden and moisture 20-25%.",
                    "தமிழ்": "நடுதல் முடிந்து 3–4 மாதங்களில் அறுவடை."},
        "yield": {"English": "4–6 tons/ha (paddy).", "தமிழ்": "4–6 டன்/ஹெக்டேர்."},
        "post_harvest": {"English": "Threshing, drying to 14% moisture, milling, and safe storage in godowns.",
                         "தமிழ்": "கதிரடித்தல், உலர்த்தல், அரைத்தல் மற்றும் பாதுகாப்பான சேமிப்பு."},
        "season": {"English": "Kharif (June-September)", "தமிழ்": "காரிப் (ஜூன்-செப்டம்பர்)"},
        "growth_period": {"English": "90-120 days (early), 120-150 days (mid), 150+ days (long duration)", "தமிழ்": "90-120 நாட்கள்"},
        "market_price": 25000,
        "tips": {
            "English": [
                "🌾 Always test soil before planting - rice needs NPK balance",
                "💧 Maintain 2-5cm water depth until 10 days before harvest",
                "🌡️ Temperature below 16°C at flowering causes sterility",
                "🌱 Use 20-25 day old seedlings for transplanting",
                "🧪 Apply nitrogen in 3 splits: 50% basal, 25% at tillering, 25% at panicle initiation",
                "🔍 Monitor for brown planthopper and stem borer",
                "📊 Ideal humidity 70-80% during grain filling"
            ],
            "தமிழ்": [
                "🌾 நடவு முன் மண்ணை பரிசோதிக்கவும் - அரிசிக்கு NPK சமநிலை தேவை",
                "💧 அறுவடைக்கு 10 நாட்கள் முன் வரை 2-5செம் நீர் ஆழத்தை பராமரிக்கவும்",
                "🌡️ பூக்கும் போது வெப்பநிலை 16°C குறைந்தால் கருமுட்டை பாதிப்பு",
                "🌱 20-25 நாள் பார்த்த நாற்றை நடவுக்கு பயன்படுத்தவும்"
            ]
        },
        "nutrition": {"English": "Carbohydrates 80%, Protein 7-8%, Fat 0.5%, Fiber 0.6%", "தமிழ்": "கார்போஹைட்ரேட் 80%, புரதம் 7-8%"},
        "states": {"English": "West Bengal, Punjab, Tamil Nadu, Andhra Pradesh, Uttar Pradesh", "தமிழ்": "மேற்கு வங்கம், பஞ்சாப், தமிழ்நாடு"},
        "varieties": {"English": "Basmati, Sona Masoori, IR-64, Ponni, Jeeruga Sannalu, MTU-1010", "தமிழ்": "பாஸ்மதி, சோனா மசூரி"},
        "fertilizer": {"English": "NPK: 100:50:50 kg/ha. Zinc sulfate 25kg/ha for Zn deficiency.", "தமிழ்": "NPK: 100:50:50 கிகி/ஹெக்டேர்"},
        "diseases": {"English": "Blast, Bacterial leaf blight, Brown spot, Sheath blight", "தமிழ்": "துரு, பாக்டீரியா இலைப் பள்ளி"},
        "storage": {"English": "Store at 14% moisture, temperature below 20°C. Use hermetic bags.", "தமிழ்": "14% ஈரப்பதத்தில் சேமிக்கவும்"}
    },
    "maize": {
        "image": "https://images.unsplash.com/photo-1551754655-cd27e38d2076?w=800&h=600&fit=crop",
        "benefits": {"English": "Versatile crop for food, fodder, biofuel, and industrial use. Rich in carbohydrates and carotenoids.",
                     "தமிழ்": "உணவு, தீவனம், உயிரி எரிபொருள் மற்றும் தொழில்துறை பயன்பாடு."},
        "weather": {"English": "Warm climate, 18–30°C. Not frost-tolerant. Full sun required.",
                    "தமிழ்": "சூடான காலநிலை, 18–30°C."},
        "soil": {"English": "Well-drained loamy to sandy loam, pH 5.8–7.0. Avoid waterlogging.",
                 "தமிழ்": "நன்கு வடிகால் வசதி கொண்ட வண்டல் மண், pH 5.5–7.5."},
        "planting": {"English": "Sow 5-7cm deep, 60x20cm spacing. June-July (Kharif) or Oct-Nov (Rabi).",
                     "தமிழ்": "ஜூன்–ஜூலையில் அல்லது ரபி பருவத்தில் விதைப்பு."},
        "water": {"English": "Critical irrigation at V6 (knee-high) and VT (tasseling). 500-600mm total.",
                  "தமிழ்": "முழங்கால் உயரம் மற்றும் பூக்கும் நிலைகளில் பாசனம் தேவை."},
        "harvest": {"English": "90–120 days (grain), 60-70 days (fodder). Moisture 20-25% for grain.",
                    "தமிழ்": "விதைத்து 90–120 நாட்களில் அறுவடை."},
        "yield": {"English": "3–8 tons/ha (grain), 20-25 tons/ha (fodder).", "தமிழ்": "3–5 டன்/ஹெக்டேர்."},
        "post_harvest": {"English": "Shelling, drying to 15% moisture, storage in airtight containers.",
                         "தமிழ்": "உமி நீக்குதல், தானியம் பிரித்தல், உலர்த்தல் மற்றும் சேமிப்பு."},
        "season": {"English": "Kharif/Rabi (Year-round with irrigation)", "தமிழ்": "காரிப்/ரபி"},
        "growth_period": {"English": "80-120 days (hybrid), 100-140 days (traditional)", "தமிழ்": "80-110 நாட்கள்"},
        "market_price": 18000,
        "tips": {
            "English": [
                "🌽 Plant in rows for better pollination - 60-75cm row spacing",
                "💧 Water stress during tasseling causes 50% yield loss",
                "🌡️ Temperature above 35°C during flowering reduces grain set",
                "🧪 Apply N in splits: 30% at sowing, 70% at V6 stage",
                "🌱 Use hybrid seeds for 30-40% higher yields",
                "🔍 Watch for fall armyworm - inspect weekly during monsoon",
                "📊 Harvest when husk leaves turn brown and kernels have black layer"
            ],
            "தமிழ்": [
                "🌽 சிறந்த கருத்தரித்தலுக்கு வரிசையில் நடவும் - 60-75செம் இடைவெளி",
                "💧 தாவரத்தின் போது நீர் தேவை முக்கியம்",
                "🧪 ஹைப்ரிட் விதைகள் 30-40% அதிக மகசூல் தரும்"
            ]
        },
        "nutrition": {"English": "Carbohydrates 66%, Protein 10%, Fat 4%, Fiber 3%", "தமிழ்": "கார்போஹைட்ரேட் 66%, புரதம் 10%"},
        "states": {"English": "Karnataka, Andhra Pradesh, Maharashtra, Tamil Nadu, Bihar", "தமிழ்": "கர்நாடகா, ஆந்திரா, மகாராஷ்டிரா"},
        "varieties": {"English": "Deccan 105, Ganga 11, HQPM 1, Pusa Hyb 5, Sweet corn varieties", "தமிழ்": "டெக்கான் 105, கங்கா 11"},
        "fertilizer": {"English": "NPK: 120:60:40 kg/ha. Add ZnSO4 25kg/ha in Zn-deficient soils.", "தமிழ்": "NPK: 120:60:40 கிகி/ஹெக்டேர்"},
        "diseases": {"English": "Turcicum leaf blight, Maydis leaf blight, Fusarium stalk rot, Rust", "தமிழ்": "இலை துரு, காளான் நோய்"},
        "storage": {"English": "Dry to 15% moisture, store in cool dry place. Use CO2 method for long storage.", "தமிழ்": "15% ஈரப்பதத்தில் சேமிக்கவும்"}
    },
    "wheat": {
        "image": "https://images.unsplash.com/photo-1574323347407-f5d2b3125636?w=800&h=600&fit=crop",
        "benefits": {"English": "Major cereal for bread and chapati; protein-rich (10-12%). Good source of fiber and B vitamins.",
                     "தமிழ்": "ரொட்டி மற்றும் சப்பாதிக்கான முக்கிய தானிய பயிர்; புரதம் நிறைந்தது."},
        "weather": {"English": "Cool and dry, 10–25°C during growing. Requires cold period for vernalization.",
                    "தமிழ்": "குளிர்ச்சியான மற்றும் வறண்ட, வளரும் பருவத்தில் 10–25°C."},
        "soil": {"English": "Well-drained loamy to clay loam, pH 6.0-7.5. Good organic matter content.",
                 "தமிழ்": "நன்கு வடிகால் வசதி கொண்ட வண்டல் மண், நடுத்தர கட்டமைப்பு."},
        "planting": {"English": "Late October to December. Sow 4-5cm deep, 20-22cm row spacing.",
                     "தமிழ்": "ரபி பருவம் (அக்டோபர்–டிசம்பர்)."},
        "water": {"English": "4-5 irrigations critical at CRI, Tillering, Jointing, Flowering, Grain filling.",
                  "தமிழ்": "4–6 பாசனங்கள் தேவை, கிரௌன் ரூட் மற்றும் பூக்கும் கட்டங்களில் முக்கியம்."},
        "harvest": {"English": "120–150 days. Harvest when grains are hard and moisture 14-18%.",
                    "தமிழ்": "விதைத்து 120–150 நாட்களில் (மார்ச்–ஏப்ரல்)."},
        "yield": {"English": "3–6 tons/ha (improved varieties can yield 7+ tons).", "தமிழ்": "3–4 டன்/ஹெக்டேர்."},
        "post_harvest": {"English": "Threshing, cleaning, drying to 12% moisture, storage in warehouses.",
                         "தமிழ்": "கதிரடித்தல், தூற்றுதல், உலர்த்தல், சேமிப்பு."},
        "season": {"English": "Rabi (October-March)", "தமிழ்": "ரபி (குளிர்காலம்)"},
        "growth_period": {"English": "110-150 days (early to late varieties)", "தமிழ்": "110-140 நாட்கள்"},
        "market_price": 22000,
        "tips": {
            "English": [
                "🌾 Sow early (Oct 15-Nov 15) for maximum yield potential",
                "❄️ Requires 6-8 weeks of cold (below 10°C) for proper heading",
                "💧 Avoid water stress at heading - causes sterile florets",
                "🌡️ Frost during flowering causes complete yield loss",
                "🧪 Apply N in 3 splits: 50% basal, 25% at first irrigation, 25% at boot stage",
                "🌱 Seed rate: 100kg/ha for bold seeds, 80kg/ha for medium, 60kg/ha for bold",
                "🔍 Monitor for rust (orange/brown pustules) and loose smut"
            ],
            "தமிழ்": [
                "🌾 அதிக மகசூலுக்கு அக்டோபர் 15-நவம்பர் 15க்குள் விதையுங்கள்",
                "❄️ சரியான மகரந்தச் சேர்க்கைக்கு 6-8 வார குளிர் தேவை",
                "💧 மகரந்தச் சேர்க்கையின் போது நீர் பற்றாக்குறை தவிர்க்கவும்"
            ]
        },
        "nutrition": {"English": "Carbohydrates 71%, Protein 12-15%, Fat 1.5%, Fiber 3%", "தமிழ்": "கார்போஹைட்ரேட் 71%, புரதம் 12-15%"},
        "states": {"English": "Punjab, Haryana, Uttar Pradesh, Madhya Pradesh, Rajasthan", "தமிழ்": "பஞ்சாப், ஹரியானா, உ.பி"},
        "varieties": {"English": "HD 2967, PBW 550, WH 1105, DBW 187, K 131 (durum)", "தமிழ்": "எச்டி 2967, பிடப்ளியூ 550"},
        "fertilizer": {"English": "NPK: 120:60:40 kg/ha. Foliar spray of Zn at flag leaf stage.", "தமிழ்": "NPK: 120:60:40 கிகி/ஹெக்டேர்"},
        "diseases": {"English": "Rust (leaf/stripe), Powdery mildew, Loose smut, Karnal bunt", "தமிழ்": "துரு, பொடி பூசணம், கார்னல் பந்து"},
        "storage": {"English": "Store at 12% moisture, below 20°C. Protect from insects with diatomite.", "தமிழ்": "12% ஈரப்பதத்தில் குளிர்ச்சியான இடத்தில் சேமிக்கவும்"}
    },
    "cotton": {
        "image": "https://images.unsplash.com/photo-1603653738771-eb6d80092cc9?w=800&h=600&fit=crop",
        "benefits": {"English": "White gold - primary fiber crop for textile industry. Seeds produce cottonseed oil and cake.",
                     "தமிழ்": "வெள்ளை தங்கம் - துணி தொழிலுக்கான முக்கிய இழை பயிர்."},
        "weather": {"English": "Warm and sunny, 20–35°C. Long growing season with plenty of sunshine. Frost-sensitive.",
                    "தமிழ்": "சூடான மற்றும் ஈரப்பதமான, 20–35°C."},
        "soil": {"English": "Deep black cotton soil (vertisols) or well-drained alluvial soil. pH 6.0-8.0.",
                 "தமிழ்": "கருங்கல் மண் அல்லது ஆழமான வண்டல் மண்."},
        "planting": {"English": "April-June depending on region. 60x30cm spacing. Sow 3-4cm deep.",
                     "தமிழ்": "மே–ஜூலை (காரிப்)."},
        "water": {"English": "650-1300mm water. Critical at flowering and boll development. Drip ideal.",
                  "தமிழ்": "பூக்கும் மற்றும் காய் வளரும் காலங்களில் முக்கியம்."},
        "harvest": {"English": "150–210 days. Pick when 60-70% bolls are open. 3-4 pickings.",
                    "தமிழ்": "விதைத்து 150–180 நாட்களில்."},
        "yield": {"English": "1.5–3 tons/ha (seed cotton).", "தமிழ்": "1.5–2.5 டன்/ஹெக்டேர்."},
        "post_harvest": {"English": "Picking, drying, ginning (separating fiber from seed), baling for export.",
                         "தமிழ்": "அறுவடை, நார் பிரித்தல் மற்றும் பொதி."},
        "season": {"English": "Kharif (April-October)", "தமிழ்": "காரிப்"},
        "growth_period": {"English": "150-210 days", "தமிழ்": "150-180 நாட்கள்"},
        "market_price": 55000,
        "tips": {
            "English": [
                "🌿 Plant Bt cotton hybrids for bollworm resistance - mandatory in many states",
                "💧 Water stress during boll development causes 50% yield loss",
                "☀️ Needs 200+ sunny days for optimal fiber quality",
                "🌡️ Temperature above 40°C causes flower drop",
                "🧪 Apply NPK: 80:40:40 kg/ha. Excess N causes excessive vegetative growth",
                "🌱 Thin to 2 plants per hill at 15 DAS",
                "🔍 Weekly monitoring for pink bollworm, jassids, and American bollworm"
            ],
            "தமிழ்": [
                "🌿 பால்வண்ண கம்பளிப் பூச்சிக்கு எதிர்ப்பு கொண்ட Bt பருத்தி விதைகள் பயன்படுத்தவும்",
                "💧 காய் வளர்ச்சியின் போது நீர் பற்றாக்குறை 50% மகசூல் இழப்பை ஏற்படுத்தும்",
                "☀️ சிறந்த இழை தரத்திற்கு 200+ வெய்யிலான நாட்கள் தேவை"
            ]
        },
        "nutrition": {"English": "Fiber: 90% cellulose. Seeds: 40% oil, 45% meal (protein)", "தமிழ்": "இழை: 90% செல்லுலோஸ்"},
        "states": {"English": "Gujarat, Maharashtra, Andhra Pradesh, Telangana, Punjab, Haryana", "தமிழ்": "குஜராத், மகாராஷ்டிரா, ஆந்திரா"},
        "varieties": {"English": "Bt cotton (Bollgard II), Desi cotton, MCU 5, DCH 32 (hybrid)", "தமிழ்": "பிடி பருத்தி (பால்கார்ட் II)"},
        "fertilizer": {"English": "NPK: 80-120:40:40 kg/ha. Foliar Zn and boron at flowering.", "தமிழ்": "NPK: 80:40:40 கிகி/ஹெக்டேர்"},
        "diseases": {"English": "Cotton leaf curl virus, Bacterial blight, Fusarium wilt, Grey mildew", "தமிழ்": "இலை சுருட்டு வைரஸ், பாக்டீரியா நோய்"},
        "storage": {"English": "Store seed cotton in dry ventilated sheds. Keep moisture below 12%.", "தமிழ்": "வரும் நுட்பமான, உலர்ந்த கிடங்குகளில் சேமிக்கவும்"}
    },
    "sugarcane": {
        "image": "https://images.unsplash.com/photo-1563629207896-ae1b11e1e0d0?w=800&h=600&fit=crop",
        "benefits": {"English": "Primary source of sugar (70% world sugar). Also produces jaggery, khandsari, ethanol, and bagasse for bioenergy.",
                     "தமிழ்": "சர்க்கரை, வெல்லம் மற்றும் உயிரி எரிபொருள் உற்பத்திக்கு பயன்படுகிறது."},
        "weather": {"English": "Hot and humid, 20–35°C. Tropical climate with 1500-2500mm rainfall. Cool nights improve sugar accumulation.",
                    "தமிழ்": "சூடான மற்றும் ஈரப்பதமான, 20–35°C."},
        "soil": {"English": "Deep, well-drained fertile loam to clay. pH 6.0-7.5. Avoid saline soils.",
                 "தமிழ்": "ஆழமான, வளமான வண்டல் அல்லது களிமண்."},
        "planting": {"English": "Feb-March (spring) or Oct-Nov (autumn). Setts with 2-3 buds, 30cm apart, 10cm deep.",
                     "தமிழ்": "அக்டோபர்–டிசம்பர் அல்லது பிப்ரவரி–மார்ச்."},
        "water": {"English": "1500-2500mm. Drip irrigation saves 30% water. Critical at tillering and grand growth.",
                  "தமிழ்": "அதிகமான மற்றும் தவறாத பாசனம் தேவை."},
        "harvest": {"English": "10–14 months. Harvest when 18-20% Brix. Burn leaves before cutting.",
                    "தமிழ்": "நடுதல் முடிந்து 10–14 மாதங்களில்."},
        "yield": {"English": "60–100 tons/ha (commercial), up to 150 tons with excellent management.", "தமிழ்": "60–80 டன்/ஹெக்டேர்."},
        "post_harvest": {"English": "Transport to mill within 24 hours. Crush within 48 hours of harvest.",
                         "தமிழ்": "அரைக்க சர்க்கரை ஆலைக்கு அனுப்புதல்."},
        "season": {"English": "Year-round (planting varies)", "தமிழ்": "ஆண்டு முழுவதும்"},
        "growth_period": {"English": "10-14 months (adsali 16-18 months)", "தமிழ்": "10-14 மாதங்கள்"},
        "market_price": 3500,
        "tips": {
            "English": [
                "🌿 Use trench planting (30cm deep) for better ratoon crop",
                "💧 25-30 irrigations in loam, 30-35 in sandy soil",
                "🧪 NPK: 250:60:100 kg/ha. Split N into 3-4 doses",
                "🌱 Trash mulching conserves moisture and improves soil health",
                "⚙️ Earthing up at 45, 75, and 105 days promotes root development",
                "🔍 Watch for red rot, smut, and pyrilla insect",
                "📊 Sweeping/mutating at 150-210 DAS increases yield by 15-20%"
            ],
            "தமிழ்": [
                "🌿 சிறந்த மூடல் பயிருக்கு 30செம் ஆழத்தில் குழி நடவு மேற்கொள்ளவும்",
                "💧 லோத்தில் 25-30 பாசனங்கள், மணல் மண்ணில் 30-35",
                "🧪 NPK: 250:60:100 கிகி/ஹெக்டேர்"
            ]
        },
        "nutrition": {"English": "Sugar (sucrose 14-16%), Fiber (bagasse 12-15%), Molasses (4-6%)", "தமிழ்": "சர்க்கரை 14-16%"},
        "states": {"English": "Uttar Pradesh, Maharashtra, Karnataka, Tamil Nadu, Gujarat, Andhra Pradesh", "தமிழ்": "உ.பி., மகாராஷ்டிரா, கர்நாடகா, தமிழ்நாடு"},
        "varieties": {"English": "Co 86032, Co 0238, Co 99004, Co 0118, PI 09131 (sweet sorghum)", "தமிழ்": "சிஓ 86032, சிஓ 0238"},
        "fertilizer": {"English": "NPK: 250-300:60:100 kg/ha. Pressmud 10t/ha improves soil.", "தமிழ்": "NPK: 250:60:100 கிகி/ஹெக்டேர்"},
        "diseases": {"English": "Red rot, Smut, Wilt, Pineapple disease, Ring spot", "தமிழ்": "சிவப்பு சரம், பூசணம் நோய்"},
        "storage": {"English": "Cannot store - must crush within 24-48 hours of harvest. Mill immediately.", "தமிழ்": "சேமிக்க முடியாது - 24-48 மணிநேரத்தில் அரைக்கவும்"}
    },
    "potato": {
        "image": "https://images.unsplash.com/photo-1518977676601-b53f82aba655?w=800&h=600&fit=crop",
        "benefits": {"English": "4th most important food crop globally. Rich in carbohydrates, vitamin C, potassium. Zero fat.",
                     "தமிழ்": "அதிக மகசூல் தரும் கிழங்கு பயிர்."},
        "weather": {"English": "Cool climate, 15–22°C ideal. Sensitive to frost (<0°C) and heat (>30°C).",
                    "தமிழ்": "குளிர்ச்சியான காலநிலை, 15–25°C."},
        "soil": {"English": "Well-drained sandy loam to loam, pH 5.5–6.5. Avoid clay or waterlogged soils.",
                 "தமிழ்": "நன்கு வடிகால் மணல் வண்டல் மண்."},
        "planting": {"English": "Rabi (Oct-Nov), Kharif (June-July). 60x20cm spacing. Plant tubers 10-15cm deep.",
                     "தமிழ்": "காரிப் (ஜூன்–ஜூலை) அல்லது ரபி."},
        "water": {"English": "500-700mm. Light frequent irrigation. Critical at tuber initiation (15-20 DAP).",
                  "தமிழ்": "அடிக்கடி லேசான பாசனம்."},
        "harvest": {"English": "70–120 days depending on variety. Harvest when 75% foliage dies and skin is firm.",
                    "தமிழ்": "70–120 நாட்களில்."},
        "yield": {"English": "20–45 tons/ha (improved varieties, good management).", "தமிழ்": "20–30 டன்/ஹெக்டேர்."},
        "post_harvest": {"English": "Cure in shade for 1-2 weeks, grade by size, store in cool dark place.",
                         "தமிழ்": "உலர்த்துதல், தரப்படுத்துதல்."},
        "season": {"English": "Rabi (Oct-Mar), Kharif (Jun-Oct), Spring (Feb-Apr)", "தமிழ்": "ரபி/காரிப்"},
        "growth_period": {"English": "70-120 days (early 60-70, mid 80-100, late 100-120)", "தமிழ்": "70-120 நாட்கள்"},
        "market_price": 15000,
        "tips": {
            "English": [
                "🥔 Use certified disease-free seed tubers (40-50g each)",
                "💧 Avoid overhead irrigation - promotes late blight",
                "🌡️ Temperature above 25°C stops tuber formation",
                "🧪 NPK: 100:80:120 kg/ha. Heavy K improves tuber quality",
                "🌱 Green sprouting (chitting) 2 weeks before planting improves emergence",
                "🔍 Monitor for late blight - spray prophylactic copper fungicide in humid weather",
                "📊 Stop irrigation 2 weeks before harvest to firm up skin"
            ],
            "தமிழ்": [
                "🥔 சான்றிதழ் பெற்ற நோய் இல்லாத விதை உருளைகள் பயன்படுத்தவும்",
                "💧 மேல் பாசனம் தவிர்க்கவும் - பிந்தைய பிளைட் நோயை ஊக்குவிக்கும்",
                "🧪 NPK: 100:80:120 கிகி/ஹெக்டேர்"
            ]
        },
        "nutrition": {"English": "Carbohydrates 17%, Protein 2%, Vitamin C 20mg/100g, Potassium 420mg/100g", "தமிழ்": "கார்போஹைட்ரேட் 17%, புரதம் 2%"},
        "states": {"English": "Uttar Pradesh, West Bengal, Punjab, Gujarat, Karnataka, Tamil Nadu", "தமிழ்": "உ.பி., மேற்கு வங்கம், பஞ்சாப்"},
        "varieties": {"English": "Kufri Jyoti, Kufri Pukhraj, Kufri Chipsona, Atlantic, PVR 546", "தமிழ்": "குப்ரி ஜ்யோதி, குப்ரி புக்ராஜ்"},
        "fertilizer": {"English": "NPK: 100:80:120 kg/ha. Foliar Mg and Mn at tuber development.", "தமிழ்": "NPK: 100:80:120 கிகி/ஹெக்டேர்"},
        "diseases": {"English": "Late blight, Early blight, Black scurf, Leaf roll virus, Soft rot", "தமிழ்": "பிந்தைய பிளைட், முன்கூட்டிய பிளைட்"},
        "storage": {"English": "Store at 4-8°C, 85-90% RH. Ventilated stores. Sprout inhibitor (CIPC) for long storage.", "தமிழ்": "4-8°C இல் சேமிக்கவும்"}
    },
    "tomato": {
        "image": "https://images.unsplash.com/photo-1546470427-227c7b3f8316?w=800&h=600&fit=crop",
        "benefits": {"English": "Rich in lycopene (antioxidant), vitamins A, C, K. Used fresh, processed (ketchup, puree), dried.",
                     "தமிழ்": "வைட்டமின் ஏ மற்றும் சி நிறைந்த முக்கிய காய்கறி."},
        "weather": {"English": "Warm and frost-free, 18–30°C. 6-8 hours sunlight. High humidity promotes disease.",
                    "தமிழ்": "சூடான, 20–27°C."},
        "soil": {"English": "Well-drained sandy loam to loam, pH 6.0–7.0. Rich in organic matter.",
                 "தமிழ்": "நன்கு வடிகால் வண்டல் மண்."},
        "planting": {"English": "Transplant 25-30 day old seedlings. 60x45cm spacing. Staking for indeterminate varieties.",
                     "தமிழ்": "ஜூன்–ஜூலை அல்லது அக்டோபர்–நவம்பர்."},
        "water": {"English": "Drip irrigation ideal. 400-600mm. Critical at flowering and fruit development.",
                  "தமிழ்": "தொடர்ச்சியான பாசனம்."},
        "harvest": {"English": "60–90 days after transplanting. Pick at breaker stage (pink) for distant markets.",
                    "தமிழ்": "70–90 நாட்களில்."},
        "yield": {"English": "15–40 tons/ha (hybrids can reach 60+ tons with excellent management).", "தமிழ்": "20–35 டன்/ஹெக்டேர்."},
        "post_harvest": {"English": "Grade by size and color. Pre-cool to 10°C. Store at 8-10°C for 1-2 weeks.",
                         "தமிழ்": "தரப்படுத்துதல்."},
        "season": {"English": "Year-round (Rabi Oct-Feb, Kharif Jun-Sep)", "தமிழ்": "ஆண்டு முழுவதும்"},
        "growth_period": {"English": "60-90 days (fruiting), 90-120 days (total crop)", "தமிழ்": "90-120 நாட்கள்"},
        "market_price": 12000,
        "tips": {
            "English": [
                "🍅 Start with healthy grafted/transplanted seedlings - never sow directly",
                "💧 Consistent moisture prevents blossom end rot (calcium deficiency)",
                "🌡️ Temperature above 35°C or below 10°C reduces fruit set",
                "🧪 NPK: 100:60:80 kg/ha. Foliar calcium spray every 2 weeks",
                "🌱 Prune suckers for indeterminate varieties - 1-2 stems only",
                "🔍 Watch for Tuta absoluta (leaf miner), whiteflies, and late blight",
                "📊 Mulch with straw to maintain soil moisture and reduce fruit rot"
            ],
            "தமிழ்": [
                "🍅 ஆரோக்கியமான நாற்றுகளில் இருந்து தொடங்கவும் - நேரடியாக விதைக்க வேண்டாம்",
                "💧 சரிகம்பழ முடிவு தவிர்க்க நிலையான ஈரப்பதம் பராமரிக்கவும்",
                "🧪 NPK: 100:60:80 கிகி/ஹெக்டேர்"
            ]
        },
        "nutrition": {"English": "Vitamin C 23mg, Lycopene 3-5mg, Vitamin A 42mcg, Potassium 237mg per 100g", "தமிழ்": "வைட்டமின் சி 23மிகி, லைகோபீன்"},
        "states": {"English": "Madhya Pradesh, Andhra Pradesh, Karnataka, Gujarat, Tamil Nadu, Odisha", "தமிழ்": "ம.பி., ஆந்திரா, கர்நாடகா, குஜராத்"},
        "varieties": {"English": "Pusa Ruby, Arka Rakshak (hybrid), NS 501, Sioux, Cherry tomatoes", "தமிழ்": "புசா ரூபி, அர்கா ரக்ஷக்"},
        "fertilizer": {"English": "NPK: 100:60:80 kg/ha. Drip fertigation recommended. Foliar B and Ca.", "தமிழ்": "NPK: 100:60:80 கிகி/ஹெக்டேர்"},
        "diseases": {"English": "Late blight, Fusarium wilt, Bacterial wilt, Tomato leaf curl virus, Blossom end rot", "தமிழ்": "தாமத பிளைட், பாக்டீரியா மஞ்சள் நோய்"},
        "storage": {"English": "Store at 8-12°C, 90-95% RH. Do not refrigerate below 5°C (chilling injury).", "தமிழ்": "8-12°C இல் சேமிக்கவும்"}
    },
    "chickpea": {
        "image": "https://images.unsplash.com/photo-1624028677883-21C08F0C1D43?w=800&h=600&fit=crop",
        "benefits": {"English": "High-protein pulse (18-22%). Fixes nitrogen (40-60kg N/ha). Used for dal, flour, snacks.",
                     "தமிழ்": "உயர் புரதம் கொண்ட பயறு பயிர்."},
        "weather": {"English": "Semi-arid, 20–30°C. Tolerates heat and moderate drought. Cool nights ideal.",
                    "தமிழ்": "மிதமான வறண்ட; 20–30°C."},
        "soil": {"English": "Well-drained medium black, sandy loam to clay loam. pH 6.0-8.0. Tolerates salinity.",
                 "தமிழ்": "நன்கு வடிகால் வண்டல்."},
        "planting": {"English": "Oct-Nov (Rabi). 30-45x10cm spacing. 5-8cm deep. Seed rate 60-80kg/ha.",
                     "தமிழ்": "அக்டோபர்–நவம்பர்."},
        "water": {"English": "Rainfed (400-600mm) or limited irrigation. 1-2 critical irrigations at flowering and podding.",
                  "தமிழ்": "ஹல்கா பாசனம்."},
        "harvest": {"English": "100–140 days. Harvest when 80% pods turn yellow and seeds rattle.",
                    "தமிழ்": "90–120 நாட்களில்."},
        "yield": {"English": "1.5–3.5 tons/ha (kabuli types 2-3 tons, desi types 2.5-4 tons).", "தமிழ்": "1.5–2.5 டன்/ஹெக்டேர்."},
        "post_harvest": {"English": "Sun drying to 12% moisture, storage in airtight containers.",
                         "தமிழ்": "கதிரடித்தல்."},
        "season": {"English": "Rabi (Oct-Mar)", "தமிழ்": "ரபி"},
        "growth_period": {"English": "90-150 days (desi 90-120, kabuli 120-150)", "தமிழ்": "90-120 நாட்கள்"},
        "market_price": 45000,
        "tips": {
            "English": [
                "🫘 Use Rhizobium inoculant for better nitrogen fixation - saves 40kg N/ha",
                "💧 Avoid waterlogging - chickpeas are highly sensitive",
                "🌡️ Frost at flowering causes 100% flower drop",
                "🧪 NPK: 20:40:20 kg/ha (with inoculation). Excess N reduces nodulation",
                "🌱 Desi types are more drought-tolerant than kabuli types",
                "🔍 Watch for pod borer, chickpea wilt, and ascochyta blight",
                "📊 Intercrop with mustard (2:1) for better land use efficiency"
            ],
            "தமிழ்": [
                "🫘 நைட்ரஜன் சரிச்சயிப்பதை மேம்படுத்த ரைசோபியம் இனாக்யூலன்ட் பயன்படுத்தவும்",
                "💧 நீர் தேங்குவதை தவிர்க்கவும் - கொட்டைகள் உணர்திறன் கொண்டவை",
                "🧪 NPK: 20:40:20 கிகி/ஹெக்டேர் (இனாக்யூலன்ட் உடன்)"
            ]
        },
        "nutrition": {"English": "Protein 18-22%, Fiber 8%, Iron 6mg, Calcium 105mg per 100g", "தமிழ்": "புரதம் 18-22%, இரும்பு 6மிகி"},
        "states": {"English": "Madhya Pradesh, Rajasthan, Maharashtra, Karnataka, Andhra Pradesh, Uttar Pradesh", "தமிழ்": "ம.பி., ராஜஸ்தான், மகாராஷ்டிரா"},
        "varieties": {"English": "JG 11, JAKI 9218, Vishal (kabuli), ICCV 10 (kabuli), ICCV 37", "தமிழ்": "ஜேஜி 11, ஜாகி 9218"},
        "fertilizer": {"English": "NPK: 20:40:20 kg/ha with Rhizobium + PSB inoculation.", "தமிழ்": "NPK: 20:40:20 கிகி/ஹெக்டேர்"},
        "diseases": {"English": "Ascochyta blight, Fusarium wilt, Dry root rot, Pod borer", "தமிழ்": "அஸ்கோசைட்டா பிளைட், ஃப்யூசாரியம் ஊர்ப்பு"},
        "storage": {"English": "Store at 8-10% moisture in airtight containers. Protect from bruchids.", "தமிழ்": "8-10% ஈரப்பதத்தில் சேமிக்கவும்"}
    },
    "onion": {
        "image": "https://images.unsplash.com/photo-1618512496248-a07fe83aa8cb?w=800&h=600&fit=crop",
        "benefits": {"English": "Essential kitchen staple. Rich in antioxidants (quercetin), sulfur compounds. Used fresh, pickled, dried flakes.",
                     "தமிழ்": "முக்கிய மசாலை பயிர்."},
        "weather": {"English": "Cool during early growth (15-25°C), warm and dry during bulbing (>25°C). Long daylight hours required.",
                    "தமிழ்": "குளிர்ச்சியான காலநிலை."},
        "soil": {"English": "Well-drained sandy loam to loam, rich in organic matter. pH 6.0-7.5. Avoid acidic soils.",
                 "தமிழ்": "வண்டல் மண்."},
        "planting": {"English": "Nursery raising (8-10 weeks), transplanting. Rabi (Oct-Nov), Kharif (June-July). 15x10cm spacing.",
                     "தமிழ்": "அக்டோபர்–நவம்பர்."},
        "water": {"English": "400-600mm. Critical at early growth and bulb formation. Stop irrigation 2-3 weeks before harvest.",
                  "தமிழ்": "தவறாத பாசனம்."},
        "harvest": {"English": "90–120 days after transplanting. Harvest when 70-80% tops fall over and necks are dry.",
                    "தமிழ்": "90–120 நாட்களில்."},
        "yield": {"English": "20–50 tons/ha (fresh). Red onions yield higher than white.", "தமிழ்": "20–30 டன்/ஹெக்டேர்."},
        "post_harvest": {"English": "Field curing 3-5 days, shade curing 10-15 days, cleaning, grading by size.",
                         "தமிழ்": "உலர்த்துதல்."},
        "season": {"English": "Rabi (Oct-Mar), Kharif (Jun-Oct), Late Kharif (Aug-Jan)", "தமிழ்": "ரபி/காரிப்"},
        "growth_period": {"English": "90-160 days (early 90-110, mid 110-130, late 140-160)", "தமிழ்": "90-120 நாட்கள்"},
        "market_price": 15000,
        "tips": {
            "English": [
                "🧅 Use balanced NPK - excess N delays maturity and reduces storage life",
                "💧 Stop irrigation 15-20 days before harvest for better curing",
                "🌡️ High temperature (>35°C) during bulbing causes premature bolting",
                "🧪 NPK: 80:60:80 kg/ha. Split N application improves bulb quality",
                "🌱 Nursery seedlings should be 6-8 weeks old, pencil-thickness",
                "🔍 Watch for thrips, purple blotch, and basal rot",
                "📊 Stop N 4 weeks before harvest for better skin quality"
            ],
            "தமிழ்": [
                "🧅 சமநிறையான NPK பயன்படுத்தவும் - அதிக N சேமிப்பு வாழ்க்கையை குறைக்கும்",
                "💧 அறுவடைக்கு 15-20 நாட்கள் முன் பாசனம் நிறுத்தவும்",
                "🧪 NPK: 80:60:80 கிகி/ஹெக்டேர்"
            ]
        },
        "nutrition": {"English": "Vitamin C 7mg, Quercetin 25mg, Fiber 1.7g, Folate 19mcg per 100g", "தமிழ்": "வைட்டமின் சி 7மிகி, குவர்செட்டின்"},
        "states": {"English": "Maharashtra, Gujarat, Karnataka, Tamil Nadu, Andhra Pradesh, Madhya Pradesh", "தமிழ்": "மகாராஷ்டிரா, குஜராத், கர்நாடகா"},
        "varieties": {"English": "Nashik Red, Pusa Red, Agrifound Dark Red, Arka Kalyan (seed), Bengaluru Rose", "தமிழ்": "நாசிக் ரெட், புசா ரெட்"},
        "fertilizer": {"English": "NPK: 80:60:80 kg/ha. 50% N basal, 25% at 30 DAS, 25% at 45 DAS.", "தமிழ்": "NPK: 80:60:80 கிகி/ஹெக்டேர்"},
        "diseases": {"English": "Purple blotch, Stemphylium blight, Basal rot, Downey mildew, Thrips", "தமிழ்": "ஊதா பட்டை, பேசல் சாம்"},
        "storage": {"English": "Store at 0-2°C, 65-70% RH in ventilated stores. Can store 6-8 months at low temp.", "தமிழ்": "0-2°C இல் காற்றோட்ட கிடங்குகளில் சேமிக்கவும்"}
    },
    "mustard": {
        "image": "https://images.unsplash.com/photo-1587486913049-53fc88980cfc?w=800&h=600&fit=crop",
        "benefits": {"English": "Major oilseed crop. Oil rich in MUFA, omega-3. Leaves used as saag. Cake used as feed.",
                     "தமிழ்": "எண்ணெய் விதை பயிர்."},
        "weather": {"English": "Cool and dry climate; 10–25°C. Frost-tolerant varieties available. Requires 600-1000mm rainfall.",
                    "தமிழ்": "குளிர்ச்சியான மற்றும் வறண்ட."},
        "soil": {"English": "Light to medium loamy soil, well-drained. pH 6.0-7.5. Tolerates slight salinity.",
                 "தமிழ்": "வண்டல் மண்."},
        "planting": {"English": "Oct-Nov (Rabi), Feb-Mar (Torini). 30-45x10-15cm. 4-6cm deep. Seed rate 5-6kg/ha.",
                     "தமிழ்": "அக்டோபர்–நவம்பர்."},
        "water": {"English": "300-500mm. 2-4 irrigations. Critical at flowering and siliqua development.",
                  "தமிழ்": "2–3 பாசனங்கள்."},
        "harvest": {"English": "100–140 days. Harvest when pods turn yellow and seeds rattle inside.",
                    "தமிழ்": "110–140 நாட்களில்."},
        "yield": {"English": "1.5–3.5 tons/ha (rapeseed), 0.8-1.5 tons/ha (mustard).", "தமிழ்": "1.5–2.5 டன்/ஹெக்டேர்."},
        "post_harvest": {"English": "Sun drying, threshing, cleaning. Oil extraction in expellers.",
                         "தமிழ்": "கதிரடித்தல்."},
        "season": {"English": "Rabi (Oct-Mar), Torini (Feb-May)", "தமிழ்": "ரபி"},
        "growth_period": {"English": "100-150 days (early 100-120, late 130-150)", "தமிழ்": "110-140 நாட்கள்"},
        "market_price": 42000,
        "tips": {
            "English": [
                "🌼 Use dwarf high-yielding varieties for mechanical harvesting",
                "💧 Drought at flowering causes flower drop and yield loss",
                "🌡️ Frost at flowering reduces seed set - choose frost-tolerant varieties",
                "🧪 NPK: 60:40:20 kg/ha. Sulfur (S) crucial for oil quality - apply 20kg S/ha",
                "🌱 Line sowing better than broadcasting for uniform stand",
                "🔍 Watch for mustard sawfly, painted bug, and alternaria blight",
                "📊 Intercrop with chickpea or lentil (4:1 ratio) for additional income"
            ],
            "தமிழ்": [
                "🌼 இயந்திர அறுவடைக்கு உகந்த குள்ளான உயர் மகசூல் разновидности பயன்படுத்தவும்",
                "💧 பூக்கும் போது வறட்சி மகரந்தச் சேர்க்கையை பாதிக்கும்",
                "🧪 NPK: 60:40:20 + S 20kg/ha"
            ]
        },
        "nutrition": {"English": "Oil: MUFA 60%, PUFA 30%. Seeds: Protein 20%, Fiber 6%", "தமிழ்": "எண்ணெய்: MUFA 60%"},
        "states": {"English": "Rajasthan, Uttar Pradesh, Gujarat, Haryana, Madhya Pradesh, West Bengal", "தமிழ்": "ராஜஸ்தான், உ.பி., குஜராத், ஹரியானா"},
        "varieties": {"English": "Pusa Bold, Varuna, Kranti, Rohini, NRCDR 2, GSC 6 (canola quality)", "தமிழ்": "புசா போல்ட், வருணா, கிராந்தி"},
        "fertilizer": {"English": "NPK: 60:40:20 + S 20-40kg/ha. Boron 1kg/ha prevents brown heart.", "தமிழ்": "NPK: 60:40:20 + S 20kg/ha"},
        "diseases": {"English": "Alternaria blight, White rust, Sclerotinia stem rot, Downey mildew", "தமிழ்": "அல்டர்னேரியா பிளைட், வெள்ளை துரு"},
        "storage": {"English": "Store at 8-10% moisture. Protect from insects and rodents. Can store 6-8 months.", "தமிழ்": "8-10% ஈரப்பதத்தில் சேமிக்கவும்"}
    },
    "groundnut": {
        "image": "https://images.unsplash.com/photo-1564078516393-cf04bd966897?w=800&h=600&fit=crop",
        "benefits": {"English": "High-value oilseed (48-50% oil) and protein (25%). Used for confectionery, peanut butter, oil.",
                     "தமிழ்": "எண்ணெய் விதை; உயர் புரதம்."},
        "weather": {"English": "Warm and sunny, 25–35°C. Requires 500-1000mm well-distributed rainfall. Frost-sensitive.",
                    "தமிழ்": "சூடான காலநிலை; 25–30°C."},
        "soil": {"English": "Sandy loam to loamy sand, well-drained, pH 5.5-7.0. Avoid heavy clay soils.",
                 "தமிழ்": "மணல் வண்டல்."},
        "planting": {"English": "May-June (Kharif), Feb-March (Rabi-spring). 30-45x10-15cm. 4-6cm deep.",
                     "தமிழ்": "மே–ஜூன்."},
        "water": {"English": "500-700mm. Critical at flowering (40-45 DAS) and pegging (60-70 DAS).",
                  "தமிழ்": "பூக்கும் போது முக்கியம்."},
        "harvest": {"English": "100–140 days. Harvest when 70-80% pods have dark patches and leaves yellow.",
                    "தமிழ்": "120–150 நாட்களில்."},
        "yield": {"English": "2–4 tons/ha pods (Spanish types), 2.5-4.5 tons (Virginia types).", "தமிழ்": "2–3 டன்/ஹெக்டேர்."},
        "post_harvest": {"English": "Field drying 2-3 days, stripping, curing (in-shell storage 2-3 days), cleaning.",
                         "தமிழ்": "உலர்த்துதல்."},
        "season": {"English": "Kharif (May-Oct), Rabi-spring (Feb-Jun)", "தமிழ்": "காரிப்"},
        "growth_period": {"English": "100-150 days (Spanish 100-120, Virginia 120-150)", "தமிழ்": "120-150 நாட்கள்"},
        "market_price": 48000,
        "tips": {
            "English": [
                "🥜 Inoculate seeds with Rhizobium for natural N fixation - saves 30-40kg N/ha",
                "💧 Water stress at flowering and pegging causes 50% yield loss",
                "🌡️ Temperature above 38°C reduces flower formation",
                "🧪 NPK: 20:40:60 kg/ha. Ca and S essential for pod development",
                "🌱 Liming (2-3q/ha) in acidic soils improves yields by 15-20%",
                "🔍 Watch for leaf spot, tikka disease, collar rot, and aphids",
                "📊 Ridge planting in heavy soils improves pegging and drainage"
            ],
            "தமிழ்": [
                "🥜 ரைசோபியத்துடன் விதைகளை இனாக்யூலேட் செய்யவும் - 30-40kg N/ha மிச்சம்",
                "💧 பூக்கும் மற்றும் ஊசி போடும் போது நீர் பற்றாக்குறை 50% மகசூல் இழப்பை ஏற்படுத்தும்",
                "🧪 NPK: 20:40:60 கிகி/ஹெக்டேர்"
            ]
        },
        "nutrition": {"English": "Oil 48-50%, Protein 25-28%, Carbohydrates 11%, Fiber 3%, Vitamins E, B1, B3", "தமிழ்": "எண்ணெய் 48-50%, புரதம் 25%"},
        "states": {"English": "Gujarat, Andhra Pradesh, Tamil Nadu, Karnataka, Maharashtra, Rajasthan", "தமிழ்": "குஜராத், ஆந்திரா, தமிழ்நாடு, கர்நாடகா"},
        "varieties": {"English": "TAG 24, JL 24, ICGV 91114, AK 159, Dh 3-30, Kadiri 6 (K6)", "தமிழ்": "டிஏஜி 24, ஜேஎல் 24"},
        "fertilizer": {"English": "NPK: 20:40:60 kg/ha. Gypsum 400kg/ha at pegging for Ca.", "தமிழ்": "NPK: 20:40:60 கிகி/ஹெக்டேர்"},
        "diseases": {"English": "Tikka leaf spot, Rust, Collar rot, Stem rot, Groundnut bud necrosis", "தமிழ்": "டிக்கா இலை புள்ளி, துரு, காலர் சாம்"},
        "storage": {"English": "Store pods at 8-10% moisture, below 10°C. Protect from aflatoxin contamination.", "தமிழ்": "8-10% ஈரப்பதத்தில் குளிர்ந்த இடத்தில் சேமிக்கவும்"}
    },
    "soybean": {
        "image": "https://images.unsplash.com/photo-1534482421-64566f976cfa?w=800&h=600&fit=crop",
        "benefits": {"English": "Golden bean - 40% protein, 20% oil. Used for tofu, soy milk, animal feed, biodiesel.",
                     "தமிழ்": "உயர் புரத எண்ணெய் விதை."},
        "weather": {"English": "Warm and humid; 20–33°C. Requires 450-750mm well-distributed rainfall. Frost-sensitive.",
                    "தமிழ்": "சூடான மற்றும் ஈரப்பதமான."},
        "soil": {"English": "Well-drained loamy to clay loam, pH 6.0-7.5. Avoid waterlogged or saline soils.",
                 "தமிழ்": "நன்கு வடிகால்."},
        "planting": {"English": "June-July (Kharif). 45-60x5-8cm. 3-4cm deep. Seed rate 60-80kg/ha.",
                     "தமிழ்": "ஜூன்–ஜூலை."},
        "water": {"English": "450-750mm. Critical at flowering (R1) and pod filling (R5). Drip saves 30% water.",
                  "தமிழ்": "2–3 பாசனங்கள்."},
        "harvest": {"English": "90–130 days. Harvest when 90% pods turn yellow and leaves drop.",
                    "தமிழ்": "100–120 நாட்களில்."},
        "yield": {"English": "1.5–3.5 tons/ha (hybrids can yield 4+ tons).", "தமிழ்": "2–3 டன்/ஹெக்டேர்."},
        "post_hharvest": {"English": "Threshing, cleaning, drying to 12% moisture, storage in cool dry place.",
                         "தமிழ்": "உலர்த்துதல்."},
        "season": {"English": "Kharif (June-Oct)", "தமிழ்": "காரிப்"},
        "growth_period": {"English": "90-130 days (early 90-100, mid 100-115, late 115-130)", "தமிழ்": "100-120 நாட்கள்"},
        "market_price": 40000,
        "tips": {
            "English": [
                "🫘 Rhizobium japonicum inoculant essential - provides 60-100kg N/ha through fixation",
                "💧 Drought at flowering causes flower and pod abortion",
                "🌡️ Temperature above 38°C causes flower drop",
                "🧪 NPK: 20:60:40 kg/ha. Inoculation reduces N requirement by 75%",
                "🌱 Use certified seeds - farmers' saved seed loses vigor after 2-3 years",
                "🔍 Watch for girdle beetle, semilooper, rust, and anthracnose",
                "📊 Early sowing (June) gives better yields than late sowing (July)"
            ],
            "தமிழ்": [
                "🫘 Rhizobium japonicum இனாக்யூலன்ட் அவசியம் - 60-100kg N/ha வழங்கும்",
                "💧 பூக்கும் போது வறட்சி மகரந்தச் சேர்க்கையை பாதிக்கும்",
                "🧪 NPK: 20:60:40 கிகி/ஹெக்டேர்"
            ]
        },
        "nutrition": {"English": "Protein 40%, Oil 20%, Carbohydrates 25%, Fiber 5%, Isoflavones (antioxidants)", "தமிழ்": "புரதம் 40%, எண்ணெய் 20%"},
        "states": {"English": "Madhya Pradesh, Maharashtra, Rajasthan, Karnataka, Andhra Pradesh, Tamil Nadu", "தமிழ்": "ம.பி., மகாராஷ்டிரா, ராஜஸ்தான்"},
        "varieties": {"English": "JS 93-05, JS 335, NRC 37, MAUS 71, MACS 450, Pusa 16 (vegetable)", "தமிழ்": "ஜேஎஸ் 335, ஜேஎஸ் 93-05"},
        "fertilizer": {"English": "NPK: 20:60:40 kg/ha with Rhizobium inoculation.", "தமிழ்": "NPK: 20:60:40 கிகி/ஹெக்டேர்"},
        "diseases": {"English": "Rust, Anthracnose, Rhizoctonia blight, Bacterial pustule, Yellow mosaic virus", "தமிழ்": "துரு, அந்த்ராக்நோஸ், ரைசோக்டோனியா"},
        "storage": {"English": "Store at 11-12% moisture, below 25°C. Protect from storage pests.", "தமிழ்": "11-12% ஈரப்பதத்தில் குளிர்ந்த இடத்தில் சேமிக்கவும்"}
    },
    "pigeonpea": {
        "image": "https://images.unsplash.com/photo-1606193095537-7dd0a1f0d0c2?w=800&h=600&fit=crop",
        "benefits": {"English": "Premium pulse (22% protein). Nitrogen-fixing (50kg N/ha). Drought-tolerant. Used for dal.",
                     "தமிழ்": "புரதம் நிறைந்த பயறு."},
        "weather": {"English": "Semi-arid tropical, 20–35°C. Tolerates drought and heat. Sensitive to frost.",
                    "தமிழ்": "மிதமான வறண்ட."},
        "soil": {"English": "Well-drained red, black, or sandy loam. pH 5.0-8.0. Avoid waterlogged soils.",
                 "தமிழ்": "நன்கு வடிகால்."},
        "planting": {"English": "June-July (Kharif). 90-120x20-25cm (rainfed), 120-150x20cm (irrigated).",
                     "தமிழ்": "ஜூன்–ஜூலை."},
        "water": {"English": "Rainfed (600-750mm). 1-2 irrigations at flowering if needed. Sensitive to waterlogging.",
                  "தமிழ்": "நீர் தாங்கும்."},
        "harvest": {"English": "150–270 days (early 150-180, mid 180-210, late 210-270). Harvest when 80% pods mature.",
                    "தமிழ்": "150–180 நாட்களில்."},
        "yield": {"English": "1.5–3.5 tons/ha (variety dependent).", "தமிழ்": "1.5–2.5 டன்/ஹெக்டேர்."},
        "post_harvest": {"English": "Sun drying 2-3 days, threshing, cleaning, storage in airtight containers.",
                         "தமிழ்": "கதிரடித்தல்."},
        "season": {"English": "Kharif (June-Mar)", "தமிழ்": "காரிப்"},
        "growth_period": {"English": "150-270 days (varieties range from early to late)", "தமிழ்": "150-180 நாட்கள்"},
        "market_price": 50000,
        "tips": {
            "English": [
                "🌿 Intercrop with short-duration crops (millet, groundnut) for additional income",
                "💧 Avoid waterlogging - causes root rot and wilt",
                "🌡️ Frost at flowering causes 100% flower drop",
                "🧪 NPK: 20:50:20 kg/ha with inoculation. Excess N reduces pod setting",
                "🌱 Prune apical bud at 60-90 DAS to promote branching (early varieties)",
                "🔍 Watch for pod borer, wilt disease, and sterility mosaic virus",
                "📊 Deep planting (8-10cm) in light soils improves drought tolerance"
            ],
            "தமிழ்": [
                "🌿 குறுகிய கால பயிர்களுடன் (மக்கதை, நிலக்கடலை) மாற்று பயிரிடல் மேற்கொள்ளவும்",
                "💧 நீர் தேங்குவதை தவிர்க்கவும் - வேர் சாம் மற்றும் ஊர்ப்பு ஏற்படும்",
                "🧪 NPK: 20:50:20 கிகி/ஹெக்டேர்"
            ]
        },
        "nutrition": {"English": "Protein 22%, Fiber 15%, Iron 5mg, Magnesium 190mg, Molybdenum per 100g", "தமிழ்": "புரதம் 22%, இரும்பு 5மிகி"},
        "states": {"English": "Maharashtra, Karnataka, Gujarat, Andhra Pradesh, Tamil Nadu, Madhya Pradesh", "தமிழ்": "மகாராஷ்டிரா, கர்நாடகா, குஜராத்"},
        "varieties": {"English": "C 11, ICPL 85010, UPAS 120, Manak, Maruti, JKM 189 (early)", "தமிழ்": "சி 11, ஐசிபிஎல் 85010, யுபிஏஎஸ் 120"},
        "fertilizer": {"English": "NPK: 20:50:20 kg/ha with Rhizobium + PSB inoculation.", "தமிழ்": "NPK: 20:50:20 கிகி/ஹெக்டேர்"},
        "diseases": {"English": "Fusarium wilt, Phytophthora blight, Sterility mosaic virus, Pod borer", "தமிழ்": "ஃப்யூசாரியம் ஊர்ப்பு, ஃபைட்டோபத்ரா"},
        "storage": {"English": "Store at 9-11% moisture in airtight containers. Protect from bruchids.", "தமிழ்": "9-11% ஈரப்பதத்தில் காற்றுக்கு அடைபடாத கொள்கலன்களில் சேமிக்கவும்"}
    },
    "greengram": {
        "image": "https://images.unsplash.com/photo-1600618374884-08dd4f6b44d4?w=800&h=600&fit=crop",
        "benefits": {"English": "Quick-maturing pulse (24% protein). Nitrogen-fixing. Used for dal, snacks, and flour.",
                     "தமிழ்": "குறுகிய கால பயறு."},
        "weather": {"English": "Warm and sunny, 25–35°C. Can tolerate drought. Sensitive to frost and high humidity.",
                    "தமிழ்": "சூடான."},
        "soil": {"English": "Well-drained sandy loam to loam. pH 6.0-8.0. Avoid heavy clay and waterlogged soils.",
                 "தமிழ்": "மணல் வண்டல்."},
        "planting": {"English": "Feb-March (spring), June-July (kharif), Aug-Sep (zaid). 30-45x10cm. 3-4cm deep.",
                     "தமிழ்": "மார்ச்–ஏப்ரல்."},
        "water": {"English": "Rainfed (400-600mm). 2-3 light irrigations in drought. Sensitive to waterlogging.",
                  "தமிழ்": "நீர் தேங்கும்."},
        "harvest": {"English": "60–90 days. Harvest when 80% pods turn black and are fully dry.",
                    "தமிழ்": "60–90 நாட்களில்."},
        "yield": {"English": "0.8–1.5 tons/ha (kharif), 1-2 tons (spring/zaid with irrigation).", "தமிழ்": "0.8–1.2 டன்/ஹெக்டேர்."},
        "post_harvest": {"English": "Sun drying, threshing, cleaning, storage in airtight containers.",
                         "தமிழ்": "கதிரடித்தல்."},
        "season": {"English": "Kharif (Jun-Sep), Zaid (Mar-Jun), Rabi (Sep-Dec in south)", "தமிழ்": "காரிப்/ஜைத்"},
        "growth_period": {"English": "60-90 days (early 60-65, mid 70-80, late 85-90)", "தமிழ்": "60-90 நாட்கள்"},
        "market_price": 45000,
        "tips": {
            "English": [
                "🫘 Triplegene (Rhizobium + PSB + Azotobacter) inoculant improves yields by 20-30%",
                "💧 Drought at flowering reduces yield - provide light irrigation if needed",
                "🌡️ High temperature (>40°C) causes flower drop",
                "🧪 NPK: 20:40:20 kg/ha with inoculation. Excess N delays maturity",
                "🌱 Harvest at physiological maturity - leaves should be dry but pods not shattered",
                "🔍 Watch for yellow mosaic virus (transmitted by whitefly), pod borer, and beetles",
                "📊 Best suited for intercropping with cotton, maize, or sorghum"
            ],
            "தமிழ்": [
                "🫘 டிரிப்பில்ஜீன் இனாக்யூலன்ட் மகசூலை 20-30% அதிகரிக்கும்",
                "💧 பூக்கும் போது வறட்சி மகசூலை குறைக்கும்",
                "🧪 NPK: 20:40:20 கிகி/ஹெக்டேர்"
            ]
        },
        "nutrition": {"English": "Protein 24%, Fiber 7%, Iron 4mg, Calcium 132mg, Magnesium per 100g", "தமிழ்": "புரதம் 24%, இரும்பு 4மிகி"},
        "states": {"English": "Rajasthan, Karnataka, Maharashtra, Andhra Pradesh, Tamil Nadu, Odisha", "தமிழ்": "ராஜஸ்தான், கர்நாடகா, மகாராஷ்டிரா"},
        "varieties": {"English": "KM 2241, Meha, IPM 205-7, Pratap (PS 16), PM 5, PS 16 (dwarf)", "தமிழ்": "கேஎம் 2241, மேகா, ஐபிஎம் 205-7"},
        "fertilizer": {"English": "NPK: 20:40:20 kg/ha with Triplegene inoculation.", "தமிழ்": "NPK: 20:40:20 கிகி/ஹெக்டேர்"},
        "diseases": {"English": "Yellow mosaic virus, Anthracnose, Powdery mildew, Macrophomina blight", "தமிழ்": "மஞ்சள் மொசைக் வைரஸ், அந்த்ராக்நோஸ்"},
        "storage": {"English": "Store at 9-11% moisture in airtight containers. Protect from bruchids with neem oil.", "தமிழ்": "9-11% ஈரப்பதத்தில் காற்றுக்கு அடைபடாத கொள்கலன்களில் சேமிக்கவும்"}
    },
    "blackgram": {
        "image": "https://images.unsplash.com/photo-1600697396359-23cff86cc8d4?w=800&h=600&fit=crop",
        "benefits": {"English": "High-protein pulse (24%). Nitrogen-fixing. Used for dal, papad, and pickles.",
                     "தமிழ்": "உயர் புரத பயறு."},
        "weather": {"English": "Warm and humid, 25–35°C. More tolerant to humidity than greengram. Sensitive to frost.",
                    "தமிழ்": "சூடான."},
        "soil": {"English": "Well-drained loamy to clay loam. pH 6.0-8.0. Tolerant to slight salinity.",
                 "தமிழ்": "வண்டல் மண்."},
        "planting": {"English": "June-July (Kharif), Oct-Nov (Rabi). 30-45x10cm. 3-4cm deep.",
                     "தமிழ்": "ஜூன்–ஜூலை."},
        "water": {"English": "Rainfed (500-700mm). Light irrigation at flowering if needed. Sensitive to waterlogging.",
                  "தமிழ்": "ஹலகா பாசனம்."},
        "harvest": {"English": "70–120 days (early 70-80, late 100-120). Harvest when pods turn black.",
                    "தமிழ்": "70–90 நாட்களில்."},
        "yield": {"English": "1–2 tons/ha (kharif), 1.5-2.5 tons (rabi with irrigation).", "தமிழ்": "0.8–1.2 டன்/ஹெக்டேர்."},
        "post_harvest": {"English": "Sun drying, threshing, cleaning, storage in cool dry place.",
                         "தமிழ்": "கதிரடித்தல்."},
        "season": {"English": "Kharif (Jun-Oct), Rabi (Oct-Feb)", "தமிழ்": "காரிப்/ரபி"},
        "growth_period": {"English": "70-120 days", "தமிழ்": "70-90 நாட்கள்"},
        "market_price": 42000,
        "tips": {
            "English": [
                "🫘 Rhizobium + PSB inoculation essential for N fixation - saves 25-30kg N/ha",
                "💧 Water stagnation causes root rot - ensure good drainage",
                "🌡️ Kharif crop more prone to diseases due to humidity - choose resistant varieties",
                "🧪 NPK: 20:40:20 kg/ha with inoculation",
                "🌱 Blackgram responds well to split N application",
                "🔍 Watch for anthracnose, cercospora leaf spot, yellow mosaic virus, and pod borer",
                "📊 Ideal intercrop with cotton, sugarcane, or pearl millet"
            ],
            "தமிழ்": [
                "🫘 Rhizobium + PSB இனாக்யூலன்ட் N சரிச்சயிப்புக்கு அவசியம் - 25-30kg N/ha மிச்சம்",
                "💧 நீர் தேங்குவது வேர் சாம் ஏற்படுத்தும்",
                "🧪 NPK: 20:40:20 கிகி/ஹெக்டேர்"
            ]
        },
        "nutrition": {"English": "Protein 24%, Fiber 6%, Iron 4mg, Calcium 138mg, Potassium per 100g", "தமிழ்": "புரதம் 24%, இரும்பு 4மிகி"},
        "states": {"English": "Madhya Pradesh, Andhra Pradesh, Tamil Nadu, Karnataka, Maharashtra, Gujarat", "தமிழ்": "ம.பி., ஆந்திரா, தமிழ்நாடு"},
        "varieties": {"English": "TAU 1, LBG 625 (Kharif), VBN 6, MDU 1, Pant Urd 31", "தமிழ்": "டிஏயு 1, எல்பிஜி 625"},
        "fertilizer": {"English": "NPK: 20:40:20 kg/ha with Rhizobium + PSB inoculation.", "தமிழ்": "NPK: 20:40:20 கிகி/ஹெக்டேர்"},
        "diseases": {"English": "Anthracnose, Yellow mosaic virus, Powdery mildew, Leaf crinkle virus", "தமிழ்": "அந்த்ராக்நோஸ், மஞ்சள் மொசைக் வைரஸ்"},
        "storage": {"English": "Store at 10-12% moisture in airtight containers. Sun-dry before storage.", "தமிழ்": "10-12% ஈரப்பதத்தில் காற்றுக்கு அடைபடாத கொள்கலன்களில் சேமிக்கவும்"}
    },
    "jute": {
        "image": "https://images.unsplash.com/photo-1591088398332-8a7791972843?w=800&h=600&fit=crop",
        "benefits": {"English": "Golden fiber - eco-friendly textile. Used for sacking, carpet backing, paper, geotextiles.",
                     "தமிழ்": "நார் பயிர்."},
        "weather": {"English": "Hot and humid; 24–37°C. Requires 1500-2500mm rainfall. Tropical climate essential.",
                    "தமிழ்": "சூடான மற்றும் ஈரப்பதமான."},
        "soil": {"English": "Deep alluvial, loamy soil with good moisture. pH 5.0-7.5. River delta soils ideal.",
                 "தமிழ்": "ஆழமான வண்டல் மண்."},
        "planting": {"English": "March-May (early), June-July (late). 25x10cm for Tossa, 20x8cm for Capsularis.",
                     "தமிழ்": "மார்ச்–மே."},
        "water": {"English": "1200-1500mm through monsoon. Flood irrigation weekly. Critical at early growth.",
                  "தமிழ்": "அதிக பாசனம்."},
        "harvest": {"English": "100–150 days. Harvest at flowering stage for best fiber quality.",
                    "தமிழ்": "120–150 நாட்களில்."},
        "yield": {"English": "2–3.5 tons/ha fiber. 5-7 tons/ha seed.", "தமிழ்": "2–3 டன்/ஹெக்டேர்."},
        "post_harvest": {"English": "Retting in water (7-21 days), stripping, washing, drying.",
                         "தமிழ்": "நார் பிரித்தல்."},
        "season": {"English": "Kharif (Mar-Oct)", "தமிழ்": "காரிப்"},
        "growth_period": {"English": "100-150 days", "தமிழ்": "120-150 நாட்கள்"},
        "market_price": 4500,
        "tips": {
            "English": [
                "🧵 Harvest at 50% flowering - delayed harvest reduces fiber quality",
                "💧 Quality retting requires clean flowing water at 25-35°C",
                "🌡️ High humidity (80-90%) during retting essential for good fiber",
                "🧪 NPK: 60:30:30 kg/ha. Nitrogen improves fiber length but reduces strength",
                "🌱 Ribbon retting technology (in tanks) gives 20-30% better fiber",
                "🔍 Watch for stem weevil, leaf caterpillar, and anthracnose",
                "📊 Intercrop with legumes (mung, urd) for additional income"
            ],
            "தமிழ்": [
                "🧵 50% பூக்கும் போது அறுவடை - தாமதம் பாலிபர் தரத்தை குறைக்கும்",
                "💧 தரம் பெற ரெட்டிங் 25-35°C தண்ணீரில் 7-21 நாட்கள் தேவை",
                "🧪 NPK: 60:30:30 கிகி/ஹெக்டேர்"
            ]
        },
        "nutrition": {"English": "Fiber: Cellulose 65%, Hemicellulose 22%, Lignin 12%. Seeds: Oil 15-20%", "தமிழ்": "நார்: செல்லுலோஸ் 65%"},
        "states": {"English": "West Bengal (80% production), Assam, Odisha, Bihar, Andhra Pradesh", "தமிழ்": "மேற்கு வங்கம் (80% உற்பத்தி), அசாம்"},
        "varieties": {"English": "JRO 524 (Tossa), JRO 8432 (Tossa), KC 3 (Capsularis), Reba B1", "தமிழ்": "ஜேஆர்ஓ 524 (தோஸ்ஸா), கேசி 3 (கேப்சுலரிஸ்)"},
        "fertilizer": {"English": "NPK: 60:30:30 kg/ha. Foliar micronutrients improve fiber quality.", "தமிழ்": "NPK: 60:30:30 கிகி/ஹெக்டேர்"},
        "diseases": {"English": "Anthracnose, Black band disease, Stem rot, Root knot nematode", "தமிழ்": "அந்த்ராக்நோஸ், கருப்பு பட்டை நோய்"},
        "storage": {"English": "Baled fiber stored in dry godowns. Moisture below 12%.", "தமிழ்": "12% ஈரப்பதத்திற்கும் குறைவாக உள்ள உலர்ந்த கிடங்குகளில் சேமிக்கவும்"}
    },
    "bajra": {
        "image": "https://images.unsplash.com/photo-1536304929831-ee1ca9d44906?w=800&h=600&fit=crop",
        "benefits": {"English": "Poor man's staple - highly nutritious millet. Iron-rich, gluten-free. Drought-resistant champion.",
                     "தமிழ்": "வறட்சி எதிர்ப்பு மக்கதை."},
        "weather": {"English": "Hot and dry; 25–38°C. One of most drought-resistant cereals. Tolerates high temps (42°C).",
                    "தமிழ்": "சூடான மற்றும் வறண்ட."},
        "soil": {"English": "Sandy loam to loam, well-drained. pH 5.5-8.0. Thrives in marginal soils.",
                 "தமிழ்": "மணல் வண்டல்."},
        "planting": {"English": "June-July (kharif), March-April (summer). 45-60x10-15cm. 3-4cm deep.",
                     "தமிழ்": "ஜூன்–ஜூலை."},
        "water": {"English": "Rainfed (200-400mm) - minimal water requirement. Can survive with just 2-3 irrigations.",
                  "தமிழ்": "மழையை நம்பிய."},
        "harvest": {"English": "75–110 days. Harvest when grain moisture 15-20% and ears bend downward.",
                    "தமிழ்": "75–90 நாட்களில்."},
        "yield": {"English": "1.5–3 tons/ha (rainfed), 3-4 tons (irrigated).", "தமிழ்": "1.5–2.5 டன்/ஹெக்டேர்."},
        "post_harvest": {"English": "Sun drying, threshing, cleaning, storage in airtight containers.",
                         "தமிழ்": "கதிரடித்தல்."},
        "season": {"English": "Kharif (Jun-Oct)", "தமிழ்": "காரிப்"},
        "growth_period": {"English": "75-110 days", "தமிழ்": "75-90 நாட்கள்"},
        "market_price": 20000,
        "tips": {
            "English": [
                "🌾 Hybrid bajra yields 40-50% more than local varieties",
                "💧 Excess rainfall/water causes lodging - keep it dry",
                "🌡️ Best suited for regions receiving <600mm rainfall",
                "🧪 NPK: 40:20:20 kg/ha. Responds well to zinc and iron in deficient soils",
                "🌱 Line sowing with seed drill ensures uniform stand",
                "🔍 Watch for downy mildew, ergot, and shoot fly",
                "📊 Ideal for intercropping with legumes (mung, cowpea)"
            ],
            "தமிழ்": [
                "🌾 ஹைப்ரிட் பஜ்ரா உள்ளூர் разновидности ல் 40-50% அதிக மகசூல் தரும்",
                "💧 அதிக மழை/தண்ணீர் குலிகேசன் ஏற்படுத்தும்",
                "🧪 NPK: 40:20:20 கிகி/ஹெக்டேர்"
            ]
        },
        "nutrition": {"English": "Protein 12%, Fiber 8%, Iron 8mg, Magnesium 285mg, Niacin per 100g", "தமிழ்": "புரதம் 12%, இரும்பு 8மிகி"},
        "states": {"English": "Rajasthan, Maharashtra, Gujarat, Haryana, Uttar Pradesh, Tamil Nadu", "தமிழ்": "ராஜஸ்தான், மகாராஷ்டிரா, குஜராத்"},
        "varieties": {"English": "HHB 67, HHB 197, ICTP 8203, Raj 171, Pusa 605, RHB 233", "தமிழ்": "எச்டிபி 67, எச்டிபி 197"},
        "fertilizer": {"English": "NPK: 40:20:20 kg/ha. ZnSO4 25kg/ha in Zn-deficient soils.", "தமிழ்": "NPK: 40:20:20 கிகி/ஹெக்டேர்"},
        "diseases": {"English": "Downy mildew, Ergot, Smut, Green ear disease, Rust", "தமிழ்": "டவுனி மில்டியூ, ஏர்காட், ஸ்மட்"},
        "storage": {"English": "Store at 12% moisture. Protect from storage pests. Can store 2-3 years.", "தமிழ்": "12% ஈரப்பதத்தில் காற்றுக்கு அடைபடாத கொள்கலன்களில் சேமிக்கவும்"}
    },
    "jowar": {
        "image": "https://images.unsplash.com/photo-1560485377-5e50159f3365?w=800&h=600&fit=crop",
        "benefits": {"English": "Versatile dryland cereal. Used for food, fodder, biofuel, and bio-based products. Tolerant to heat and drought.",
                     "தமிழ்": "ஊட்டமான மக்கதை."},
        "weather": {"English": "Warm and semi-arid; 25–35°C. Drought-tolerant once established. Can withstand 42°C.",
                    "தமிழ்": "சூடான."},
        "soil": {"English": "Deep black cotton soil, well-drained. pH 5.5-8.5. Adaptable to various soils.",
                 "தமிழ்": "கருங்கல் மண்."},
        "planting": {"English": "June-July (kharif), Oct-Nov (rabi). 45-60x15-20cm. 3-4cm deep.",
                     "தமிழ்": "ஜூன்–ஜூலை."},
        "water": {"English": "Rainfed (350-450mm) or limited irrigation. Critical at flowering and grain filling.",
                  "தமிழ்": "மிதமான பாசனம்."},
        "harvest": {"English": "90–130 days. Harvest when grain moisture 18-20% and leaves yellow.",
                    "தமிழ்": "90–120 நாட்களில்."},
        "yield": {"English": "1.5–4 tons/ha grain (rainfed 1.5-2.5, irrigated 3-4). Fodder 4-6 tons/ha.", "தமிழ்": "2–3 டன்/ஹெக்டேர்."},
        "post_harvest": {"English": "Sun drying, threshing, cleaning, storage.",
                         "தமிழ்": "கதிரடித்தல்."},
        "season": {"English": "Kharif (Jun-Oct), Rabi (Oct-Feb)", "தமிழ்": "காரிப்"},
        "growth_period": {"English": "90-130 days", "தமிழ்": "90-120 நாட்கள்"},
        "market_price": 21000,
        "tips": {
            "English": [
                "🌾 Sweet sorghum (SSV) varieties used for jaggery and ethanol production",
                "💧 Drought during grain filling reduces grain weight significantly",
                "🌡️ Frost at boot stage causes complete crop failure",
                "🧪 NPK: 60:30:30 kg/ha. Drip fertigation improves water use efficiency by 50%",
                "🌱 thinning to 2 plants/hill at 21 DAS improves grain quality",
                "🔍 Watch for shoot fly, stem borer, grain mold, and striga weed",
                "📊 Dual-purpose varieties give both grain and quality fodder"
            ],
            "தமிழ்": [
                "🌾 இனிப்பு சோர்கம் (SSV) разновидности சர்க்கரை மற்றும் எத்தனால் உற்பத்திக்கு பயன்படுகிறது",
                "💧 தானிய நிரப்பும் போது வறட்சி தானிய எடையை குறைக்கும்",
                "🧪 NPK: 60:30:30 கிகி/ஹெக்டேர்"
            ]
        },
        "nutrition": {"English": "Protein 10%, Carbohydrates 68%, Fiber 6%, Iron 4mg, B vitamins per 100g", "தமிழ்": "புரதம் 10%, கார்போஹைட்ரேட் 68%"},
        "states": {"English": "Maharashtra, Karnataka, Andhra Pradesh, Madhya Pradesh, Tamil Nadu, Gujarat", "தமிழ்": "மகாராஷ்டிரா, கர்நாடகா, ஆந்திரா"},
        "varieties": {"English": "CSV 15, SPV 1411, CSH 14 (hybrid), RSSV 9 (sweet), PSP 1 (forage)", "தமிழ்": "சிஎஸ்வி 15, எஸ்பிவி 1411, சிஎஸ்எச் 14"},
        "fertilizer": {"English": "NPK: 60:30:30 kg/ha. Foliar Zn and Fe at heading.", "தமிழ்": "NPK: 60:30:30 கிகி/ஹெக்டேர்"},
        "diseases": {"English": "Grain mold, Anthracnose, Rust, Downy mildew, Ergot", "தமிழ்": "தானிய பூசணம், அந்த்ராக்நோஸ்"},
        "storage": {"English": "Store at 12-13% moisture. Protect from storage pests and birds.", "தமிழ்": "12-13% ஈரப்பதத்தில் சேமிக்கவும்"}
    },
    "ragi": {
        "image": "https://images.unsplash.com/photo-1569869014454-5e8761a72f21?w=800&h=600&fit=crop",
        "benefits": {"English": "Super millet - richest in calcium (350mg/100g). Diabetic-friendly, gluten-free. Highly drought-tolerant.",
                     "தமிழ்": "ஊட்டமான மக்கதை; கால்சியம் நிறைந்த."},
        "weather": {"English": "Warm; 20–32°C. Can tolerate drought and poor soils. Adapts to high altitudes.",
                    "தமிழ்": "சூடான."},
        "soil": {"English": "Red, sandy, laterite, or black soils. pH 5.0-8.0. Tolerant to low fertility.",
                 "தமிழ்": "சிவப்பு மண்."},
        "planting": {"English": "May-August (kharif), Feb-March (zaid). Broadcasting or line sowing 30x10cm.",
                     "தமிழ்": "மே–ஆகஸ்ட்."},
        "water": {"English": "Rainfed (500-700mm) - one of most drought-resistant millets. 1-2 supplemental irrigations if needed.",
                  "தமிழ்": "மழை."},
        "harvest": {"English": "100–150 days (finger millet), 65-70 days (proso ragi). Harvest when grain hardens.",
                    "தமிழ்": "100–130 நாட்களில்."},
        "yield": {"English": "2–4 tons/ha grain (barnyard 2-3 tons).", "தமிழ்": "2–3 டன்/ஹெக்டேர்."},
        "post_harvest": {"English": "Sun drying, dehusking, milling into flour. Malt production for infants.",
                         "தமிழ்": "கதிரடித்தல்."},
        "season": {"English": "Kharif (May-Dec), Zaid (Feb-Jun)", "தமிழ்": "காரிப்/ஜைத்"},
        "growth_period": {"English": "100-150 days (finger), 65-70 days (proso)", "தமிழ்": "100-130 நாட்கள்"},
        "market_price": 22000,
        "tips": {
            "English": [
                "🦶 Finger millet has highest calcium among all cereals - excellent for bone health",
                "💧 Matures well even with limited rainfall - ideal for rainfed farming",
                "🌡️ Can be grown up to 2000m altitude",
                "🧪 NPK: 40:20:20 kg/ha. Responds well to organic manures",
                "🌱 Transplanting at 25 DAS improves yields by 15-20%",
                "🔍 Watch for finger millet blast, armyworm, and weeds",
                "📊 Excellent for intercropping with legumes and other millets"
            ],
            "தமிழ்": [
                "🦶 ஃபிங்கர் மில்லெட் அனைத்து தானியங்களில் அதிக கால்சியம் கொண்டது - எலும்பு ஆரோக்கியத்திற்கு சிறந்தது",
                "💧 வரையறுக்கப்பட்ட மழையில் கூட நன்றாக முதிர்ச்சி அடைகிறது",
                "🧪 NPK: 40:20:20 கிகி/ஹெக்டேர்"
            ]
        },
        "nutrition": {"English": "Calcium 350mg, Protein 8%, Fiber 3%, Iron 4mg, Magnesium 137mg per 100g", "தமிழ்": "கால்சியம் 350மிகி, புரதம் 8%"},
        "states": {"English": "Karnataka, Tamil Nadu, Andhra Pradesh, Uttarakhand, Maharashtra, Odisha", "தமிழ்": "கர்நாடகா, தமிழ்நாடு, ஆந்திரா"},
        "varieties": {"English": "GPU 28, GPU 67, KMR 301, VL 352, HR 374 (finger); PR 1, K 2 (proso)", "தமிழ்": "ஜேபிடியு 28, ஜேபிடியு 67, கேஎம்ஆர் 301"},
        "fertilizer": {"English": "NPK: 40:20:20 kg/ha. FYM 5t/ha improves yields.", "தமிழ்": "NPK: 40:20:20 கிகி/ஹெக்டேர்"},
        "diseases": {"English": "Blast, Cercospora leaf spot, Foot rot, Viral diseases", "தமிழ்": "பிளாஸ்ட், சர்கோஸ்போரா இலை புள்ளி"},
        "storage": {"English": "Store at 12% moisture. Can be stored for years. Malt easily digestible.", "தமிழ்": "12% ஈரப்பதத்தில் சேமிக்கவும். ஆண்டுக்கணக்கில் சேமிக்கலாம்"}
    },
    "barley": {
        "image": "https://images.unsplash.com/photo-1574068468668-a05a11f871da?w=800&h=600&fit=crop",
        "benefits": {"English": "Versatile cereal - food, feed, malt (beer industry), and health foods. Low gluten, high fiber.",
                     "தமிழ்": "குளிர் பருவ தானியம்."},
        "weather": {"English": "Cool and dry; 10–25°C. Frost-tolerant. Can grow in higher altitudes.",
                    "தமிழ்": "குளிர்ச்சியான."},
        "soil": {"English": "Well-drained loamy to sandy loam. pH 6.0-8.0. Tolerates salinity better than wheat.",
                 "தமிழ்": "வண்டல் மண்."},
        "planting": {"English": "Nov-Dec (hills: Mar-Apr). 23-25cm row spacing. 4-5cm deep.",
                     "தமிழ்": "நவம்பர்–டிசம்பர்."},
        "water": {"English": "Rainfed (300-500mm) or limited irrigation. 2-3 irrigations in rabi.",
                  "தமிழ்": "ஹலகா பாசனம்."},
        "harvest": {"English": "90–130 days. Harvest when grain moisture 14-16%.",
                    "தமிழ்": "100–120 நாட்களில்."},
        "yield": {"English": "2–5 tons/ha (food types 2-3, malt types 3-5).", "தமிழ்": "2–4 டன்/ஹெக்டேர்."},
        "post_harvest": {"English": "Sun drying, threshing, cleaning, storage.",
                         "தமிழ்": "கதிரடித்தல்."},
        "season": {"English": "Rabi (Nov-Mar), Hills (Mar-Oct)", "தமிழ்": "ரபி"},
        "growth_period": {"English": "90-130 days", "தமிழ்": "100-120 நாட்கள்"},
        "market_price": 18000,
        "tips": {
            "English": [
                "🍺 Malt barley varieties (DWRB 73, DWRB 91) have strict quality parameters",
                "💧 Excess irrigation causes lodging - keep it moderate",
                "🌡️ More tolerant to salinity and alkalinity than wheat",
                "🧪 NPK: 60:30:20 kg/ha for grain, 80:40:30 for malt",
                "🌱 Hooded varieties better for feed, awned for grain",
                "🔍 Watch for rust, loose smut, and aphid attack",
                "📊 Can be grown in rice fallows after paddy harvest"
            ],
            "தமிழ்": [
                "🍺 மால்ட் பார்லி разновидности (DWRB 73, DWRB 91) கடுமையான தர அளவுருக்களைக் கொண்டுள்ளன",
                "💧 அதிக பாசனம் குலிகேசன் ஏற்படுத்தும்",
                "🧪 NPK: 60:30:20 கிகி/ஹெக்டேர்"
            ]
        },
        "nutrition": {"English": "Carbohydrates 73%, Protein 12%, Fiber 6%, Selenium 28mcg, Manganese per 100g", "தமிழ்": "கார்போஹைட்ரேட் 73%, புரதம் 12%"},
        "states": {"English": "Rajasthan, Uttar Pradesh, Madhya Pradesh, Punjab, Haryana, Himachal Pradesh", "தமிழ்": "ராஜஸ்தான், உ.பி., ம.பி., பஞ்சாப்"},
        "varieties": {"English": "DWRB 73, DWRB 91 (malt), RD 2552, RD 2624, K 603, BH 393 (food)", "தமிழ்": "டபிள்யூஆர்பி 73, ஆர்டி 2552"},
        "fertilizer": {"English": "NPK: 60:30:20 kg/ha. Balanced nutrition for malt quality.", "தமிழ்": "NPK: 60:30:20 கிகி/ஹெக்டேர்"},
        "diseases": {"English": "Loose smut, Covered smut, Leaf rust, Powdery mildew, Net blotch", "தமிழ்": "உதிர் துரு, கவர் சாம், இலை துரு"},
        "storage": {"English": "Store at 12-13% moisture. Malt barley requires stricter quality control.", "தமிழ்": "12-13% ஈரப்பதத்தில் சேமிக்கவும்"}
    },
    "garlic": {
        "image": "https://images.unsplash.com/photo-1540148426945-6cf22a6b2383?w=800&h=600&fit=crop",
        "benefits": {"English": "Medicinal powerhouse - allicin (antibiotic), antioxidants. Used in cooking, pickles, medicinal syrups.",
                     "தமிழ்": "மருத்துவ பயிர்."},
        "weather": {"English": "Cool climate; 15–25°C during growth. Requires cool period for bulb formation. Prefers dry weather at maturity.",
                    "தமிழ்": "குளிர்ச்சியான."},
        "soil": {"English": "Loamy to sandy loam, rich in organic matter. pH 6.0-7.5. Well-drained essential.",
                 "தமிழ்": "வண்டல் மண்."},
        "planting": {"English": "Oct-Nov (Rabi). Plant individual cloves 5-7cm deep, 10-15cm apart. 400-500kg cloves/ha.",
                     "தமிழ்": "அக்டோபர்–நவம்பர்."},
        "water": {"English": "300-500mm. Light frequent irrigation. Stop 2-3 weeks before harvest.",
                  "தமிழ்": "தவறாத பாசனம்."},
        "harvest": {"English": "120–160 days when 50% leaves turn yellow and dry. Harvest in morning.",
                    "தமிழ்": "120–150 நாட்களில்."},
        "yield": {"English": "8–20 tons/ha fresh (10-15 tons typical).", "தமிழ்": "10–15 டன்/ஹெக்டேர்."},
        "post_harvest": {"English": "Cure in shade for 7-10 days. Clean roots and outer leaves. Store in ventilated conditions.",
                         "தமிழ்": "உலர்த்துதல்."},
        "season": {"English": "Rabi (Oct-Apr)", "தமிழ்": "ரபி"},
        "growth_period": {"English": "120-160 days", "தமிழ்": "120-150 நாட்கள்"},
        "market_price": 80000,
        "tips": {
            "English": [
                "🧄 Use large, healthy cloves for planting - bigger cloves = bigger bulbs",
                "💧 Avoid water stagnation - garlic is highly sensitive to waterlogging",
                "🌡️ Bulb formation requires 10-13°C for 2-3 weeks (vernalization)",
                "🧪 NPK: 60:80:60 kg/ha. Heavy P for root and bulb development",
                "🌱 Remove scapes (flower stalks) to increase bulb size by 20-30%",
                "🔍 Watch for stem nematode, purple blotch, and rust",
                "📊 Mulching with straw reduces weed competition and conserves moisture"
            ],
            "தமிழ்": [
                "🧄 பெரிய, ஆரோக்கியமான பல் பகுதிகளை நடவு மேற்கொள்ளவும்",
                "💧 நீர் தேங்குவதை தவிர்க்கவும் - வெள்ளைப்பூண்டு உணர்திறன் கொண்டது",
                "🧪 NPK: 60:80:60 கிகி/ஹெக்டேர்"
            ]
        },
        "nutrition": {"English": "Manganese 23%, Vitamin B6 30%, Vitamin C 52%, Allicin (antimicrobial) per 100g", "தமிழ்": "மanganese 23%, வைட்டமின் சி 52%"},
        "states": {"English": "Gujarat, Madhya Pradesh, Rajasthan, Uttar Pradesh, Tamil Nadu, Punjab", "தமிழ்": "குஜராத், ம.பி., ராஜஸ்தான்"},
        "varieties": {"English": "G 282, G 323, Bhima Purple, Yamuna Safed, JG 14, Rajouri Garlic", "தமிழ்": "ஜி 282, ஜி 323, பீமா பர்பிள்"},
        "fertilizer": {"English": "NPK: 60:80:60 kg/ha. FYM 20t/ha. Foliar S at bulb formation.", "தமிழ்": "NPK: 60:80:60 கிகி/ஹெக்டேர்"},
        "diseases": {"English": "Purple blotch, Rust, Stem nematode, Fusarium basal rot, Penicillium rot", "தமிழ்": "ஊதா பட்டை, துரு, ஸ்டெம் நெமாடோட்"},
        "storage": {"English": "Store at 0°C, 65-70% RH. Can store 6-9 months. Avoid moisture to prevent sprouting.", "தமிழ்": "0°C இல் காற்றோட்ட கிடங்குகளில் சேமிக்கவும்"}
    },
    "tea": {
        "image": "https://images.unsplash.com/photo-1564890369478-c89ca6d9cde9?w=800&h=600&fit=crop",
        "benefits": {"English": "India's largest beverage industry. Contains catechins, caffeine. Used for black, green, white tea.",
                     "தமிழ்": "முக்கிய பான பயிர்."},
        "weather": {"English": "Cool and humid; 13–28°C. 1500-3000mm rainfall. Altitude 600-2200m improves quality.",
                    "தமிழ்": "குளிர்ச்சியான மற்றும் ஈரப்பதமான."},
        "soil": {"English": "Deep, well-drained acidic loam (pH 4.5-5.5). Rich in organic matter. High iron oxide desirable.",
                 "தமிழ்": "அமில வண்டல் மண்."},
        "planting": {"English": "June-Sep (south), Mar-Apr (north). 1.2-1.5m spacing. Shade trees 25-30% canopy.",
                     "தமிழ்": "ஆண்டு முழுவதும்."},
        "water": {"English": "1200-2500mm well-distributed rainfall. Drip irrigation in dry season.",
                  "தமிழ்": "தவறாத மழை."},
        "harvest": {"English": "Plucking starts 3-4 years after planting. Pluck every 7-10 days (flush harvest).",
                    "தமிழ்": "3-4 ஆண்டுகளில்."},
        "yield": {"English": "1.5–3.5 tons/ha made tea (orthodox 1.5-2, CTC 2-3.5).", "தமிழ்": "1.5–2 டன்/ஹெக்டேர்."},
        "post_harvest": {"English": "Withering (8-18hrs), rolling, fermentation (45-90min), drying (18-20min), sorting.",
                         "தமிழ்": "பதப்படுத்துதல்."},
        "season": {"English": "Year-round (peak Mar-Oct)", "தமிழ்": "ஆண்டு முழுவதும்"},
        "growth_period": {"English": "Perennial (economically viable 50-60 years)", "தமிழ்": "ஆண்டு முழுவதும்"},
        "market_price": 150000,
        "tips": {
            "English": [
                "🍵 Two leaves and a bud - standard plucking criterion for quality",
                "💧 Shade trees (Silver Oak) improve quality by 15-20% in hot climates",
                "🌡️ Cool nights and warm days at high altitude produce premium flavor",
                "🧪 NPK: 200:80:80 kg/ha. Magnesium critical for quality",
                "🌱 Pruning every 3-4 years maintains plant vigor",
                "🔍 Watch for tea mosquito bug, tea leafhopper, blister blight, and root diseases",
                "📊 Shade regulation to 25-30% canopy optimizes photosynthesis"
            ],
            "தமிழ்": [
                "🍵 இரண்டு இலைகள் மற்றும் ஒரு முளை - தரத்திற்கான நிலையான பிளக்கிங் அளவுகோல்",
                "💧 நிழல் மரங்கள் (சில்வர் ஓக்) சூடான காலநிலையில் தரத்தை 15-20% மேம்படுத்துகின்றன",
                "🧪 NPK: 200:80:80 கிகி/ஹெக்டேர்"
            ]
        },
        "nutrition": {"English": "Caffeine 3%, Polyphenols 20-30%, Catechin 15%, Vitamin C 250mg per 100g", "தமிழ்": "காஃபின் 3%, பாலிஃபீனால் 20-30%"},
        "states": {"English": "Assam (45% production), West Bengal (Darjeeling, Dooars), Tamil Nadu (Nilgiris), Kerala", "தமிழ்": "அசாம், மேற்கு வங்கம், தமிழ்நாடு (நீலகிரி), கேரளா"},
        "varieties": {"English": "Assam type (China, Manipuri, Cambod), Darjeeling clones (TV series), AV2 (aroma)", "தமிழ்": "அசாம் வகை, தார்ஜீலிங் குளோன்கள்"},
        "fertilizer": {"English": "NPK: 200:80:80 kg/ha. MgO 20kg/ha. Foliar micronutrients.", "தமிழ்": "NPK: 200:80:80 கிகி/ஹெக்டேர்"},
        "diseases": {"English": "Blister blight, Grey blight, Root rot, Tea mosquito bug, Leafhopper", "தமிழ்": "பிளிஸ்டர் ப்ளைட், கிரே ப்ளைட், வேர் சாம்"},
        "storage": {"English": "Store in cool dry place. Vacuum-pack for long storage. Protect from moisture and odors.", "தமிழ்": "குளிர்ந்த உலர்ந்த இடத்தில் சேமிக்கவும்"}
    },
    "coffee": {
        "image": "https://images.unsplash.com/photo-1447933601403-0c6688de566e?w=800&h=600&fit=crop",
        "benefits": {"English": "India's premium export commodity. Arabica (specialty), Robusta (instant coffee). Contains caffeine and antioxidants.",
                     "தமிழ்": "உயர் மதிப்பு பான பயிர்."},
        "weather": {"English": "Cool and humid; 15–28°C. Altitude 1000-2000m ideal. Well-distributed rainfall 1500-2500mm.",
                    "தமிழ்": "குளிர்ச்சியான மற்றும் ஈரப்பதமான."},
        "soil": {"English": "Rich, well-drained loamy soil with good humus. pH 5.5-6.5. Deep soil preferred.",
                 "தமிழ்": "வளமான வண்டல் மண்."},
        "planting": {"English": "May-June (southwest monsoon). 2-2.5m spacing. Shade trees essential (Silver Oak, Erythrina).",
                     "தமிழ்": "ஜூன்–ஜூலை."},
        "water": {"English": "1500-2500mm well-distributed rainfall. Drip irrigation essential in dry months (Nov-May).",
                  "தமிழ்": "தவறாத பாசனம்."},
        "harvest": {"English": "Arabica: Oct-Feb (main), Robusta: Nov-Mar. 3-4 years after planting. Selective hand picking.",
                    "தமிழ்": "3-4 ஆண்டுகளில்."},
        "yield": {"English": "Arabica 0.8-1.5 tons/ha, Robusta 1-2.5 tons/ha green coffee.", "தமிழ்": "0.8–1.5 டன்/ஹெக்டேர்."},
        "post_harvest": {"English": "Wet processing (pulping, fermentation 24-48hrs, washing, drying 5-14 days) or dry processing.",
                         "தமிழ்": "பதப்படுத்துதல்."},
        "season": {"English": "Year-round (main harvest Oct-Mar)", "தமிழ்": "ஆண்டு முழுவதும்"},
        "growth_period": {"English": "Perennial (economically viable 30-40 years)", "தமிழ்": "ஆண்டு முழுவதும்"},
        "market_price": 180000,
        "tips": {
            "English": [
                "☕ Arabica needs more care - sensitive to pests, needs higher altitude (1200-2000m)",
                "💧 Robusta more resilient - tolerates lower altitude (600-1000m) and is disease-resistant",
                "🌳 Shade trees reduce temperature, conserve moisture, and improve bean quality",
                "🧪 NPK: 100:50:100 kg/ha. Magnesium and zinc critical for cherry development",
                "🌱 Organic farming practices gaining popularity - coffee is India-Organic certified",
                "🔍 Watch for coffee white stem borer, berry borer, leaf rust, and anthracnose",
                "📊 Intercrop with black pepper, cardamom, or banana for additional income"
            ],
            "தமிழ்": [
                "☕ அராபிகா அதிக கவனம் தேவை - பூச்சிகளுக்கு உணர்திறன், உயர் உயரம் தேவை (1200-2000மீ)",
                "💧 ரோபஸ்டா அதிக பொருத்தமான - குறைந்த உயரம் மற்றும் நோய் எதிர்ப்பு தாங்கும்",
                "🧪 NPK: 100:50:100 கிகி/ஹெக்டேர்"
            ]
        },
        "nutrition": {"English": "Caffeine 1.2% (Arabica) / 2.2% (Robusta), Chlorogenic acid, Antioxidants per 100g", "தமிழ்": "காஃபின் 1.2% (அராபிகா) / 2.2% (ரோபஸ்டா)"},
        "states": {"English": "Karnataka (67% - Kodagu, Chikmagalur), Kerala (23%), Tamil Nadu (8% - Nilgiris)", "தமிழ்": "கர்நாடகா (67%), கேரளா (23%), தமிழ்நாடு (8%)"},
        "varieties": {"English": "Arabica: Cauvery, SL 795, SL 9. Robusta: S.274, BR varieties, CxR", "தமிழ்": "அராபிகா: காவேரி, SL 795. ரோபஸ்டா: S.274"},
        "fertilizer": {"English": "NPK: 100:50:100 kg/ha. FYM 10t/ha. Foliar Mg, Zn, B spray.", "தமிழ்": "NPK: 100:50:100 கிகி/ஹெக்டேர்"},
        "diseases": {"English": "Coffee leaf rust, Berry disease, Stem borer, Root rot, Anthracnose", "தமிழ்": "இலை துரு, பெர்ரி நோய், ஸ்டெம் போரர்"},
        "storage": {"English": "Store green coffee in gunny bags in cool dry godowns. Roast just before consumption.", "தமிழ்": "உலர்ந்த கிடங்குகளில் சேமிக்கவும்"}
    }
}

# ============================================================
# 9. THINGSPEAK (IoT) INTEGRATION - unchanged (simulated)
# ============================================================

def get_sensor_data():
    """Fetch simulated sensor data with transparency note"""
    return {
        "temp": 25.5,
        "hum": 65.2,
        "moisture": 45.8,
        "rain": 12.3,
        "ph": 6.8,
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "note": "Simulated data for demonstration (No API connection required)"
    }

# ============================================================
# 10. WEATHER API INTEGRATION WITH LOCATION
# ============================================================

def get_current_location():
    """Get current location using browser geolocation."""
    try:
        loc = get_geolocation()
        if loc and 'coords' in loc:
            return {
                "latitude": loc['coords']['latitude'],
                "longitude": loc['coords']['longitude'],
                "accuracy": loc['coords']['accuracy']
            }
    except Exception:
        pass
    return None

def get_weather_with_location(lat, lon):
    try:
        url = "https://api.open-meteo.com/v1/forecast"
        params = {
            "latitude": lat,
            "longitude": lon,
            "current": ["temperature_2m", "relative_humidity_2m", "precipitation"],
            "hourly": ["temperature_2m", "relative_humidity_2m", "precipitation"],
            "timezone": "auto",
            "forecast_days": 1
        }
        response = requests.get(url, params=params, timeout=10)
        if response.status_code == 200:
            data = response.json()
            current_temp = data.get("current", {}).get("temperature_2m", 25.0)
            current_humidity = data.get("current", {}).get("relative_humidity_2m", 65.0)
            current_precip = data.get("current", {}).get("precipitation", 0.0)
            hourly_times = data.get("hourly", {}).get("time", [])[:24]
            hourly_temps = data.get("hourly", {}).get("temperature_2m", [])[:24]
            hourly_humidity = data.get("hourly", {}).get("relative_humidity_2m", [])[:24]
            hourly_precip = data.get("hourly", {}).get("precipitation", [])[:24]
            return {
                "current_temp": current_temp,
                "current_humidity": current_humidity,
                "current_precipitation": current_precip,
                "hourly": {
                    "time": hourly_times,
                    "temperature_2m": hourly_temps,
                    "relative_humidity_2m": hourly_humidity,
                    "precipitation": hourly_precip
                },
                "daily": {
                    "temperature_2m_max": [max(hourly_temps) if hourly_temps else 25.0],
                    "temperature_2m_min": [min(hourly_temps) if hourly_temps else 15.0],
                    "precipitation_sum": [sum(hourly_precip) if hourly_precip else 0.0]
                },
                "location": f"{lat:.4f}, {lon:.4f}"
            }
        else:
            return get_weather_simulated(lat, lon)
    except Exception:
        return get_weather_simulated(lat, lon)

def get_weather_simulated(lat, lon):
    return {
        "current_temp": 28.5,
        "current_humidity": 65,
        "current_precipitation": 2.5,
        "hourly": {
            "time": [(datetime.now() + timedelta(hours=i)).strftime("%H:00") for i in range(24)],
            "temperature_2m": [28 - i * 0.3 for i in range(24)],
            "relative_humidity_2m": [65 + i * 0.2 for i in range(24)],
            "precipitation": [0] * 24
        },
        "daily": {
            "temperature_2m_max": [28],
            "temperature_2m_min": [15],
            "precipitation_sum": [2.5]
        },
        "location": f"{lat:.4f}, {lon:.4f}"
    }

# ============================================================
# 11. MARKET PRICE API INTEGRATION
# ============================================================

def clean_price_value(price_str):
    if not price_str or str(price_str).strip() in ['', 'NA', 'N/A', '-', 'NaN', 'None']:
        return 0.0
    try:
        price_str = str(price_str).strip()
        cleaned = ''.join(c for c in price_str if c.isdigit() or c == '.' or c == '-')
        if not cleaned or cleaned == '-':
            return 0.0
        price_val = float(cleaned)
        if price_val > 1000000:
            return price_val / 100
        return price_val
    except (ValueError, TypeError):
        return 0.0

def get_market_prices(crop=None, state=None, district=None, market=None, date=None, limit=100):
    try:
        params = {
            "api-key": MARKET_API_KEY,
            "format": "json",
            "limit": limit
        }
        if crop:
            params["filters[commodity]"] = crop.title()
        if state:
            params["filters[state]"] = state
        if district:
            params["filters[district]"] = district
        if market:
            params["filters[market]"] = market
        if date:
            params["filters[arrival_date]"] = date
        response = requests.get(MARKET_API_URL, params=params, timeout=15)
        if response.status_code == 200:
            data = response.json()
            records = data.get("records", [])
            processed = []
            for rec in records:
                processed.append({
                    "state": rec.get("state", ""),
                    "district": rec.get("district", ""),
                    "market": rec.get("market", ""),
                    "commodity": rec.get("commodity", ""),
                    "variety": rec.get("variety", ""),
                    "grade": rec.get("grade", ""),
                    "arrival_date": rec.get("arrival_date", ""),
                    "min_price": clean_price_value(rec.get("min_price", 0)),
                    "max_price": clean_price_value(rec.get("max_price", 0)),
                    "modal_price": clean_price_value(rec.get("modal_price", 0)),
                    "commodity_code": rec.get("commodity_code", "")
                })
            return processed
        else:
            return get_market_prices_simulated(crop, state, district, market, date, limit)
    except Exception:
        return get_market_prices_simulated(crop, state, district, market, date, limit)

def get_market_prices_simulated(crop=None, state=None, district=None, market=None, date=None, limit=100):
    simulated_data = []
    crops = ["Rice", "Wheat", "Maize", "Potato", "Tomato", "Onion", "Cotton"]
    markets = ["Coimbatore Market", "Madurai Market", "Salem Market", "Chennai Market"]
    districts = ["Coimbatore", "Madurai", "Salem", "Chennai"]
    for i in range(10):
        crop_name = crops[i % len(crops)]
        market_name = markets[i % len(markets)]
        district_name = districts[i % len(districts)]
        base_price = 2000 + (i * 500)
        min_price = base_price - (base_price * 0.1)
        max_price = base_price + (base_price * 0.1)
        modal_price = (min_price + max_price) / 2
        simulated_data.append({
            "state": "Tamil Nadu",
            "district": district_name,
            "market": market_name,
            "commodity": crop_name,
            "variety": "Local",
            "grade": "A",
            "arrival_date": datetime.now().strftime("%d-%m-%Y"),
            "min_price": min_price,
            "max_price": max_price,
            "modal_price": modal_price,
            "commodity_code": f"CRP{i:03d}"
        })
    return simulated_data

@st.cache_data(ttl=3600)
def get_live_crop_prices():
    crop_price_map = {
        "Rice": "Rice",
        "Wheat": "Wheat",
        "Maize": "Maize",
        "Cotton": "Cotton",
        "Sugarcane": "Sugarcane",
        "Potato": "Potato",
        "Tomato": "Tomato",
        "Onion": "Onion",
        "Chickpea": "Chickpea",
        "Garlic": "Garlic",
        "Mustard": "Mustard",
        "Groundnut": "Groundnut",
        "Soybean": "Soybean",
        "Pigeon Pea": "Pigeon Pea",
        "Green Gram": "Green Gram",
        "Black Gram": "Black Gram",
        "Jute": "Jute",
        "Tea": "Tea",
        "Coffee": "Coffee",
        "Bajra": "Bajra",
        "Jowar": "Jowar",
        "Ragi": "Ragi",
        "Barley": "Barley"
    }
    
    fallback_prices = {
        "Rice": 2200, "Wheat": 2100, "Maize": 1962, "Cotton": 5500, "Sugarcane": 350,
        "Potato": 1200, "Tomato": 1500, "Chickpea": 4500, "Onion": 1500, "Garlic": 8000,
        "Mustard": 4200, "Groundnut": 4800, "Soybean": 4000, "Pigeon Pea": 5000,
        "Green Gram": 4500, "Black Gram": 4200, "Jute": 4500, "Tea": 15000,
        "Coffee": 18000, "Bajra": 2000, "Jowar": 2100, "Ragi": 2200, "Barley": 1800
    }
    
    live_prices = {}
    
    for display_name, api_name in crop_price_map.items():
        try:
            params = {
                "api-key": MARKET_API_KEY,
                "format": "json",
                "limit": 5,
                "filters[commodity]": api_name
            }
            response = requests.get(MARKET_API_URL, params=params, timeout=10)
            if response.status_code == 200:
                data = response.json()
                records = data.get("records", [])
                if records:
                    prices = [clean_price_value(r.get("modal_price", 0)) for r in records]
                    prices = [p for p in prices if p > 0]
                    if prices:
                        live_prices[display_name] = int(sum(prices) / len(prices))
                    else:
                        live_prices[display_name] = fallback_prices.get(display_name, 2000)
                else:
                    live_prices[display_name] = fallback_prices.get(display_name, 2000)
            else:
                live_prices[display_name] = fallback_prices.get(display_name, 2000)
        except Exception:
            live_prices[display_name] = fallback_prices.get(display_name, 2000)
    
    return live_prices

def get_crop_market_weight(crop_name):
    try:
        crop_lower = crop_name.lower()
        if crop_lower in crop_data:
            default_price = crop_data[crop_lower].get('market_price', 20000)
            normalized = min(default_price / 50000, 1.0)
            return 0.3 + (0.7 * normalized)
        return 0.5
    except Exception:
        return 0.5

# ============================================================
# 12. MODEL SAVE / LOAD
# ============================================================

def save_model(model, model_name, accuracy, precision, recall, f1, features):
    ts = int(time.time())
    path = os.path.join(MODEL_DIR, f"{model_name}_{ts}.pkl")
    model_data = {
        "model": model,
        "metadata": {
            "name": model_name,
            "accuracy": accuracy,
            "precision": precision,
            "recall": recall,
            "f1_score": f1,
            "features": features,
            "timestamp": ts,
            "saved_date": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "saved_by": st.session_state.username,
        },
    }
    joblib.dump(model_data, path)
    try:
        eval_df = pd.read_excel(EVALUATION_FILE)
    except:
        eval_df = pd.DataFrame(columns=["timestamp", "model_name", "accuracy", "precision", "recall", "f1_score", "cv_scores"])
    new_eval = pd.DataFrame([{
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "model_name": model_name,
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1_score": f1,
        "cv_scores": str([])
    }])
    eval_df = pd.concat([eval_df, new_eval], ignore_index=True)
    eval_df.to_excel(EVALUATION_FILE, index=False)
    log_activity(
        st.session_state.username,
        "SAVE_MODEL",
        "Advanced_Options",
        f"Saved {model_name} with metrics: Acc={accuracy:.2f}, F1={f1:.2f}",
    )
    return path

def load_models():
    models = {}
    for fname in os.listdir(MODEL_DIR):
        if fname.endswith(".pkl"):
            try:
                models[fname] = joblib.load(os.path.join(MODEL_DIR, fname))
            except Exception:
                pass
    return models

# ============================================================
# 13. DATA LOADING & MODEL TRAINING
# ============================================================

@st.cache_data
def load_crop_data():
    try:
        candidates = ["crop.csv", "Crop_recommendation.csv", "crop_data.csv"]
        data = None
        source_file = None
        for f in candidates:
            if os.path.exists(f):
                data = pd.read_csv(f)
                source_file = f
                st.info(f"Dataset loaded from {f}")
                break
        if data is None:
            st.error("No dataset found. Please keep Crop_recommendation.csv (or crop.csv) in the app folder.")
            return None, None, None
        target_col = None
        for col in data.columns:
            if data[col].dtype == "object":
                target_col = col
                break
        if not target_col:
            st.error("Target label (crop name) column not found in dataset.")
            return None, None, None
        dataset_info = {
            "source": "Kaggle - Crop Recommendation Dataset",
            "source_url": "https://www.kaggle.com/datasets/atharvaingle/crop-recommendation-dataset",
            "samples": len(data),
            "features": len(data.columns) - 1,
            "crop_classes": len(data[target_col].unique()),
            "file": source_file,
            "features_list": list(data.columns),
            "crop_list": list(data[target_col].unique())
        }
        return data, target_col, dataset_info
    except Exception as e:
        st.error(f"Error loading dataset: {e}")
        return None, None, None

@st.cache_resource(show_spinner=False)
def train_fusion_model(username, _X_train, _X_test, _y_train, _y_test):
    try:
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(_X_train)
        X_test_scaled = scaler.transform(_X_test)
        le = LabelEncoder()
        y_train_encoded = le.fit_transform(_y_train)
        y_test_encoded = le.transform(_y_test)
        xgb_base = XGBClassifier(
            n_estimators=200, max_depth=7, learning_rate=0.1,
            subsample=0.8, colsample_bytree=0.8, gamma=0.1,
            reg_alpha=0.1, reg_lambda=1.0, random_state=42, n_jobs=-1,
            use_label_encoder=False, eval_metric='mlogloss'
        )
        rf_base = RandomForestClassifier(
            n_estimators=150, max_depth=12, min_samples_split=5,
            min_samples_leaf=2, random_state=42, n_jobs=-1
        )
        svm_base = SVC(C=1.5, kernel='rbf', gamma='scale', probability=True, random_state=42)
        meta_learner = LogisticRegression(max_iter=1000, random_state=42, multi_class='auto', solver='lbfgs')
        fusion_model = StackingClassifier(
            estimators=[('xgb', xgb_base), ('rf', rf_base), ('svm', svm_base)],
            final_estimator=meta_learner,
            cv=5, stack_method='predict_proba', n_jobs=-1
        )
        fusion_model.fit(X_train_scaled, y_train_encoded)
        y_pred = fusion_model.predict(X_test_scaled)
        accuracy = accuracy_score(y_test_encoded, y_pred) * 100
        precision = precision_score(y_test_encoded, y_pred, average='weighted') * 100
        recall = recall_score(y_test_encoded, y_pred, average='weighted') * 100
        f1 = f1_score(y_test_encoded, y_pred, average='weighted') * 100
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        cv_scores = cross_val_score(fusion_model, X_train_scaled, y_train_encoded, cv=cv, scoring='accuracy', n_jobs=-1)
        xgb_base.fit(X_train_scaled, y_train_encoded)
        feature_importance = xgb_base.feature_importances_
        class_names = le.classes_
        return {
            "fusion_model": fusion_model,
            "scaler": scaler,
            "label_encoder": le,
            "class_names": class_names,
            "accuracy": accuracy,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "cv_scores": cv_scores,
            "feature_importance": feature_importance,
            "model_name": "AgriSmart Fusion™"
        }
    except Exception as e:
        st.error(f"Model training failed: {e}")
        return None

# Load data
data, target_col, dataset_info = load_crop_data()

if data is not None and target_col and dataset_info:
    X = data.drop(target_col, axis=1)
    y = data[target_col]
    numeric_cols = X.select_dtypes(include=np.number).columns
    X = X[numeric_cols]
    if X.shape[1] > 0 and len(y.unique()) > 1:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42,
            stratify=y if len(y.unique()) > 1 else None,
        )
        if "fusion_model_results" not in st.session_state:
            st.session_state.fusion_model_results = train_fusion_model(
                st.session_state.username, X_train, X_test, y_train, y_test
            )
        model_results = st.session_state.fusion_model_results
    else:
        st.error("Insufficient data for training.")
        model_results = None
else:
    model_results = None

if model_results:
    fusion_model = model_results["fusion_model"]
    scaler = model_results["scaler"]
    label_encoder = model_results["label_encoder"]
    class_names = model_results["class_names"]
    fusion_accuracy = model_results["accuracy"]
    fusion_precision = model_results["precision"]
    fusion_recall = model_results["recall"]
    fusion_f1 = model_results["f1"]
    cv_scores = model_results["cv_scores"]
    feature_importance = model_results["feature_importance"]
    model_name = model_results["model_name"]
else:
    fusion_model = None
    fusion_accuracy = 0
    fusion_precision = 0
    fusion_recall = 0
    fusion_f1 = 0

# ============================================================
# 14. VISUALIZATION HELPERS
# ============================================================

def make_plotly_dark():
    """Base dark theme dict – does NOT include xaxis/yaxis so callers can set them freely."""
    return dict(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#94A3B8", family="Inter, system-ui, sans-serif", size=12),
        margin=dict(l=16, r=16, t=40, b=16),
    )

def apply_dark_axes(fig):
    """Apply dark grid styling to xaxis/yaxis after update_layout to avoid key conflicts."""
    fig.update_xaxes(gridcolor="rgba(255,255,255,0.06)", linecolor="rgba(255,255,255,0.1)",
                     zerolinecolor="rgba(255,255,255,0.06)")
    fig.update_yaxes(gridcolor="rgba(255,255,255,0.06)", linecolor="rgba(255,255,255,0.1)",
                     zerolinecolor="rgba(255,255,255,0.06)")
    return fig

def plot_feature_importance(fi: dict, title: str):
    features = list(fi.keys())
    importance = list(fi.values())
    fig = px.bar(
        x=importance, y=features, orientation="h", title=title,
        labels={"x": "Importance", "y": "Feature"},
        color=importance, color_continuous_scale='Viridis'
    )
    fig.update_layout(**make_plotly_dark(), title_font_size=14,
                      coloraxis_showscale=False)
    fig.update_yaxes(categoryorder="total ascending",
                     gridcolor="rgba(255,255,255,0.06)",
                     linecolor="rgba(255,255,255,0.1)")
    fig.update_xaxes(gridcolor="rgba(255,255,255,0.06)",
                     linecolor="rgba(255,255,255,0.1)")
    return fig

def plot_crop_distribution(y_series):
    counts = y_series.value_counts()
    fig = px.pie(
        values=counts.values, names=counts.index,
        title="Crop Distribution", hole=0.45,
        color_discrete_sequence=px.colors.sequential.Plasma
    )
    fig.update_layout(**make_plotly_dark(), title_font_size=14,
                      showlegend=True, legend=dict(font=dict(size=10)))
    fig.update_traces(textposition='outside', textinfo='label+percent')
    return fig

def plot_model_performance(accuracy, precision, recall, f1, model_name):
    categories = ['Accuracy', 'Precision', 'Recall', 'F1-Score']
    values = [accuracy, precision, recall, f1]
    colors = ['#6366F1', '#22C55E', '#F59E0B', '#38BDF8']
    fig = go.Figure()
    for cat, val, color in zip(categories, values, colors):
        fig.add_trace(go.Bar(
            name=cat, x=[cat], y=[val],
            marker_color=color,
            text=[f"{val:.1f}%"],
            textposition='outside',
        ))
    fig.update_layout(
        **make_plotly_dark(),
        title=f"{model_name} — Performance Metrics",
        title_font_size=14,
        showlegend=False,
        bargap=0.3
    )
    fig.update_yaxes(range=[0, 110],
                     gridcolor="rgba(255,255,255,0.06)",
                     linecolor="rgba(255,255,255,0.1)")
    fig.update_xaxes(gridcolor="rgba(255,255,255,0.06)",
                     linecolor="rgba(255,255,255,0.1)")
    return fig

def plot_cross_validation_scores(cv_scores, model_name):
    folds = [f"Fold {i+1}" for i in range(len(cv_scores))]
    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=folds, y=cv_scores * 100,
        marker=dict(
            color=cv_scores * 100,
            colorscale='Viridis',
            showscale=False
        ),
        text=[f"{v*100:.1f}%" for v in cv_scores],
        textposition='outside',
    ))
    fig.add_hline(
        y=cv_scores.mean() * 100, line_dash="dash",
        line_color="#6366F1", annotation_text=f"Mean: {cv_scores.mean()*100:.1f}%"
    )
    fig.update_layout(
        **make_plotly_dark(),
        title=f"{model_name} — 5-Fold Cross-Validation",
        title_font_size=14,
    )
    fig.update_yaxes(range=[0, 110], title_text="Accuracy (%)",
                     gridcolor="rgba(255,255,255,0.06)",
                     linecolor="rgba(255,255,255,0.1)")
    fig.update_xaxes(title_text="Fold",
                     gridcolor="rgba(255,255,255,0.06)",
                     linecolor="rgba(255,255,255,0.1)")
    return fig

def _hex_to_rgba(hex_color, alpha=0.15):
    """Convert a hex color string like '#6366F1' to 'rgba(99,102,241,0.15)'."""
    hex_color = hex_color.lstrip('#')
    r, g, b = int(hex_color[0:2], 16), int(hex_color[2:4], 16), int(hex_color[4:6], 16)
    return f"rgba({r},{g},{b},{alpha})"

def plot_resilience_radar(resilience_scores, crop_names):
    categories = ['Worst Case', 'Average', 'Stability', 'Recovery', 'Robustness']
    fig = go.Figure()
    palette = ['#6366F1', '#22C55E', '#38BDF8', '#F59E0B', '#EC4899']
    for i, crop in enumerate(crop_names):
        if crop in resilience_scores:
            scores = resilience_scores[crop]
            values = [
                scores['worst_case'], scores['average'],
                scores['stability'], scores['recovery'], scores['robustness']
            ]
            color = palette[i % len(palette)]
            fill_color = _hex_to_rgba(color, 0.15)
            fig.add_trace(go.Scatterpolar(
                r=values + [values[0]], theta=categories + [categories[0]],
                fill='toself', name=crop,
                line_color=color,
                fillcolor=fill_color,
                opacity=0.9
            ))
    fig.update_layout(
        polar=dict(
            radialaxis=dict(visible=True, range=[0, 1], gridcolor="rgba(255,255,255,0.1)"),
            bgcolor="rgba(0,0,0,0)",
            angularaxis=dict(gridcolor="rgba(255,255,255,0.1)")
        ),
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#94A3B8"),
        showlegend=True,
        title="Resilience Profile Comparison",
        height=450
    )
    return fig

# ============================================================
# 15. HELPERS
# ============================================================

def load_excel(path, cols):
    if not os.path.exists(path):
        return pd.DataFrame(columns=cols)
    try:
        return pd.read_excel(path)
    except Exception:
        return pd.DataFrame(columns=cols)

def save_excel(df, path):
    df.to_excel(path, index=False)

def get_user_yield_df():
    df = load_excel(YIELD_FILE, ["username", "field_name", "crop", "season", "year", "yield_t_ha"])
    return df[df["username"] == st.session_state.username]

def get_user_fields_df():
    df = load_excel(FIELDS_FILE, ["username", "field_name", "latitude", "longitude", "area_ha", "address"])
    return df[df["username"] == st.session_state.username]

def get_price_df():
    return load_excel(PRICE_FILE, ["date", "crop", "market", "price_per_quintal"])

def generate_simple_alerts(sensor, weather):
    alerts = []
    if sensor:
        try:
            temp = float(sensor.get("temp") or 0)
            hum = float(sensor.get("hum") or 0)
            moisture = float(sensor.get("moisture") or 0)
            ph = float(sensor.get("ph") or 7)
            if temp > 35:
                alerts.append("🔥 High temperature detected – consider extra irrigation.")
            if hum < 30:
                alerts.append("💨 Very low humidity – crops may face stress.")
            if moisture < 20:
                alerts.append("💧 Soil moisture low – plan irrigation soon.")
            if ph < 5.5 or ph > 8:
                alerts.append("⚗️ Soil pH outside ideal range – consider liming or gypsum.")
        except Exception:
            pass
    if weather and "daily" in weather:
        rain_today = weather["daily"]["precipitation_sum"][0]
        if rain_today > 20:
            alerts.append("🌧 Heavy rainfall expected today – plan drainage and fertilizer timing.")
    return alerts

def suggest_crop_rotation(last_crop: str):
    if not last_crop:
        return ["Start with a nitrogen-fixing legume (e.g. groundnut, soybean, pulses) if suitable."]
    last = last_crop.lower()
    suggestions = []
    if last in ["rice", "wheat", "maize", "sorghum", "millet"]:
        suggestions.append("After cereals, rotate with a legume (pulses/groundnut) to improve soil nitrogen.")
    if last in ["cotton", "sugarcane", "banana"]:
        suggestions.append("After heavy feeders, choose a low-input crop and add organic manure.")
    if last in ["groundnut", "soybean", "pulses"]:
        suggestions.append("After legumes, cereals like maize/wheat/rice benefit from improved nitrogen.")
    if not suggestions:
        suggestions.append("Rotate between cereals, legumes, and oilseeds instead of repeating the same crop.")
    return suggestions

def suggest_fert_irrigation(sensor):
    if not sensor:
        return ["No sensor data. Use local agronomy guide or soil test to plan fertilizer."]
    recs = []
    try:
        moisture = float(sensor.get("moisture") or 0)
        rain = float(sensor.get("rain") or 0)
        ph = float(sensor.get("ph") or 7)
        if moisture < 25:
            recs.append("💧 Schedule irrigation within 24 hours; use drip if available.")
        elif 25 <= moisture <= 60:
            recs.append("Soil moisture is adequate. Monitor after 2–3 days.")
        else:
            recs.append("⚠️ Soil moisture very high – ensure drainage to avoid root rot.")
        if rain > 10:
            recs.append("🌧 Avoid heavy nitrogen fertilizer just before heavy rain to reduce leaching.")
        if ph < 6:
            recs.append("🧪 pH low – consider applying lime as per soil test report.")
        elif ph > 8:
            recs.append("🧪 pH high – use gypsum or organic manure and split-dose fertilizers.")
    except Exception:
        recs.append("Could not parse sensor values for recommendations.")
    return recs

def get_address_from_coords(lat, lon):
    try:
        url = "https://nominatim.openstreetmap.org/reverse"
        params = {"lat": lat, "lon": lon, "format": "json", "zoom": 10}
        headers = {"User-Agent": "AgriSmart-App/1.0"}
        response = requests.get(url, params=params, headers=headers, timeout=5)
        if response.status_code == 200:
            data = response.json()
            address = data.get("address", {})
            village = address.get("village") or address.get("town") or address.get("city_district")
            county = address.get("county", "")
            state = address.get("state", "")
            return f"{village or ''}, {county}, {state}".strip(", ")
    except Exception:
        pass
    return f"{lat:.4f}, {lon:.4f}"

# ============================================================
# HELPER: Render page header
# ============================================================

def page_header(icon, title, subtitle=""):
    st.markdown(f"""
<div style="margin-bottom:1.5rem;">
  <div class="page-title">{icon} {title}</div>
  {"<div class='page-subtitle'>" + subtitle + "</div>" if subtitle else ""}
</div>
""", unsafe_allow_html=True)

def section_header(title):
    st.markdown(f"""
<div class="section-header">
  <span class="section-title">{title}</span>
  <div class="section-divider"></div>
</div>
""", unsafe_allow_html=True)

def kpi_card(icon, label, value, delta="", delta_type="neutral"):
    st.markdown(f"""
<div class="kpi-card">
  <span class="kpi-icon">{icon}</span>
  <span class="kpi-label">{label}</span>
  <span class="kpi-value">{value}</span>
  {"<span class='kpi-delta " + delta_type + "'>" + delta + "</span>" if delta else ""}
</div>
""", unsafe_allow_html=True)

# ============================================================
# 17. PAGES
# ============================================================

# ─── HOME ───────────────────────────────────────────────────
if page == "🏠 " + tr("Home"):
    st.markdown(f"""
<div class="agri-hero">
  <figure style="margin:0;">
    <img src="{APP_LOGO_URL}" class="agri-logo" alt="logo"/>
  </figure>
  <article>
    <h1 class="agri-hero-title">{tr('WelcomeTitle')}</h1>
    <p class="agri-hero-subtitle">{tr('WelcomeText')}</p>
    <div class="agri-hero-badges">
      <span class="badge badge-primary"><span class="dot-pulse"></span> AgriSmart Fusion™</span>
      <span class="badge badge-accent">Simulated Sensors</span>
      <span class="badge badge-sky">Real-time Weather</span>
      <span class="badge">Market Prices</span>
      <span class="badge">Climate Resilience</span>
    </div>
  </article>
</div>
""", unsafe_allow_html=True)

    # KPI Row
    if dataset_info and model_results:
        section_header("📊 Platform Overview")
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            kpi_card("🌾", "Total Samples", f"{dataset_info['samples']:,}", "Dataset loaded", "up")
        with c2:
            kpi_card("🎯", "Crop Classes", str(dataset_info['crop_classes']), "In model", "neutral")
        with c3:
            kpi_card("🤖", "Model Accuracy", f"{fusion_accuracy:.1f}%", "AgriSmart Fusion™", "up")
        with c4:
            kpi_card("⚡", "F1-Score", f"{fusion_f1:.1f}%", "Weighted avg", "up")

    section_header("🚀 Key Features")
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown("""
<div class="feature-card">
  <div class="feature-icon">🤖</div>
  <h3>AgriSmart Fusion™</h3>
  <p>Stacking ensemble combining XGBoost, Random Forest, and SVM with a Logistic Regression meta-learner for maximum accuracy.</p>
</div>
""", unsafe_allow_html=True)
    with c2:
        st.markdown("""
<div class="feature-card">
  <div class="feature-icon">📡</div>
  <h3>IoT Sensor Integration</h3>
  <p>Simulated real-time soil and weather sensor data for demonstration of end-to-end precision agriculture workflows.</p>
</div>
""", unsafe_allow_html=True)
    with c3:
        st.markdown("""
<div class="feature-card">
  <div class="feature-icon">🛡️</div>
  <h3>Climate Resilience</h3>
  <p>Counterfactual scenario analysis with future projections to recommend crops that withstand climate shocks.</p>
</div>
""", unsafe_allow_html=True)

    section_header("📋 System Overview")
    col1, col2 = st.columns(2)
    with col1:
        st.markdown(f"""
<div class="summary-card">
  <h3>🔬 Technology Stack</h3>
  <ul>
    <li><strong>ML Model:</strong> AgriSmart Fusion™ Stacking Ensemble (XGBoost + RF + SVM + LR)</li>
    <li><strong>IoT:</strong> Simulated sensor data for demonstration</li>
    <li><strong>Weather API:</strong> Open-Meteo real-time forecast</li>
    <li><strong>Market Data:</strong> data.gov.in live market prices</li>
    <li><strong>Evaluation:</strong> Accuracy, Precision, Recall, F1, Cross-Validation</li>
  </ul>
</div>
""", unsafe_allow_html=True)
    with col2:
        st.markdown(f"""
<div class="summary-card">
  <h3>🎯 Key Benefits</h3>
  <ul>
    <li><strong>Increased Yield:</strong> Optimize crop selection for maximum productivity</li>
    <li><strong>Cost Reduction:</strong> Efficient use of water, fertilizers, and pesticides</li>
    <li><strong>Risk Management:</strong> Weather alerts and disease prevention tips</li>
    <li><strong>Market Advantage:</strong> Market-weighted crop recommendations</li>
    <li><strong>Knowledge Sharing:</strong> Community forum for farmer collaboration</li>
  </ul>
</div>
""", unsafe_allow_html=True)

    if model_results:
        section_header("🏆 Active Model")
        mc1, mc2, mc3, mc4 = st.columns(4)
        mc1.metric("Model", model_name)
        mc2.metric("Accuracy", f"{fusion_accuracy:.1f}%")
        mc3.metric("F1-Score", f"{fusion_f1:.1f}%")
        mc4.metric("CV Mean", f"{cv_scores.mean()*100:.1f}%")

        if dataset_info:
            with st.expander("📖 Dataset Source & Details"):
                st.markdown(f"""
**Source:** {dataset_info['source']}  
**URL:** {dataset_info['source_url']}  
**File:** {dataset_info['file']}  
**Features:** {', '.join(dataset_info['features_list'][:5])}...  
**Crops:** {', '.join(dataset_info['crop_list'][:10])}...
""")
                st.dataframe(data.head(10), width='stretch')

            st.success(f"**👋 Welcome, {st.session_state.username}!** Ready to make smarter farming decisions today?")

# ─── DATASET ANALYSIS ───────────────────────────────────────
elif page == "📈 " + tr("Dataset_Analysis"):
    page_header("📈", tr("Dataset_Analysis"), "Explore the training dataset, correlations, and quality metrics.")

    if not dataset_info:
        st.error("Dataset not loaded. Please check your data files.")
        st.stop()

    section_header("📖 Dataset Information")
    c1, c2 = st.columns(2)
    with c1:
        st.markdown(f"""
<div class="glass-card">
  <h4 style="color:var(--text-primary);margin:0 0 12px;">📊 Dataset Info</h4>
  <p style="color:var(--text-secondary);font-size:0.85rem;margin:4px 0;"><strong>Source:</strong> {dataset_info['source']}</p>
  <p style="color:var(--text-secondary);font-size:0.85rem;margin:4px 0;"><strong>File:</strong> {dataset_info['file']}</p>
  <p style="color:var(--text-secondary);font-size:0.85rem;margin:4px 0;"><strong>Samples:</strong> {dataset_info['samples']}</p>
  <p style="color:var(--text-secondary);font-size:0.85rem;margin:4px 0;"><strong>Features:</strong> {dataset_info['features']}</p>
  <p style="color:var(--text-secondary);font-size:0.85rem;margin:4px 0;"><strong>Crop Classes:</strong> {dataset_info['crop_classes']}</p>
</div>
""", unsafe_allow_html=True)
    with c2:
        st.markdown(f"""
<div class="glass-card">
  <h4 style="color:var(--text-primary);margin:0 0 12px;">🎯 Training Info</h4>
  <p style="color:var(--text-secondary);font-size:0.85rem;margin:4px 0;"><strong>Training Samples:</strong> {len(X_train)} ({len(X_train)/dataset_info['samples']*100:.1f}%)</p>
  <p style="color:var(--text-secondary);font-size:0.85rem;margin:4px 0;"><strong>Test Samples:</strong> {len(X_test)} ({len(X_test)/dataset_info['samples']*100:.1f}%)</p>
  <p style="color:var(--text-secondary);font-size:0.85rem;margin:4px 0;"><strong>Validation:</strong> 5-Fold Cross-Validation</p>
  <p style="color:var(--text-secondary);font-size:0.85rem;margin:4px 0;"><strong>Metrics:</strong> Accuracy, Precision, Recall, F1</p>
</div>
""", unsafe_allow_html=True)

    section_header("👀 Preview Dataset")
    tab_d1, tab_d2, tab_d3 = st.tabs(["First 10 Rows", "Statistical Summary", "Feature Details"])
    with tab_d1:
        st.dataframe(data.head(10), width='stretch')
    with tab_d2:
        st.dataframe(X.describe(), width='stretch')
    with tab_d3:
        features_df = pd.DataFrame({
            'Feature': X.columns.tolist(),
            'Type': ['Numerical'] * len(X.columns),
            'Description': [
                'Nitrogen content (ppm)' if 'N' in col else
                'Phosphorus content (ppm)' if 'P' in col else
                'Potassium content (ppm)' if 'K' in col else
                'Soil pH level' if 'ph' in col.lower() else
                'Rainfall (mm)' if 'rain' in col.lower() else
                'Temperature (°C)' if 'temp' in col.lower() else
                'Humidity (%)' if 'humid' in col.lower() else
                'Soil feature'
                for col in X.columns
            ]
        })
        st.dataframe(features_df, width='stretch')

    section_header("🌾 Crop Distribution")
    cd1, cd2 = st.columns([2, 1])
    with cd1:
        fig_dist = plot_crop_distribution(y)
        st.plotly_chart(fig_dist, config={'displayModeBar': False, 'responsive': True})
    with cd2:
        section_header("📊 Crop Stats")
        crop_counts = y.value_counts()
        for crop, count in crop_counts.head(10).items():
            pct = (count / len(y)) * 100
            st.metric(crop, f"{count}", f"{pct:.1f}%")

    section_header("🔗 Correlation Matrix")
    numeric_data = data.select_dtypes(include=np.number)
    if not numeric_data.empty:
        corr_matrix = numeric_data.corr()
        fig_corr = px.imshow(
            corr_matrix, title="Correlation Matrix",
            color_continuous_scale='RdBu_r', aspect='auto'
        )
        fig_corr.update_layout(**make_plotly_dark())
        st.plotly_chart(fig_corr, config={'displayModeBar': False, 'responsive': True})

    section_header("✅ Data Quality")
    dq1, dq2, dq3 = st.columns(3)
    with dq1:
        mv = data.isnull().sum().sum()
        st.metric("Missing Values", mv, delta="✓ Clean" if mv == 0 else "⚠ Review")
    with dq2:
        dup = data.duplicated().sum()
        st.metric("Duplicate Rows", dup, delta="✓ Clean" if dup == 0 else "⚠ Review")
    with dq3:
        dt = len(data.dtypes.unique())
        st.metric("Data Types", dt)

    csv = pd.DataFrame([{
        'source': dataset_info['source'], 'samples': dataset_info['samples'],
        'features': dataset_info['features'], 'crop_classes': dataset_info['crop_classes']
    }]).to_csv(index=False)
    st.download_button("📥 Download Dataset Report (CSV)", csv,
                       f"dataset_report_{datetime.now().strftime('%Y%m%d')}.csv", "text/csv", use_container_width=True)

# ─── DASHBOARD ──────────────────────────────────────────────
elif page == "📊 " + tr("Dashboard"):
    page_header("📊", tr("Dashboard"), "Model performance, sensor data, and yield analytics.")

    tab1, tab2, tab3, tab4 = st.tabs(["📈 Model Performance", "🌾 Crop Analytics", "📡 Sensors", "📊 Yield Tracking"])

    with tab1:
        section_header(f"🎯 {tr('Model_Performance')} — {model_name}")
        fig_perf = plot_model_performance(fusion_accuracy, fusion_precision, fusion_recall, fusion_f1, model_name)
        st.plotly_chart(fig_perf, config={'displayModeBar': False, 'responsive': True})
        if cv_scores is not None:
            section_header(f"📊 {tr('Cross_Validation')}")
            fig_cv = plot_cross_validation_scores(cv_scores, model_name)
            st.plotly_chart(fig_cv, config={'displayModeBar': False, 'responsive': True})
            cv1, cv2, cv3 = st.columns(3)
            cv1.metric("CV Mean Accuracy", f"{cv_scores.mean()*100:.1f}%")
            cv2.metric("CV Std Dev", f"±{cv_scores.std()*100:.1f}%")
            cv3.metric("Best Fold", f"{cv_scores.max()*100:.1f}%")

    with tab2:
        section_header(f"🌾 {tr('Crop_Analytics')}")
        if data is not None:
            feature_names = X.columns
            fi_dict = dict(zip(feature_names, feature_importance))
            fi1, fi2 = st.columns([3, 2])
            with fi1:
                fig_fi = plot_feature_importance(fi_dict, f"{tr('Feature_Importance')} ({model_name})")
                st.plotly_chart(fig_fi, config={'displayModeBar': False, 'responsive': True})
            with fi2:
                fig_dist = plot_crop_distribution(y)
                st.plotly_chart(fig_dist, config={'displayModeBar': False, 'responsive': True})

    with tab3:
        section_header(f"📡 {tr('Live_Sensor_Values')}")
        st.info("ℹ️ Sensor data is simulated for demonstration purposes.")
        sensor_data = get_sensor_data()
        if sensor_data:
            s1, s2, s3, s4 = st.columns(4)
            with s1:
                tv = float(sensor_data.get("temp") or 0)
                st.metric(f"🌡️ {tr('Temperature')} (°C)", f"{tv:.1f}", "Optimal" if 20<=tv<=35 else "Check")
            with s2:
                hv = float(sensor_data.get("hum") or 0)
                st.metric(f"💧 {tr('Humidity')} (%)", f"{hv:.1f}", "Good" if 40<=hv<=80 else "Monitor")
            with s3:
                mv = float(sensor_data.get("moisture") or 0)
                st.metric(f"🌱 {tr('Soil_Moisture')} (%)", f"{mv:.1f}", "Adequate" if 30<=mv<=70 else "Irrigate")
            with s4:
                pv = float(sensor_data.get("ph") or 7)
                st.metric(f"⚗️ {tr('Soil_pH')}", f"{pv:.1f}", "Optimal" if 6<=pv<=7.5 else "Adjust")
            st.caption(f"🕒 Last updated: {sensor_data.get('timestamp')}")

    with tab4:
        section_header(f"📊 {tr('Yield_History')}")
        yield_df = get_user_yield_df()
        if not yield_df.empty:
            yc1, yc2 = st.columns([2, 1])
            with yc1:
                fig_yield = px.line(
                    yield_df.sort_values('year'), x='year', y='yield_t_ha',
                    color='crop', markers=True, title=tr('Yield_Trend_Over_Years')
                )
                fig_yield.update_layout(**make_plotly_dark())
                st.plotly_chart(fig_yield, config={'displayModeBar': False, 'responsive': True})
            with yc2:
                st.metric("Average Yield", f"{yield_df['yield_t_ha'].mean():.2f} t/ha")
                st.metric("Highest Yield", f"{yield_df['yield_t_ha'].max():.2f} t/ha")
                best_crop = yield_df.loc[yield_df['yield_t_ha'].idxmax(), 'crop']
                st.success(f"Best performer: **{best_crop}**")
        else:
            st.info("No yield records found. Add data in Community & Learning → Field Management.")

# ─── ALGORITHM ──────────────────────────────────────────────
elif page == "🤖 " + tr("Algorithm"):
    page_header("🤖", "AgriSmart Fusion™", "Stacking Ensemble — Architecture & Performance")

    st.markdown("""
<div class="insight-card">
  <h3 style="color:var(--text-primary);margin:0 0 10px;">AgriSmart Fusion™ Ensemble Architecture</h3>
  <p style="color:var(--text-secondary);font-size:0.9rem;margin:0;">
    A stacking ensemble combining <strong>XGBoost</strong> (Gradient Boosting), 
    <strong>Random Forest</strong> (Bagging), and <strong>SVM</strong> (Kernel Method) — 
    stacked using a <strong>Logistic Regression meta-learner</strong> with 5-fold cross-validation.
  </p>
</div>
""", unsafe_allow_html=True)

    section_header("⚙️ Model Configuration")
    if model_results:
        ac1, ac2 = st.columns(2)
        with ac1:
            st.markdown("""
<div class="glass-card">
  <h4 style="color:var(--text-primary);margin:0 0 12px;">Base Estimators</h4>
  <p style="color:var(--text-secondary);font-size:0.85rem;margin:6px 0;">• <strong>XGBoost:</strong> n_estimators=200, max_depth=7, lr=0.1</p>
  <p style="color:var(--text-secondary);font-size:0.85rem;margin:6px 0;">• <strong>Random Forest:</strong> n_estimators=150, max_depth=12</p>
  <p style="color:var(--text-secondary);font-size:0.85rem;margin:6px 0;">• <strong>SVM:</strong> C=1.5, kernel='rbf', probability=True</p>
</div>
""", unsafe_allow_html=True)
        with ac2:
            st.markdown(f"""
<div class="glass-card">
  <h4 style="color:var(--text-primary);margin:0 0 12px;">Meta-Learner & Results</h4>
  <p style="color:var(--text-secondary);font-size:0.85rem;margin:6px 0;">• <strong>Meta-Learner:</strong> Logistic Regression (max_iter=1000)</p>
  <p style="color:var(--text-secondary);font-size:0.85rem;margin:6px 0;">• <strong>Cross-Validation:</strong> 5-fold Stratified</p>
  <p style="color:var(--text-secondary);font-size:0.85rem;margin:6px 0;">• <strong>CV Mean:</strong> {cv_scores.mean()*100:.1f}% ± {cv_scores.std()*100:.1f}%</p>
</div>
""", unsafe_allow_html=True)

    section_header("📊 Performance Metrics")
    if model_results:
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Accuracy", f"{fusion_accuracy:.1f}%")
        m2.metric("Precision", f"{fusion_precision:.1f}%")
        m3.metric("Recall", f"{fusion_recall:.1f}%")
        m4.metric("F1-Score", f"{fusion_f1:.1f}%")

        fig_perf = plot_model_performance(fusion_accuracy, fusion_precision, fusion_recall, fusion_f1, model_name)
        st.plotly_chart(fig_perf, config={'displayModeBar': False, 'responsive': True})

        section_header("📊 Cross-Validation Results")
        fig_cv = plot_cross_validation_scores(cv_scores, model_name)
        st.plotly_chart(fig_cv, config={'displayModeBar': False, 'responsive': True})

        section_header(f"🔍 {tr('Feature_Importance')}")
        fi_dict = dict(zip(X.columns, feature_importance))
        fig_fi = plot_feature_importance(fi_dict, f"Feature Importance (from XGBoost base estimator)")
        st.plotly_chart(fig_fi, config={'displayModeBar': False, 'responsive': True})

    st.markdown("""
<div class="glass-card">
  <h4 style="color:var(--text-primary);margin:0 0 10px;">💡 Why Stacking Ensemble?</h4>
  <p style="color:var(--text-secondary);font-size:0.85rem;line-height:1.7;margin:0;">
    1. <strong>Diverse base learners</strong> capture different patterns in the data.<br>
    2. <strong>Cross-validated stacking</strong> prevents overfitting of the meta-learner.<br>
    3. <strong>Probability calibration</strong> via predict_proba gives reliable confidence scores.<br>
    4. <strong>Market integration</strong> — final scores incorporate live market prices (70% ML + 30% market).
  </p>
</div>
""", unsafe_allow_html=True)

# ─── TESTING ────────────────────────────────────────────────
elif page == "🧪 " + tr("Testing"):
    page_header("🧪", tr("TestingTitle"), "Enter soil and weather parameters to get AI crop recommendations.")

    col_input, col_result = st.columns([2, 1])

    with col_input:
        section_header(f"📝 {tr('InputInstruction')}")
        input_values = {}
        for feature in X.columns:
            if 'N' in feature or 'nitrogen' in feature.lower():
                min_val, max_val = int(X[feature].min()), int(X[feature].max())
                input_values[feature] = st.slider(f"🌱 {tr('Nitrogen')} (ppm)", min_val, max_val, int(X[feature].median()))
            elif 'P' in feature or 'phosphorus' in feature.lower():
                min_val, max_val = int(X[feature].min()), int(X[feature].max())
                input_values[feature] = st.slider(f"🌿 {tr('Phosphorus')} (ppm)", min_val, max_val, int(X[feature].median()))
            elif 'K' in feature or 'potassium' in feature.lower():
                min_val, max_val = int(X[feature].min()), int(X[feature].max())
                input_values[feature] = st.slider(f"🍃 {tr('Potassium')} (ppm)", min_val, max_val, int(X[feature].median()))
            elif 'ph' in feature.lower():
                min_val, max_val = float(X[feature].min()), float(X[feature].max())
                input_values[feature] = st.slider(f"⚗️ {tr('Soil_pH')}", min_val, max_val, float(X[feature].median()), step=0.1)
            elif 'rain' in feature.lower():
                min_val, max_val = int(X[feature].min()), int(X[feature].max())
                input_values[feature] = st.slider(f"🌧️ {tr('Rainfall')} (mm)", min_val, max_val, int(X[feature].median()))
            elif 'temp' in feature.lower():
                min_val, max_val = int(X[feature].min()), int(X[feature].max())
                input_values[feature] = st.slider(f"🌡️ {tr('Temperature')} (°C)", min_val, max_val, int(X[feature].median()))
            elif 'humid' in feature.lower():
                min_val, max_val = int(X[feature].min()), int(X[feature].max())
                input_values[feature] = st.slider(f"💧 {tr('Humidity')} (%)", min_val, max_val, int(X[feature].median()))
            else:
                min_val, max_val = int(X[feature].min()), int(X[feature].max())
                input_values[feature] = st.slider(feature, min_val, max_val, int(X[feature].median()))

        st.info(f"**{tr('AgriSmart_Fusion')}** — automatically selected (best performance)")
        predict_button = st.button(f"🚀 {tr('PredictButton')}", use_container_width=True, type="primary")

    with col_result:
        section_header("📊 Prediction Results")

        if predict_button and input_values:
            try:
                input_array = np.array([list(input_values.values())])
                input_df = pd.DataFrame(input_array, columns=X.columns)
                input_scaled = scaler.transform(input_df)
                predicted_idx = fusion_model.predict(input_scaled)[0]
                predicted_crop = label_encoder.inverse_transform([predicted_idx])[0]

                if hasattr(fusion_model, 'predict_proba'):
                    probs = fusion_model.predict_proba(input_scaled)[0]
                    top_5_idx = np.argsort(probs)[-5:][::-1]
                    top_5_crops = label_encoder.inverse_transform(top_5_idx)
                    top_5_probs = probs[top_5_idx]
                else:
                    top_5_crops = [predicted_crop] + ["Unknown"] * 4
                    top_5_probs = [1.0, 0.0, 0.0, 0.0, 0.0]

                final_scores = []
                for crop, ml_score in zip(top_5_crops, top_5_probs):
                    market_weight_val = get_crop_market_weight(crop)
                    final_score = (ml_score * 0.7) + (market_weight_val * 0.3)
                    final_scores.append(final_score)

                sorted_indices = np.argsort(final_scores)[::-1]
                final_crops = [top_5_crops[i] for i in sorted_indices]
                final_scores_sorted = [final_scores[i] for i in sorted_indices]
                ml_scores_sorted = [top_5_probs[i] for i in sorted_indices]

                st.markdown(f"""
<div class="rec-panel">
  <div style="font-size:0.72rem;color:var(--text-muted);text-transform:uppercase;letter-spacing:0.1em;margin-bottom:6px;">
    🌾 Top Recommendation
  </div>
  <div style="font-size:2rem;font-weight:800;color:var(--text-primary);">{final_crops[0]}</div>
  <div style="font-size:0.8rem;color:var(--text-muted);margin-top:4px;">AgriSmart Fusion™ · Score: {final_scores_sorted[0]*100:.1f}%</div>
</div>
""", unsafe_allow_html=True)

                st.metric("Accuracy", f"{fusion_accuracy:.1f}%")
                st.metric("F1-Score", f"{fusion_f1:.1f}%")

                section_header("🏆 Top 3 Recommendations")
                for i, (crop, final_score, ml_score) in enumerate(
                    zip(final_crops[:3], final_scores_sorted[:3], ml_scores_sorted[:3]), 1
                ):
                    mw = get_crop_market_weight(crop)
                    st.markdown(f"""
<div style="background:var(--glass);border:1px solid var(--border);border-radius:var(--radius-md);
            padding:12px 16px;margin:6px 0;display:flex;justify-content:space-between;align-items:center;">
  <span style="font-weight:700;color:var(--text-primary);">{i}. {crop}</span>
  <span class="badge badge-primary">{final_score*100:.1f}%</span>
</div>
""", unsafe_allow_html=True)
                    st.caption(f"ML: {ml_score*100:.1f}% | Market: {mw:.2f}")

                log_activity(st.session_state.username, "PREDICTION", "Testing", f"Predicted {predicted_crop} using AgriSmart Fusion™")

                crop_lower = final_crops[0].lower()
                if crop_lower in crop_data:
                    crop_info = crop_data[crop_lower]
                    st.image(crop_info["image"], caption=f"{final_crops[0]} cultivation")
                    with st.expander(f"💡 Quick Tips for {final_crops[0]}"):
                        st.write(crop_info["benefits"][lang])
                        st.write(f"**{tr('Season')}:** {crop_info['season'][lang]}")
                        st.write(f"**{tr('Growth_Period')}:** {crop_info['growth_period'][lang]}")
            except Exception as e:
                st.error(f"Prediction error: {str(e)}")
        else:
            st.markdown("""
<div class="glass-card" style="text-align:center;padding:32px;">
  <div style="font-size:2.5rem;margin-bottom:12px;">🌾</div>
  <p style="color:var(--text-muted);font-size:0.9rem;">Adjust the sliders and click <strong>Predict Crop</strong> to see AI recommendations.</p>
</div>
""", unsafe_allow_html=True)

    section_header(f"🔍 {tr('Feature_Importance')} (AgriSmart Fusion™)")
    if model_results:
        fi_dict = dict(zip(X.columns, feature_importance))
        fig_fi = plot_feature_importance(fi_dict, f"Feature Importance (AgriSmart Fusion™)")
        st.plotly_chart(fig_fi, config={'displayModeBar': False, 'responsive': True})

# ─── CROP DETAILS ────────────────────────────────────────────
elif page == "🌾 " + tr("Crop_Details"):
    page_header("🌾", tr("Crop_Details"), "Cultivation guidelines, soil requirements, and market info.")

    available_crops = list(crop_data.keys())
    selected_crop = st.selectbox(
        f"🌱 {tr('Select_Crop_Guide')}",
        available_crops,
        format_func=lambda x: x.title()
    )

    if selected_crop:
        crop_info = crop_data[selected_crop]
        tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
            "📖 " + tr('Overview'), "🌤️ " + tr('Weather'), "🌱 " + tr('Soil'),
            "🌱 " + tr('Planting_Sowing'), "💧 " + tr('Water_Management'), "📦 " + tr('Harvesting')
        ])
        with tab1:
            c1, c2 = st.columns([2, 1])
            with c1:
                st.markdown(f"### {selected_crop.title()} — {tr('About_Crop')}")
                st.markdown(crop_info["benefits"][lang])
                dc1, dc2 = st.columns(2)
                with dc1:
                    st.metric(tr('Season'), crop_info["season"][lang])
                    st.metric(tr('Growth_Period'), crop_info["growth_period"][lang])
                with dc2:
                    st.metric("Yield", crop_info["yield"][lang])
                    if 'market_price' in crop_info:
                        st.metric("Market Price", f"₹{crop_info['market_price']:,.0f}/t")
                section_header(f"💡 {tr('Simple_Rules_of_Thumb')}")
                for tip in [tr('Do_not_repeat_same_crop'), tr('Alternate_cereals_legumes_oilseeds'),
                            tr('Split_fertilizer_doses'), tr('Use_organic_matter'), tr('Check_soil_pH_every_2_3_years')]:
                    st.info(tip)
            with c2:
                st.image(crop_info["image"], caption=f"{selected_crop.title()} cultivation")
        with tab2:
            st.info(crop_info["weather"][lang])
        with tab3:
            st.info(crop_info["soil"][lang])
        with tab4:
            st.info(crop_info["planting"][lang])
        with tab5:
            st.info(crop_info["water"][lang])
        with tab6:
            st.info(crop_info["harvest"][lang])
            st.info(f"**{tr('Yield_Post_harvest')}:** {crop_info['post_harvest'][lang]}")

# ─── WEATHER ALERTS ──────────────────────────────────────────
elif page == "🌤️ " + tr("Weather_Alerts"):
    page_header("🌤️", tr("Weather_Alerts"), "Real-time weather, 24-hour forecast, and live market prices.")

    tab1, tab2, tab3 = st.tabs([
        "📍 " + tr('Real_time_Weather_Location'),
        "⏰ " + tr('Next_24_Hours_Forecast'),
        "📡 " + tr('Live_Market_Prices')
    ])

    with tab1:
        section_header(f"📍 {tr('Real_time_Weather_Location')}")
        location_method = st.radio(
            f"📍 {tr('Select location method')}:",
            [tr('Use_Current_Location'), tr('Enter_Coordinates_Manually')],
            horizontal=True
        )
        lat, lon = None, None
        if location_method == tr('Use_Current_Location'):
            location = get_current_location()
            if location:
                lat = location["latitude"]
                lon = location["longitude"]
                st.success(f"📍 Location detected: {lat:.4f}, {lon:.4f}")
            else:
                st.warning("Could not get current location. Please enter coordinates manually.")
                location_method = tr('Enter_Coordinates_Manually')
        if location_method == tr('Enter_Coordinates_Manually'):
            cl, co = st.columns(2)
            with cl:
                lat = st.number_input(f"🌐 {tr('Latitude')}", value=11.0168, format="%.4f")
            with co:
                lon = st.number_input(f"🌐 {tr('Longitude')}", value=76.9558, format="%.4f")
        if lat and lon:
            if st.button(f"🌤️ {tr('Get_Weather')}", use_container_width=True):
                # Persist coordinates so the Forecast tab can use them
                st.session_state["wx_lat"] = lat
                st.session_state["wx_lon"] = lon
                with st.spinner(f"📡 {tr('Fetching weather data')}..."):
                    weather_data = get_weather_with_location(lat, lon)
                    if weather_data:
                        wc1, wc2, wc3, wc4 = st.columns(4)
                        with wc1:
                            st.metric(f"🌡️ {tr('Temperature')}", f"{weather_data['current_temp']:.1f}°C")
                        with wc2:
                            st.metric(f"💧 {tr('Humidity')}", f"{weather_data['current_humidity']:.1f}%")
                        with wc3:
                            st.metric(f"🌧️ {tr('Precipitation')}", f"{weather_data['current_precipitation']:.1f} mm")
                        with wc4:
                            st.metric(f"💨 {tr('Wind_Speed')}", "5.2 km/h")
                        st.caption(f"📍 Location: {weather_data['location']}")
                        alerts = []
                        if weather_data['current_temp'] > 35:
                            alerts.append("🔥 High temperature alert! Consider adjusting irrigation schedule.")
                        if weather_data['current_humidity'] < 30:
                            alerts.append("💨 Low humidity! Crops may experience water stress.")
                        if weather_data['current_precipitation'] > 10:
                            alerts.append("🌧️ Significant rainfall! Ensure proper drainage.")
                        for alert in alerts:
                            st.warning(alert)
                        log_activity(st.session_state.username, "WEATHER_CHECK", "Weather_Alerts", f"Checked weather at {lat:.4f}, {lon:.4f}")

    with tab2:
        section_header(f"⏰ {tr('Next_24_Hours_Forecast')}")
        wx_lat = st.session_state.get("wx_lat", None)
        wx_lon = st.session_state.get("wx_lon", None)
        if wx_lat and wx_lon:
            weather_data = get_weather_with_location(wx_lat, wx_lon)
            if weather_data and 'hourly' in weather_data:
                hourly = weather_data['hourly']
                times = hourly.get('time', [])
                temps = hourly.get('temperature_2m', [])
                humidity = hourly.get('relative_humidity_2m', [])
                precip = hourly.get('precipitation', [])
                forecast_df = pd.DataFrame({
                    'Time': [t[-5:] if isinstance(t, str) else f"{i}:00" for i, t in enumerate(times[:24])],
                    'Temperature (°C)': [round(t, 1) for t in temps[:24]],
                    'Humidity (%)': [round(h, 1) for h in humidity[:24]],
                    'Precipitation (mm)': [round(p, 1) for p in precip[:24]]
                })
                fig_t = px.line(forecast_df, x='Time', y='Temperature (°C)', title="Temperature Forecast (24h)", markers=True)
                fig_t.update_layout(**make_plotly_dark())
                st.plotly_chart(fig_t, config={'displayModeBar': False, 'responsive': True})
                fig_h = px.line(forecast_df, x='Time', y='Humidity (%)', title="Humidity Forecast (24h)", markers=True)
                fig_h.update_layout(**make_plotly_dark())
                st.plotly_chart(fig_h, config={'displayModeBar': False, 'responsive': True})
                st.dataframe(forecast_df, width='stretch')
                if temps:
                    st.info(f"📊 **24h Summary:** Max {max(temps[:24]):.1f}°C, Min {min(temps[:24]):.1f}°C, Total Rain {sum(precip[:24]):.1f}mm")
        else:
            st.info("📍 Please set your location in the 'Real-time Weather' tab first.")

    with tab3:
        section_header(f"📡 {tr('Live_Market_Prices')}")
        mf1, mf2, mf3 = st.columns(3)
        with mf1:
            filter_crop = st.text_input("Filter by Crop", "")
        with mf2:
            filter_state = st.text_input("Filter by State", "Tamil Nadu")
        with mf3:
            filter_district = st.text_input("Filter by District", "")
        limit = st.slider(tr('Number_of_Records'), 10, 100, 50)
        if st.button(f"🔍 {tr('Fetch_Market_Prices')}", use_container_width=True):
            with st.spinner("Fetching live market prices from data.gov.in..."):
                prices = get_market_prices(
                    crop=filter_crop if filter_crop else None,
                    state=filter_state if filter_state else None,
                    district=filter_district if filter_district else None,
                    limit=limit
                )
                if prices:
                    df_prices = pd.DataFrame(prices)
                    st.success(f"✅ Found {len(df_prices)} records")
                    if 'modal_price' in df_prices.columns:
                        ps1, ps2, ps3 = st.columns(3)
                        ps1.metric("Average Price (₹/q)", f"{df_prices['modal_price'].mean():.2f}")
                        ps2.metric("Max Price", f"{df_prices['modal_price'].max():.2f}")
                        ps3.metric("Min Price", f"{df_prices['modal_price'].min():.2f}")
                    st.dataframe(df_prices, width='stretch')
                    csv = df_prices.to_csv(index=False)
                    st.download_button(f"📥 {tr('Download_Market_Data')}", csv,
                                       f"market_prices_{datetime.now().strftime('%Y%m%d')}.csv", "text/csv", use_container_width=True)
                    if 'commodity' in df_prices.columns and 'modal_price' in df_prices.columns:
                        fig_bar = px.bar(
                            df_prices.groupby('commodity')['modal_price'].mean().reset_index()
                                .sort_values('modal_price', ascending=False).head(10),
                            x='commodity', y='modal_price',
                            title="Top 10 Commodities by Average Price",
                            color='modal_price', color_continuous_scale='Viridis'
                        )
                        fig_bar.update_layout(**make_plotly_dark())
                        st.plotly_chart(fig_bar, config={'displayModeBar': False, 'responsive': True})
                    log_activity(st.session_state.username, "MARKET_PRICE", "Weather_Alerts", f"Fetched {len(df_prices)} price records")
                else:
                    st.warning("No market data found for the selected filters.")

# ─── COMMUNITY LEARNING ──────────────────────────────────────
elif page == "👥 " + tr("Community_Learning"):
    page_header("👥", tr("Community_Learning"), "Forum, learning resources, and field management.")

    tab1, tab2, tab3 = st.tabs([
        "💬 " + tr('Community_Forum'),
        "📚 " + tr('Learning_Resources'),
        "📍 Field Management"
    ])

    with tab1:
        section_header("💬 Community Forum")
        try:
            forum_df = pd.read_excel(FORUM_FILE)
        except:
            forum_df = pd.DataFrame(columns=["timestamp", "username", "title", "message"])

        with st.form("new_post_form"):
            st.markdown("#### ✍️ Create New Post")
            title = st.text_input(tr('Topic_Title'), max_chars=100, placeholder="What's on your mind?")
            message = st.text_area(tr('Message_Question'), max_chars=500, placeholder="Share your question, tip, or experience...")
            if st.form_submit_button(f"📝 {tr('Post')}", use_container_width=True):
                if title and message:
                    new_post = pd.DataFrame([{
                        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                        "username": st.session_state.username,
                        "title": title,
                        "message": message
                    }])
                    forum_df = pd.concat([forum_df, new_post], ignore_index=True)
                    forum_df.to_excel(FORUM_FILE, index=False)
                    st.success("✅ Post published!")
                    st.rerun()
                else:
                    st.warning("Please fill in both title and message.")

        st.markdown("---")
        section_header(f"📋 {tr('Recent_Posts')}")
        if not forum_df.empty:
            for _, row in forum_df.sort_values("timestamp", ascending=False).iterrows():
                st.markdown(f"""
<div class="forum-post">
  <h4>{row['title']}</h4>
  <div class="meta">By {row['username']} · {row['timestamp']}</div>
  <p>{row['message']}</p>
</div>
""", unsafe_allow_html=True)
        else:
            st.info("No posts yet. Start the conversation above!")

    with tab2:
        section_header(f"📚 {tr('Learning_Resources')}")
        lr1, lr2 = st.columns(2)
        with lr1:
            st.markdown("""
<div class="glass-card">
  <h4 style="color:var(--sky);margin:0 0 12px;">📘 Sustainable Farming</h4>
  <ul style="color:var(--text-secondary);font-size:0.85rem;padding-left:16px;">
    <li><a href="https://www.fao.org/3/ca5690en/ca5690en.pdf" style="color:var(--primary);">Integrated Nutrient Management (INM)</a></li>
    <li><a href="https://www.agriculture.gov.au/ag-farm-food/crops/crop-rotation" style="color:var(--primary);">Crop Rotation Guide</a></li>
    <li><a href="https://www.organic-world.net/" style="color:var(--primary);">Organic Farming Practices</a></li>
  </ul>
  <h4 style="color:var(--sky);margin:16px 0 12px;">💧 Water Management</h4>
  <ul style="color:var(--text-secondary);font-size:0.85rem;padding-left:16px;">
    <li><a href="https://www.irrigation.org.au/" style="color:var(--primary);">Drip Irrigation Basics</a></li>
    <li><a href="https://www.cseindia.org/rainwater-harvesting-105" style="color:var(--primary);">Rainwater Harvesting</a></li>
  </ul>
</div>
""", unsafe_allow_html=True)
        with lr2:
            st.markdown("""
<div class="glass-card">
  <h4 style="color:var(--sky);margin:0 0 12px;">📡 Precision Agriculture</h4>
  <ul style="color:var(--text-secondary);font-size:0.85rem;padding-left:16px;">
    <li><a href="https://www.iotforall.com/iot-in-agriculture" style="color:var(--primary);">IoT Sensors in Agriculture</a></li>
    <li><a href="https://www.fao.org/e-agriculture/news/drones-agriculture" style="color:var(--primary);">Drones for Crop Monitoring</a></li>
    <li><a href="https://www.copernicus.eu/en/applications/agriculture" style="color:var(--primary);">Satellite Weather Data</a></li>
  </ul>
  <h4 style="color:var(--sky);margin:16px 0 12px;">🌾 Crop Guides</h4>
  <ul style="color:var(--text-secondary);font-size:0.85rem;padding-left:16px;">
    <li><a href="https://www.irri.org/" style="color:var(--primary);">Rice Cultivation Handbook</a></li>
    <li><a href="https://wheat.org/" style="color:var(--primary);">Wheat Production Guide</a></li>
    <li><a href="https://avrdc.org/" style="color:var(--primary);">Vegetable Farming Tips</a></li>
  </ul>
</div>
""", unsafe_allow_html=True)

    with tab3:
        page_header("📍", "Field Management", "Add and manage your fields.")
        st.info("Fields added here can be used in Climate-Resilient simulations.")

        with st.form("add_field_form"):
            section_header("➕ Add New Field")
            fc1, fc2 = st.columns(2)
            with fc1:
                field_name = st.text_input("Field Name", value="My Field")
                latitude = st.number_input("Latitude", value=11.0168, format="%.4f")
                longitude = st.number_input("Longitude", value=76.9558, format="%.4f")
            with fc2:
                area_ha = st.number_input("Area (hectares)", value=2.5, min_value=0.1, step=0.1)
                address = st.text_area("Address", value="Coimbatore, Tamil Nadu")

            if st.form_submit_button("➕ Add Field", use_container_width=True):
                fields_df = load_excel(FIELDS_FILE, ["username", "field_name", "latitude", "longitude", "area_ha", "address"])
                existing = fields_df[
                    (fields_df["username"] == st.session_state.username) &
                    (fields_df["field_name"] == field_name)
                ]
                if not existing.empty:
                    st.error("Field with this name already exists!")
                else:
                    new_field = pd.DataFrame([{
                        "username": st.session_state.username,
                        "field_name": field_name,
                        "latitude": latitude,
                        "longitude": longitude,
                        "area_ha": area_ha,
                        "address": address
                    }])
                    fields_df = pd.concat([fields_df, new_field], ignore_index=True)
                    save_excel(fields_df, FIELDS_FILE)
                    st.success(f"✅ Field '{field_name}' added!")
                    log_activity(st.session_state.username, "ADD_FIELD", "Community_Learning", f"Added field: {field_name}")
                    st.rerun()

        section_header("Your Fields")
        user_fields = get_user_fields_df()
        if not user_fields.empty:
            cols = st.columns(2)
            for idx, (_, field) in enumerate(user_fields.iterrows()):
                with cols[idx % 2]:
                    st.markdown(f"""
<div class="field-card">
  <h4>📍 {field['field_name']}</h4>
  <p style="color:var(--text-secondary);font-size:0.85rem;margin:0;">
    <strong>Area:</strong> {field['area_ha']} ha &nbsp;|&nbsp;
    <strong>Coords:</strong> {field['latitude']:.4f}, {field['longitude']:.4f}
  </p>
  <p style="color:var(--text-muted);font-size:0.8rem;margin:4px 0 0;">{str(field['address'])[:60]}...</p>
</div>
""", unsafe_allow_html=True)

            section_header("🗺️ Field Map")
            m = folium.Map(
                location=[user_fields.iloc[0]['latitude'], user_fields.iloc[0]['longitude']],
                zoom_start=12
            )
            for _, field in user_fields.iterrows():
                folium.Marker(
                    [field['latitude'], field['longitude']],
                    popup=f"<b>{field['field_name']}</b><br>{field['area_ha']} ha",
                    tooltip=field['field_name'],
                    icon=folium.Icon(color='green', icon='leaf', prefix='fa')
                ).add_to(m)
            st_folium(m, width=700, height=400)
        else:
            st.info("No fields added yet. Use the form above to add your first field.")

# ─── REALTIME SENSOR ─────────────────────────────────────────
elif page == "📡 " + tr("RealTime_Sensor"):
    page_header("📡", tr("RealTime_Sensor"), "Simulated IoT sensor readings with AI-powered crop suggestions.")

    st.info("ℹ️ **Note:** Sensor data is simulated for demonstration. Real-world implementation requires actual IoT field sensors.")

    section_header(f"⚙️ {tr('ThingSpeak_Configuration')}")
    tc1, tc2 = st.columns(2)
    with tc1:
        st.text_input(f"🔢 {tr('Channel_ID')}", value=THINGSPEAK_CHANNEL_ID, disabled=True)
    with tc2:
        st.text_input(f"🔑 {tr('Read_API_Key')}", value=THINGSPEAK_READ_API_KEY, type="password", disabled=True)

    if st.button(f"📡 {tr('Fetch_Latest_Sensor_Data')}", use_container_width=True, type="primary"):
        with st.spinner(f"🔗 {tr('Connect_to_IoT_channel')}"):
            sensor_data = get_sensor_data()
            if sensor_data:
                section_header(f"📊 {tr('Live_Sensor_Values_display')}")
                s1, s2, s3, s4 = st.columns(4)
                temp = float(sensor_data.get("temp") or 0)
                hum = float(sensor_data.get("hum") or 0)
                moisture = float(sensor_data.get("moisture") or 0)
                ph = float(sensor_data.get("ph") or 7)
                with s1:
                    st.metric(f"🌡️ {tr('Temperature')}", f"{temp:.1f}°C", "Optimal" if 20<=temp<=35 else "Check")
                with s2:
                    st.metric(f"💧 {tr('Humidity')}", f"{hum:.1f}%", "Good" if 40<=hum<=80 else "Monitor")
                with s3:
                    st.metric(f"🌱 {tr('Soil_Moisture')}", f"{moisture:.1f}%", "Adequate" if 30<=moisture<=70 else "Irrigate")
                with s4:
                    st.metric(f"⚗️ {tr('Soil_pH')}", f"{ph:.1f}", "Optimal" if 6<=ph<=7.5 else "Adjust")
                st.caption(f"🕒 {tr('Last_updated')}: {sensor_data.get('timestamp')}")
                st.caption(f"📝 {sensor_data.get('note', 'Simulated data for demonstration')}")

                section_header("🤖 Real-time Prediction (AgriSmart Fusion™)")
                try:
                    sensor_features = {
                        'N': 50, 'P': 50, 'K': 50,
                        'temperature': temp, 'humidity': hum,
                        'ph': ph, 'rainfall': sensor_data.get('rain', 100)
                    }
                    input_array = []
                    for feature in X.columns:
                        if feature in sensor_features:
                            input_array.append(sensor_features[feature])
                        else:
                            input_array.append(X[feature].median())
                    input_df = pd.DataFrame([input_array], columns=X.columns)
                    input_scaled = scaler.transform(input_df)
                    predicted_idx = fusion_model.predict(input_scaled)[0]
                    predicted_crop = label_encoder.inverse_transform([predicted_idx])[0]

                    if hasattr(fusion_model, 'predict_proba'):
                        probs = fusion_model.predict_proba(input_scaled)[0]
                        top_3_idx = np.argsort(probs)[-3:][::-1]
                        top_3_crops = label_encoder.inverse_transform(top_3_idx)
                        top_3_probs = probs[top_3_idx]
                        final_scores = []
                        for crop, ml_score in zip(top_3_crops, top_3_probs):
                            market_weight = get_crop_market_weight(crop)
                            final_scores.append((ml_score * 0.7) + (market_weight * 0.3))
                        sorted_idx = np.argsort(final_scores)[::-1]
                        final_crops = [top_3_crops[i] for i in sorted_idx]
                        final_scores_sorted = [final_scores[i] for i in sorted_idx]
                        has_final_crops = True
                    else:
                        final_crops = [predicted_crop]
                        final_scores_sorted = [1.0]
                        has_final_crops = False

                    st.markdown(f"""
<div class="rec-panel">
  <div style="font-size:0.72rem;color:var(--text-muted);text-transform:uppercase;letter-spacing:0.1em;margin-bottom:6px;">
    🌾 Recommended Crop
  </div>
  <div style="font-size:2rem;font-weight:800;color:var(--text-primary);">
    {final_crops[0]}
  </div>
</div>
""", unsafe_allow_html=True)

                    if has_final_crops:
                        section_header("🥇 Top 3 (ML + Market)")
                        for i, (crop, score) in enumerate(zip(final_crops[:3], final_scores_sorted[:3]), 1):
                            mw = get_crop_market_weight(crop)
                            st.info(f"{i}. **{crop}** — Score: {score*100:.1f}% | Market weight: {mw:.2f}")

                    log_activity(st.session_state.username, "SENSOR_PREDICTION", "RealTime_Sensor", f"Auto-predicted {predicted_crop} from simulated sensor data")
                except Exception as e:
                    st.error(f"Prediction error: {str(e)}")

                section_header(f"💡 {tr('Fertilization_Irrigation_hints_display')}")
                for hint in suggest_fert_irrigation(sensor_data):
                    st.info(hint)

                section_header(f"🔄 Crop Rotation Advice")
                yield_df = get_user_yield_df()
                last_crop = None
                if not yield_df.empty:
                    last_crop = yield_df.sort_values('year', ascending=False).iloc[0]['crop']
                for suggestion in suggest_crop_rotation(last_crop):
                    st.success(suggestion)
            else:
                st.error("❌ Failed to fetch simulated sensor data.")

# ─── ADVANCED OPTIONS ─────────────────────────────────────────
elif page == "⚙️ " + tr("Advanced_Options"):
    page_header("⚙️", tr("Advanced_Options"), "Model insights, management, evaluation metrics, and system settings.")

    tab1, tab2, tab3, tab4 = st.tabs([
        "🤖 " + tr('Model_Insights'),
        "💾 " + tr('Model_Management'),
        "📊 " + tr('Evaluation_Metrics'),
        "⚙️ " + tr('Cache_System_Settings')
    ])

    with tab1:
        section_header("🤖 AgriSmart Fusion™ Model Insights")
        if model_results:
            fi_dict = dict(zip(X.columns, feature_importance))
            fig_fi = plot_feature_importance(dict(sorted(fi_dict.items(), key=lambda x: x[1], reverse=True)),
                                             f"Feature Importance (AgriSmart Fusion™)")
            st.plotly_chart(fig_fi, config={'displayModeBar': False, 'responsive': True})
            st.markdown(f"""
<div class="glass-card">
  <h4 style="color:var(--text-primary);margin:0 0 10px;">Model Architecture Summary</h4>
  <p style="color:var(--text-secondary);font-size:0.85rem;margin:4px 0;">• <strong>Type:</strong> Stacking Ensemble</p>
  <p style="color:var(--text-secondary);font-size:0.85rem;margin:4px 0;">• <strong>Base Estimators:</strong> XGBoost, Random Forest, SVM</p>
  <p style="color:var(--text-secondary);font-size:0.85rem;margin:4px 0;">• <strong>Meta-Learner:</strong> Logistic Regression</p>
  <p style="color:var(--text-secondary);font-size:0.85rem;margin:4px 0;">• <strong>Accuracy:</strong> {fusion_accuracy:.1f}% | <strong>Precision:</strong> {fusion_precision:.1f}% | <strong>Recall:</strong> {fusion_recall:.1f}% | <strong>F1:</strong> {fusion_f1:.1f}%</p>
  <p style="color:var(--text-secondary);font-size:0.85rem;margin:4px 0;">• <strong>CV Mean:</strong> {cv_scores.mean()*100:.1f}% ± {cv_scores.std()*100:.1f}%</p>
</div>
""", unsafe_allow_html=True)

    with tab2:
        section_header(f"💾 {tr('Model_Management')}")
        mm1, mm2 = st.columns(2)
        with mm1:
            st.markdown(f"#### 💾 {tr('Save_Model')}")
            model_name_input = st.text_input("Model Name", value="AgriSmart_Fusion_Crop_Model")
            st.text_area("Description", value="Stacking ensemble for crop recommendation")
            if st.button(f"💾 {tr('Save_Model')}", use_container_width=True):
                if model_results:
                    saved_path = save_model(fusion_model, model_name_input, fusion_accuracy,
                                            fusion_precision, fusion_recall, fusion_f1, list(X.columns))
                    st.success(f"{tr('Model_Saved')} → {saved_path}")
        with mm2:
            st.markdown(f"#### 📂 {tr('Load_Model')}")
            saved_models = load_models()
            if saved_models:
                selected_model = st.selectbox("Select Model", list(saved_models.keys()))
                if selected_model:
                    metadata = saved_models[selected_model]["metadata"]
                    st.write(f"**Name:** {metadata['name']}")
                    st.write(f"**Accuracy:** {metadata['accuracy']:.1f}%")
                    st.write(f"**Saved By:** {metadata['saved_by']} · {metadata['saved_date']}")
                    if st.button(f"🔄 {tr('Load_Model')}", use_container_width=True):
                        st.success(f"Model '{metadata['name']}' info loaded successfully!")
            else:
                st.info("No saved models found.")

    with tab3:
        section_header(f"📊 {tr('Evaluation_Metrics')}")
        if model_results:
            metrics_df = pd.DataFrame({
                'Metric': ['Accuracy', 'Precision', 'Recall', 'F1-Score', 'CV Mean'],
                'Value': [f"{fusion_accuracy:.1f}%", f"{fusion_precision:.1f}%",
                          f"{fusion_recall:.1f}%", f"{fusion_f1:.1f}%",
                          f"{cv_scores.mean()*100:.1f}% ± {cv_scores.std()*100:.1f}%"]
            })
            st.dataframe(metrics_df, width='stretch', hide_index=True)
            try:
                y_pred = fusion_model.predict(scaler.transform(X_test))
                cm = confusion_matrix(y_test, label_encoder.inverse_transform(y_pred), labels=label_encoder.classes_)
                fig_cm = px.imshow(cm, x=label_encoder.classes_[:10], y=label_encoder.classes_[:10],
                                   title="Confusion Matrix (Top 10 Crops)", color_continuous_scale='Blues')
                fig_cm.update_layout(**make_plotly_dark())
                st.plotly_chart(fig_cm, config={'displayModeBar': False, 'responsive': True})
            except:
                pass

    with tab4:
        section_header(f"⚙️ {tr('Cache_System_Settings')}")
        if st.button(f"🧹 {tr('Clear_All_Caches')}", use_container_width=True):
            st.cache_data.clear()
            st.cache_resource.clear()
            st.success("All caches cleared successfully!")
            time.sleep(0.5)
            st.rerun()
        section_header("System Information")
        st.json({
            "Dataset Samples": dataset_info['samples'] if dataset_info else 0,
            "Features": len(X.columns) if X is not None else 0,
            "Crop Classes": dataset_info['crop_classes'] if dataset_info else 0,
            "Active Model": model_name if model_results else "Not trained",
            "Model Accuracy": f"{fusion_accuracy:.1f}%" if model_results else "N/A",
            "Last Training": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        })

# ─── USER ACTIVITY ────────────────────────────────────────────
elif page == "📈 " + tr("User_Activity"):
    page_header("📈", tr("User_Activity"), "Track your actions and session history.")

    try:
        activity_df = pd.read_excel(ACTIVITY_FILE)
    except Exception:
        activity_df = pd.DataFrame(columns=["username", "timestamp", "action", "page", "details"])

    user_activities = activity_df[activity_df["username"] == st.session_state.username]

    if not user_activities.empty:
        section_header(f"📊 {tr('Your_Activities')}")
        ua1, ua2, ua3 = st.columns(3)
        with ua1:
            st.metric("Total Actions", len(user_activities))
        with ua2:
            st.metric(tr("First_Activity"), user_activities["timestamp"].min())
        with ua3:
            st.metric(tr("Last_Activity"), user_activities["timestamp"].max())

        section_header("📋 Recent Activities")
        st.dataframe(
            user_activities.sort_values("timestamp", ascending=False).head(20),
            width='stretch',
            column_config={
                "timestamp": "Timestamp", "action": "Action",
                "page": "Page", "details": "Details"
            }
        )
        csv = user_activities.to_csv(index=False)
        st.download_button(f"📥 {tr('Download_Activity_CSV')}", csv,
                           f"user_activity_{st.session_state.username}.csv", "text/csv", use_container_width=True)
    else:
        st.info(f"📝 {tr('No_activities_logged_yet')}")

# ─── SYSTEM FLOW ──────────────────────────────────────────────
elif page == "🚀 System Flow":
    from system_flow import show_animated_system_flow
    show_animated_system_flow()

# ─── CLIMATE RESILIENT ───────────────────────────────────────
elif page == "🛡️ Climate-Resilient":
    page_header("🛡️", "Climate-Resilient Crop Recommendations",
                "CR-C²RS — Counterfactual scenario analysis with future climate projections.")

    st.markdown("""
<div class="insight-card">
  <strong>🌍 Climate-Resilient Counterfactual Crop Recommendation System (CR-C²RS)</strong><br>
  <span style="color:var(--text-secondary);font-size:0.88rem;">
    This upgraded module includes <strong>future climate projections</strong> (2–3 months, 1 year, 5 years)
    based on historical patterns and seasonal forecasts. It helps farmers choose crops that will withstand
    climate shocks in coming seasons.
  </span>
</div>
""", unsafe_allow_html=True)

    col1, col2 = st.columns([2, 1])

    with col1:
        section_header("🌱 Input Field Parameters")
        st.markdown("#### Soil Nutrients")
        cn1, cn2, cn3 = st.columns(3)
        input_values = {}
        with cn1:
            input_values['N'] = st.slider("Nitrogen (N)", 0, 200, 50, key="cr_n")
        with cn2:
            input_values['P'] = st.slider("Phosphorus (P)", 0, 200, 40, key="cr_p")
        with cn3:
            input_values['K'] = st.slider("Potassium (K)", 0, 200, 30, key="cr_k")
        st.markdown("#### Weather Conditions")
        cw1, cw2, cw3 = st.columns(3)
        with cw1:
            input_values['temperature'] = st.slider("Temperature (°C)", 0, 50, 25, key="cr_temp")
        with cw2:
            input_values['humidity'] = st.slider("Humidity (%)", 0, 100, 65, key="cr_hum")
        with cw3:
            input_values['rainfall'] = st.slider("Rainfall (mm)", 0, 500, 100, key="cr_rain")
        input_values['ph'] = st.slider("Soil pH", 3.0, 10.0, 6.5, 0.1, key="cr_ph")

        section_header("🔮 Future Climate Projection")
        projection_horizon = st.selectbox(
            "Select projection horizon:",
            ["Next 2-3 Months", "Next 1 Year", "Next 5 Years"],
            help="Choose how far ahead to simulate climate conditions"
        )
        if projection_horizon == "Next 2-3 Months":
            future_scenarios = {"temperature_change": +0.8, "rainfall_change": -0.1, "humidity_change": -0.05, "description": "Slightly warmer, slightly drier than normal"}
        elif projection_horizon == "Next 1 Year":
            future_scenarios = {"temperature_change": +1.5, "rainfall_change": -0.2, "humidity_change": -0.1, "description": "Warmer, drier conditions expected"}
        else:
            future_scenarios = {"temperature_change": +2.5, "rainfall_change": -0.3, "humidity_change": -0.15, "description": "Significant warming and reduced rainfall"}
        st.info(f"**Projected climate for {projection_horizon}:** {future_scenarios['description']}")

        section_header("🌪️ Select Climate Scenarios")
        selected_scenarios = st.multiselect(
            "Choose scenarios (min 2 for resilience analysis):",
            list(CLIMATE_SCENARIOS.keys()),
            default=["normal", "drought", "heatwave"],
            format_func=lambda x: f"{CLIMATE_SCENARIOS[x]['icon']} {CLIMATE_SCENARIOS[x]['name']}"
        )
        with st.expander("📖 Scenario Descriptions"):
            for scenario in selected_scenarios:
                st.markdown(get_scenario_description(scenario))

        if st.button("🛡️ Analyze Climate Resilience", type="primary", use_container_width=True):
            if len(selected_scenarios) < 2:
                st.warning("Please select at least 2 scenarios for resilience analysis.")
            else:
                with st.spinner("Running climate resilience analysis with future projections..."):
                    scenario_results = {}
                    for scenario in selected_scenarios:
                        scenario_inputs = apply_scenario_to_features(input_values, scenario, list(input_values.keys()))
                        input_array = []
                        for feature in X.columns:
                            if feature in input_values:
                                idx = list(input_values.keys()).index(feature)
                                input_array.append(scenario_inputs[idx])
                            else:
                                input_array.append(X[feature].median())
                        input_scaled = scaler.transform([input_array])
                        if hasattr(fusion_model, 'predict_proba'):
                            probs = fusion_model.predict_proba(input_scaled)[0]
                        else:
                            probs = [0] * len(label_encoder.classes_)
                        top_5_idx = np.argsort(probs)[-5:][::-1]
                        top_5_crops = label_encoder.inverse_transform(top_5_idx)
                        top_5_probs = probs[top_5_idx]
                        scenario_results[scenario] = dict(zip(top_5_crops, top_5_probs))

                    adjusted_results = {}
                    for scenario, crop_probs in scenario_results.items():
                        adjusted = {}
                        for crop, prob in crop_probs.items():
                            if scenario == "drought" and future_scenarios["rainfall_change"] < 0:
                                if crop.lower() in ["rice", "sugarcane"]:
                                    prob *= 0.85
                                elif crop.lower() in ["millet", "sorghum"]:
                                    prob *= 1.1
                            if scenario == "heatwave" and future_scenarios["temperature_change"] > 0:
                                if crop.lower() in ["wheat", "potato"]:
                                    prob *= 0.8
                                elif crop.lower() in ["maize", "cotton"]:
                                    prob *= 1.05
                            adjusted[crop] = max(0, min(1, prob))
                        adjusted_results[scenario] = adjusted

                    section_header("📊 Scenario-wise Performance (with future projection)")
                    all_crops = set()
                    for results in adjusted_results.values():
                        all_crops.update(results.keys())
                    comparison_data = []
                    for crop in all_crops:
                        row = {"Crop": crop}
                        for scenario in selected_scenarios:
                            row[CLIMATE_SCENARIOS[scenario]["name"]] = adjusted_results[scenario].get(crop, 0)
                        comparison_data.append(row)
                    comparison_df = pd.DataFrame(comparison_data)
                    st.dataframe(comparison_df, width='stretch')

                    resilience_data = {}
                    for crop in all_crops:
                        crop_probs = {s: adjusted_results[s].get(crop, 0) for s in selected_scenarios}
                        resilience_data[crop] = crop_probs

                    resilience_scores = calculate_resilience_scores(resilience_data)
                    best_crop, best_score, all_scores = get_resilient_recommendation(resilience_data, method="robustness")

                    section_header("🏆 Resilience Analysis Results")
                    rc1, rc2 = st.columns(2)
                    with rc1:
                        if best_crop:
                            st.markdown(f"""
<div class="rec-panel">
  <div style="font-size:0.72rem;color:var(--text-muted);text-transform:uppercase;letter-spacing:0.1em;margin-bottom:6px;">
    🌾 Most Resilient for {projection_horizon}
  </div>
  <div style="font-size:2rem;font-weight:800;color:var(--text-primary);">{best_crop}</div>
</div>
""", unsafe_allow_html=True)
                            metrics = all_scores[best_crop]
                            st.metric("Robustness Score", f"{metrics['robustness']:.1%}")
                            st.metric("Worst-Case Performance", f"{metrics['worst_case']:.1%}")
                            st.metric("Stability", f"{metrics['stability']:.1%}")
                            if projection_horizon == "Next 2-3 Months":
                                st.info("• Irrigation: Increase frequency by 10%\n• Fertilizer: Apply split doses\n• Pest Watch: Monitor for aphids")
                            elif projection_horizon == "Next 1 Year":
                                st.info("• Crop Rotation: Alternate with legumes\n• Water Harvesting: Install collection systems\n• Variety Selection: Drought-tolerant seeds")
                            else:
                                st.info("• Micro-irrigation infrastructure investment\n• Organic matter to improve water retention\n• Diversify 20% area to resilient crops")
                    with rc2:
                        top_crops = sorted(all_scores.items(), key=lambda x: x[1]['robustness'], reverse=True)[:3]
                        if top_crops:
                            crop_names = [crop for crop, _ in top_crops]
                            fig_radar = plot_resilience_radar(all_scores, crop_names)
                            st.plotly_chart(fig_radar, config={'displayModeBar': False, 'responsive': True})

                    with st.expander("📈 Detailed Resilience Scores"):
                        formatted_scores = format_resilience_scores(all_scores)
                        scores_df = pd.DataFrame(formatted_scores).T
                        st.dataframe(scores_df, width='stretch')

                    normal_best = max(resilience_data.keys(), key=lambda x: resilience_data[x].get("normal", 0))
                    if best_crop != normal_best:
                        st.warning(f"**💡 Insight:** **{normal_best}** performs best under normal conditions, but **{best_crop}** is more resilient to projected climate shifts. Choose **{best_crop}** to minimize risk.")
                    else:
                        st.success(f"**✅ Excellent:** **{best_crop}** is both best performer AND most resilient — safe choice for {projection_horizon}.")

                    log_activity(st.session_state.username, "CLIMATE_RESILIENCE", "Climate-Resilient",
                                 f"Analyzed {len(selected_scenarios)} scenarios with {projection_horizon}, recommended {best_crop}")

    with col2:
        st.markdown("""
<div class="glass-card">
  <h4 style="color:var(--text-primary);margin:0 0 12px;">💡 How It Works</h4>
  <p style="color:var(--text-secondary);font-size:0.82rem;line-height:1.7;margin:0;">
    <strong>1. Baseline Prediction</strong><br>Normal conditions recommendation<br><br>
    <strong>2. Scenario Testing</strong><br>• Drought (−30% rain)<br>• Heatwave (+3°C)<br>
    • Excess rain (+40%)<br>• Cold stress (−3°C)<br><br>
    <strong>3. Future Climate Adjustment</strong><br>Seasonal forecast integration<br><br>
    <strong>4. Resilience Scoring</strong><br>Worst-case · Average · Stability · Recovery · Robustness<br><br>
    <strong>5. Smart Recommendation</strong><br>Most stable crop under projected future climate
  </p>
</div>
""", unsafe_allow_html=True)
        st.markdown("""
<div class="glass-card" style="margin-top:16px;">
  <h4 style="color:var(--text-primary);margin:0 0 12px;">📊 Resilience Metrics</h4>
  <p style="color:var(--text-secondary);font-size:0.82rem;margin:4px 0;"><strong>Worst Case:</strong> Min probability across scenarios</p>
  <p style="color:var(--text-secondary);font-size:0.82rem;margin:4px 0;"><strong>Average:</strong> Mean probability across scenarios</p>
  <p style="color:var(--text-secondary);font-size:0.82rem;margin:4px 0;"><strong>Stability:</strong> 1 − standard deviation</p>
  <p style="color:var(--text-secondary);font-size:0.82rem;margin:4px 0;"><strong>Recovery:</strong> Worst / Normal ratio</p>
  <p style="color:var(--text-secondary);font-size:0.82rem;margin:4px 0;"><strong>Robustness:</strong> Weighted combined score</p>
</div>
""", unsafe_allow_html=True)

# ============================================================
# 18. AGRI DECISION INTELLIGENCE v2.0 - UPGRADED
# ============================================================
elif page == "🧠 Agri Decision Intelligence":
    
    page_header("🧠", "Agri Decision Intelligence v2.0", "Sensor-Driven AI Decision Engine with ThingSpeak IoT Integration")
    
    st.markdown("""
    <div class="insight-card" style="background: linear-gradient(135deg, rgba(99,102,241,0.15), rgba(34,197,94,0.08)); border: 1px solid rgba(99,102,241,0.35);">
        <div style="display:flex; align-items:center; gap:12px;">
            <span style="font-size:2.5rem;">🔥</span>
            <div>
                <strong style="font-size:1.1rem;">Agri Decision Intelligence Engine v2.0</strong><br>
                <span style="color:var(--text-secondary);font-size:0.85rem;">
                    Upgraded with ThingSpeak IoT • Enhanced Intelligence Metrics • Explainable AI
                </span>
            </div>
        </div>
        <div style="display:flex; gap:8px; margin-top:12px; flex-wrap:wrap;">
            <span class="badge badge-primary">📡 IoT Sensors</span>
            <span class="badge badge-accent">🧠 Explainable AI</span>
            <span class="badge badge-sky">📊 Multi-Factor</span>
        </div>
    </div>
    """, unsafe_allow_html=True)
    
    def normalize(values):
        """Normalize values to 0-1 scale with epsilon for stability"""
        vals = list(values.values()) if isinstance(values, dict) else list(values)
        min_v = min(vals)
        max_v = max(vals)
        if max_v == min_v:
            return {k: 0.5 for k in values} if isinstance(values, dict) else [0.5] * len(vals)
        if isinstance(values, dict):
            return {k: (v - min_v) / (max_v - min_v + 1e-6) for k, v in values.items()}
        return [(v - min_v) / (max_v - min_v + 1e-6) for v in vals]
    
    # 22 Indian Crops with Climate Sensitivity Data
    CROP_DATA = {
        "Rice": {"temp": 28, "humidity": 80, "rainfall": 150, "sensitivity": {"drought": -0.5, "heatwave": -0.3, "excess_rain": +0.2, "cold_stress": -0.1}, "disease_weight": 0.5, "base_prob": 0.88},
        "Wheat": {"temp": 18, "humidity": 60, "rainfall": 80, "sensitivity": {"drought": -0.4, "heatwave": -0.6, "excess_rain": -0.2, "cold_stress": +0.3}, "disease_weight": 0.6, "base_prob": 0.85},
        "Maize": {"temp": 25, "humidity": 65, "rainfall": 100, "sensitivity": {"drought": -0.4, "heatwave": -0.2, "excess_rain": -0.1, "cold_stress": -0.2}, "disease_weight": 0.5, "base_prob": 0.87},
        "Cotton": {"temp": 30, "humidity": 60, "rainfall": 70, "sensitivity": {"drought": -0.3, "heatwave": +0.2, "excess_rain": -0.3, "cold_stress": -0.2}, "disease_weight": 0.6, "base_prob": 0.82},
        "Sugarcane": {"temp": 28, "humidity": 70, "rainfall": 150, "sensitivity": {"drought": -0.3, "heatwave": -0.2, "excess_rain": +0.1, "cold_stress": -0.2}, "disease_weight": 0.4, "base_prob": 0.90},
        "Potato": {"temp": 18, "humidity": 75, "rainfall": 60, "sensitivity": {"drought": -0.2, "heatwave": -0.5, "excess_rain": -0.2, "cold_stress": +0.2}, "disease_weight": 0.7, "base_prob": 0.83},
        "Tomato": {"temp": 24, "humidity": 65, "rainfall": 60, "sensitivity": {"drought": -0.3, "heatwave": -0.4, "excess_rain": -0.3, "cold_stress": -0.2}, "disease_weight": 0.8, "base_prob": 0.80},
        "Chickpea": {"temp": 22, "humidity": 55, "rainfall": 40, "sensitivity": {"drought": -0.2, "heatwave": -0.3, "excess_rain": -0.2, "cold_stress": +0.1}, "disease_weight": 0.5, "base_prob": 0.84},
        "Onion": {"temp": 22, "humidity": 60, "rainfall": 50, "sensitivity": {"drought": -0.3, "heatwave": -0.4, "excess_rain": -0.4, "cold_stress": -0.1}, "disease_weight": 0.6, "base_prob": 0.78},
        "Garlic": {"temp": 18, "humidity": 55, "rainfall": 40, "sensitivity": {"drought": -0.2, "heatwave": -0.5, "excess_rain": -0.3, "cold_stress": +0.2}, "disease_weight": 0.5, "base_prob": 0.82},
        "Mustard": {"temp": 20, "humidity": 60, "rainfall": 50, "sensitivity": {"drought": -0.3, "heatwave": -0.4, "excess_rain": -0.2, "cold_stress": +0.2}, "disease_weight": 0.5, "base_prob": 0.83},
        "Groundnut": {"temp": 28, "humidity": 65, "rainfall": 80, "sensitivity": {"drought": -0.4, "heatwave": -0.3, "excess_rain": -0.2, "cold_stress": -0.1}, "disease_weight": 0.6, "base_prob": 0.81},
        "Soybean": {"temp": 26, "humidity": 65, "rainfall": 90, "sensitivity": {"drought": -0.3, "heatwave": -0.3, "excess_rain": -0.2, "cold_stress": -0.2}, "disease_weight": 0.5, "base_prob": 0.84},
        "Pigeon Pea": {"temp": 26, "humidity": 60, "rainfall": 100, "sensitivity": {"drought": -0.3, "heatwave": -0.2, "excess_rain": +0.1, "cold_stress": -0.2}, "disease_weight": 0.5, "base_prob": 0.85},
        "Green Gram": {"temp": 28, "humidity": 55, "rainfall": 50, "sensitivity": {"drought": -0.4, "heatwave": -0.3, "excess_rain": -0.2, "cold_stress": -0.2}, "disease_weight": 0.5, "base_prob": 0.82},
        "Black Gram": {"temp": 28, "humidity": 60, "rainfall": 60, "sensitivity": {"drought": -0.3, "heatwave": -0.3, "excess_rain": -0.1, "cold_stress": -0.2}, "disease_weight": 0.5, "base_prob": 0.81},
        "Jute": {"temp": 30, "humidity": 75, "rainfall": 150, "sensitivity": {"drought": -0.2, "heatwave": +0.1, "excess_rain": +0.3, "cold_stress": -0.3}, "disease_weight": 0.5, "base_prob": 0.86},
        "Tea": {"temp": 22, "humidity": 80, "rainfall": 180, "sensitivity": {"drought": -0.4, "heatwave": -0.5, "excess_rain": +0.1, "cold_stress": -0.2}, "disease_weight": 0.6, "base_prob": 0.75},
        "Coffee": {"temp": 22, "humidity": 75, "rainfall": 160, "sensitivity": {"drought": -0.4, "heatwave": -0.4, "excess_rain": +0.1, "cold_stress": -0.2}, "disease_weight": 0.6, "base_prob": 0.74},
        "Bajra": {"temp": 30, "humidity": 50, "rainfall": 40, "sensitivity": {"drought": +0.1, "heatwave": -0.1, "excess_rain": -0.3, "cold_stress": -0.3}, "disease_weight": 0.4, "base_prob": 0.88},
        "Jowar": {"temp": 28, "humidity": 55, "rainfall": 50, "sensitivity": {"drought": +0.1, "heatwave": -0.2, "excess_rain": -0.2, "cold_stress": -0.2}, "disease_weight": 0.4, "base_prob": 0.87},
        "Ragi": {"temp": 26, "humidity": 60, "rainfall": 60, "sensitivity": {"drought": +0.1, "heatwave": -0.2, "excess_rain": -0.2, "cold_stress": -0.2}, "disease_weight": 0.4, "base_prob": 0.86},
        "Barley": {"temp": 18, "humidity": 55, "rainfall": 50, "sensitivity": {"drought": -0.3, "heatwave": -0.5, "excess_rain": -0.2, "cold_stress": +0.3}, "disease_weight": 0.5, "base_prob": 0.84},
    }
    
    CROP_SENSITIVITY = {crop: data["sensitivity"] for crop, data in CROP_DATA.items()}
    DISEASE_WEIGHTS = {crop: data["disease_weight"] for crop, data in CROP_DATA.items()}
    
    def calculate_climate_resilience(temperature, humidity, soil_moisture, rainfall, crops, scenarios=None, scenario_multiplier=1.0):
        """Calculate climate resilience scores for crops with crop-specific sensitivity"""
        if scenarios is None:
            scenarios = ["normal", "drought", "heatwave", "excess_rain"]
        
        crop_resilience = {}
        for crop in crops:
            scenario_probs = {}
            crop_lower = crop.lower()
            
            crop_data = CROP_DATA.get(crop, {"temp": 25, "humidity": 65, "rainfall": 80, "base_prob": 0.80})
            optimal_temp = crop_data.get("temp", 25)
            optimal_humidity = crop_data.get("humidity", 65)
            base_prob = crop_data.get("base_prob", 0.80)
            sensitivity = CROP_SENSITIVITY.get(crop, {})
            
            for scenario in scenarios:
                scenario_changes = CLIMATE_SCENARIOS.get(scenario, CLIMATE_SCENARIOS["normal"]).get("changes", {})
                
                temp = temperature + scenario_changes.get("temperature", 0)
                hum = humidity + scenario_changes.get("humidity", 0) * 100
                moist = soil_moisture + scenario_changes.get("soil_moisture", 0) * 100
                
                temp_diff = abs(temp - optimal_temp)
                hum_diff = abs(hum - optimal_humidity)
                
                temp_factor = max(0, 1 - (temp_diff / 15))
                hum_factor = max(0, 1 - (hum_diff / 30))
                
                scenario_effect = temp_factor * 0.5 + hum_factor * 0.5
                sensitivity_modifier = sensitivity.get(scenario, 0) * scenario_multiplier
                
                scenario_probs[scenario] = max(0, min(1.0, base_prob * scenario_effect * (1 + sensitivity_modifier)))
            
            resilience = calculate_resilience_scores({crop: scenario_probs})
            crop_resilience[crop] = {
                "stability": resilience.get(crop, {}).get("stability", 0.5),
                "robustness": resilience.get(crop, {}).get("robustness", 0.5),
                "worst_case": resilience.get(crop, {}).get("worst_case", 0.3),
                "scenario_probs": scenario_probs
            }
        
        return crop_resilience
    
    def calculate_profit(market_prices, input_costs, disease_risks, impact_factor=0.5):
        """Calculate risk-adjusted profit for crops"""
        profits = {}
        for crop in market_prices.keys():
            base_profit = market_prices[crop] - input_costs.get(crop, input_costs.get(list(input_costs.keys())[0], 50000))
            disease_risk = disease_risks.get(crop, 0.3)
            adjusted_profit = base_profit * (1 - disease_risk * impact_factor)
            profits[crop] = {
                "base_profit": base_profit,
                "adjusted_profit": adjusted_profit,
                "disease_adjustment": disease_risk * impact_factor
            }
        return profits
    
    def calculate_consistency(scenario_probs):
        """Calculate consistency score based on performance across scenarios"""
        if not scenario_probs:
            return 0.5
        probs = list(scenario_probs.values())
        if len(probs) < 2:
            return 1.0
        std_dev = np.std(probs)
        return max(0, 1 - std_dev)
    
    def calculate_confidence(stability, disease_risk, consistency=0.5):
        """Advanced confidence model with multiple factors"""
        return (0.4 * stability + 
                0.3 * (1 - disease_risk) + 
                0.3 * consistency)
    
    def calculate_final_score(stability_scores, normalized_profits, disease_risks, weights=None):
        """Calculate final decision score combining all factors with disease weights"""
        if weights is None:
            weights = {"stability": 0.4, "profit": 0.4, "disease": 0.2}
        
        final_scores = {}
        for crop in stability_scores.keys():
            stability = stability_scores.get(crop, 0.5)
            profit = normalized_profits.get(crop, 0.5)
            disease_risk = disease_risks.get(crop, 0.5)
            disease_weight = DISEASE_WEIGHTS.get(crop, 0.5)
            disease_factor = 1 - disease_risk * disease_weight
            
            score = (weights["stability"] * stability + 
                    weights["profit"] * profit + 
                    weights["disease"] * disease_factor)
            final_scores[crop] = max(0, min(1, score))
        
        return final_scores
    
    def generate_tradeoff_explanation(best_crop, all_crops_data):
        """Generate detailed trade-off explanation"""
        best = all_crops_data[best_crop]
        explanations = [f"**{best_crop}** is recommended due to:"]
        
        explanations.append(f"- Climate stability: {best['stability']:.0%}")
        explanations.append(f"- Disease resistance: {(1-best['disease_risk'])*100:.0f}% (weighted)")
        explanations.append(f"- Normalized profit score: {best['normalized_profit']:.2f}")
        
        explanations.append("\n**Why NOT others?**")
        
        for crop, data in sorted(all_crops_data.items(), key=lambda x: x[1]['final_score'], reverse=True):
            if crop == best_crop:
                continue
            
            reasons = []
            if data['stability'] < best['stability'] - 0.1:
                reasons.append(f"lower stability ({data['stability']:.0%} vs {best['stability']:.0%})")
            if data['disease_risk'] > best['disease_risk'] + 0.1:
                reasons.append(f"higher disease risk ({data['disease_risk']*100:.0f}%)")
            if data['normalized_profit'] < best['normalized_profit'] - 0.2:
                reasons.append(f"lower profitability")
            
            if reasons:
                explanations.append(f"- **{crop}**: {'; '.join(reasons)}")
        
        return "\n".join(explanations)
    
    def decision_engine_api(input_data):
        """API-ready decision engine function - UNIFIED DATA PIPELINE"""
        crops = input_data.get("crops", [])
        temperature = input_data.get("temperature", 28)
        humidity = input_data.get("humidity", 65)
        soil_moisture = input_data.get("soil_moisture", 50)
        rainfall = input_data.get("rainfall", 150)
        market_prices = input_data.get("market_prices", {})
        input_costs = input_data.get("input_costs", {})
        weights = input_data.get("weights", {"stability": 0.4, "profit": 0.4, "disease": 0.2})
        impact_factor = input_data.get("impact_factor", 0.5)
        scenario_multiplier = input_data.get("scenario_multiplier", 1.0)
        
        climate_resilience = calculate_climate_resilience(
            temperature, humidity, soil_moisture, rainfall, crops,
            scenario_multiplier=scenario_multiplier
        )
        
        env_conditions = {"temperature": temperature, "humidity": humidity, "soil_moisture": soil_moisture}
        disease_df = calculate_batch_disease_risk(env_conditions, crops)
        disease_risks = {row["crop"]: row["disease_risk"] for _, row in disease_df.iterrows()}
        
        profits = calculate_profit(market_prices, input_costs, disease_risks, impact_factor)
        
        stability_scores = {crop: climate_resilience[crop]["stability"] for crop in crops}
        normalized_profits = normalize({crop: profits[crop]["adjusted_profit"] for crop in crops})
        final_scores = calculate_final_score(stability_scores, normalized_profits, disease_risks, weights)
        
        consistency_scores = {
            crop: calculate_consistency(climate_resilience[crop]["scenario_probs"]) 
            for crop in crops
        }
        
        confidence_scores = {
            crop: calculate_confidence(stability_scores[crop], disease_risks[crop], consistency_scores[crop])
            for crop in crops
        }
        
        ranked_crops = sorted(final_scores.items(), key=lambda x: x[1], reverse=True)
        best_crop = ranked_crops[0][0]
        
        all_crops_data = {}
        for crop in crops:
            all_crops_data[crop] = {
                "stability": stability_scores.get(crop, 0),
                "disease_risk": disease_risks.get(crop, 0),
                "normalized_profit": normalized_profits.get(crop, 0),
                "final_score": final_scores.get(crop, 0),
                "adjusted_profit": profits.get(crop, {}).get("adjusted_profit", 0),
                "consistency": consistency_scores.get(crop, 0),
                "robustness": climate_resilience.get(crop, {}).get("robustness", 0),
                "worst_case": climate_resilience.get(crop, {}).get("worst_case", 0)
            }
        
        explanation = generate_tradeoff_explanation(best_crop, all_crops_data)
        best_confidence = confidence_scores[best_crop]
        
        ranking_df = pd.DataFrame([
            {
                "Rank": i + 1,
                "Crop": crop,
                "Stability": f"{stability_scores[crop]:.1%}",
                "Disease Risk": f"{disease_risks[crop]*100:.0f}%",
                "Base Profit": f"Rs.{profits[crop]['base_profit']/1000:.0f}K",
                "Norm Profit": f"{normalized_profits.get(crop, 0):.2f}",
                "Final Score": f"{final_scores[crop]:.1%}",
                "Confidence": f"{confidence_scores[crop]:.0%}"
            }
            for i, (crop, _) in enumerate(ranked_crops)
        ])
        
        return {
            "best_crop": best_crop,
            "best_score": final_scores[best_crop],
            "best_confidence": best_confidence,
            "ranking": ranked_crops,
            "ranking_df": ranking_df,
            "all_data": all_crops_data,
            "confidence_scores": confidence_scores,
            "consistency_scores": consistency_scores,
            "explanation": explanation,
            "stability_scores": stability_scores,
            "disease_risks": disease_risks,
            "profits": profits,
            "normalized_profits": normalized_profits,
            "final_scores": final_scores
        }
    
    page_header("🧠", "Agri Decision Intelligence", 
                "Multi-factor AI decision engine combining Climate Resilience, Disease Risk, and Economic Optimization")
    
    st.markdown("""
    <div class="insight-card">
        <strong>🧠 PD-CARE Engine™ — Precision Decision for Agricultural Crop Analysis and Recommendations</strong><br>
        <span style="color:var(--text-secondary);font-size:0.88rem;">
            This intelligent system performs <strong>multi-dimensional risk-adjusted scoring</strong> combining sensor data,
            climate resilience, disease vulnerability, and economic optimization to answer:
            <em>"Which crop gives maximum SAFE profit under future climate and disease uncertainty?"</em>
        </span>
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("### 📡 ThingSpeak IoT Sensor Configuration")
    
    col_sensor1, col_sensor2 = st.columns([1, 1])
    
    with col_sensor1:
        with st.container():
            st.markdown("""
            <div class="glass-card" style="padding:16px;">
                <h4 style="margin:0 0 12px;">🔌 ThingSpeak Connection Settings</h4>
            """, unsafe_allow_html=True)
            
            channel_id_input = st.text_input(
                "Channel ID",
                value=st.session_state.get("ts_channel_v2", THINGSPEAK_CHANNEL_ID),
                help="ThingSpeak Channel ID"
            )
            read_api_key_input = st.text_input(
                "Read API Key",
                value=st.session_state.get("ts_key_v2", THINGSPEAK_READ_API_KEY),
                type="password",
                help="ThingSpeak Read API Key"
            )
            st.session_state["ts_channel_v2"] = channel_id_input
            st.session_state["ts_key_v2"] = read_api_key_input
    
    with col_sensor2:
        sensor_data = None
        use_sensors = st.checkbox("📡 Enable Live Sensor Data", value=True, help="Fetch real-time data from ThingSpeak")
        
        if use_sensors:
            with st.spinner("Connecting to ThingSpeak IoT..."):
                sensor_data = fetch_thingspeak_data(channel_id_input, read_api_key_input)
            
            if sensor_data:
                sensor_status = get_sensor_status(sensor_data)
                status_color = "#22C55E" if sensor_status["status"] == "online" else ("#F59E0B" if sensor_status["status"] == "partial" else "#EF4444")
                status_icon = "🟢" if sensor_status["status"] == "online" else ("🟡" if sensor_status["status"] == "partial" else "🔴")
                
                st.markdown(f"""
                <div class="glass-card" style="padding:14px; border-left:3px solid {status_color};">
                    <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:10px;">
                        <span>{status_icon} <strong>{sensor_status["status"].upper()}</strong></span>
                        <span class="badge">Reliability: {sensor_status["reliability"]*100:.0f}%</span>
                    </div>
                    <div style="display:grid; grid-template-columns:repeat(4,1fr); gap:8px; font-size:0.85rem;">
                        <div>🌡️ <strong>{sensor_data.get('temperature', 'N/A')}°C</strong></div>
                        <div>💧 <strong>{sensor_data.get('humidity', 'N/A')}%</strong></div>
                        <div>🌱 <strong>{sensor_data.get('soil_moisture', 'N/A')}%</strong></div>
                        <div>🌧️ <strong>{sensor_data.get('rainfall', 'N/A')}mm</strong></div>
                    </div>
                </div>
                """, unsafe_allow_html=True)
            else:
                st.warning("⚠️ Could not connect to ThingSpeak. Using fallback values.")
        
        st.markdown("</div>", unsafe_allow_html=True)
    
    st.markdown("---")
    
    st.markdown("### 🌾 Crop Selection")
    
    available_crops = [
        "Rice", "Wheat", "Maize", "Cotton", "Sugarcane", "Potato", "Tomato", "Chickpea",
        "Onion", "Garlic", "Mustard", "Groundnut", "Soybean", "Pigeon Pea", "Green Gram",
        "Black Gram", "Jute", "Tea", "Coffee", "Bajra", "Jowar", "Ragi", "Barley"
    ]
    
    col_crop1, col_crop2 = st.columns([2, 1])
    
    with col_crop1:
        selected_crops = st.multiselect(
            "Select Crops to Analyze",
            available_crops,
            default=["Rice", "Wheat", "Maize", "Cotton", "Sugarcane"],
            help="Select at least 2 crops for comparison"
        )
    
    with col_crop2:
        st.markdown("#### Quick Presets")
        preset = st.selectbox("Use Preset",
                              ["Custom Selection", "Major Cereals", "Pulses", "Cash Crops", "Oilseeds", "All Crops"])
        
        if preset == "Major Cereals":
            selected_crops = ["Rice", "Wheat", "Maize", "Bajra", "Jowar", "Ragi"]
        elif preset == "Pulses":
            selected_crops = ["Chickpea", "Pigeon Pea", "Green Gram", "Black Gram"]
        elif preset == "Cash Crops":
            selected_crops = ["Cotton", "Sugarcane", "Jute"]
        elif preset == "Oilseeds":
            selected_crops = ["Mustard", "Groundnut", "Soybean"]
        elif preset == "All Crops":
            selected_crops = available_crops
    
    if len(selected_crops) < 2:
        st.warning("⚠️ Please select at least 2 crops for comparison analysis.")
        st.stop()
    
    default_values = {
        "temperature": sensor_data.get("temperature", 28.0) if sensor_data else 28.0,
        "humidity": sensor_data.get("humidity", 65.0) if sensor_data else 65.0,
        "soil_moisture": sensor_data.get("soil_moisture", 50.0) if sensor_data else 50.0,
        "rainfall": sensor_data.get("rainfall", 150.0) if sensor_data else 150.0,
    }
    
    st.markdown("### 🌡️ Environmental Inputs")
    
    col_env1, col_env2 = st.columns([1, 1])
    
    with col_env1:
        temperature = st.slider("🌡️ Temperature (°C)", 15.0, 45.0, default_values["temperature"], 0.5, key="di_temp",
                            disabled=use_sensors and sensor_data is not None,
                            help="From sensor" if use_sensors and sensor_data else None)
        humidity = st.slider("💧 Humidity (%)", 20.0, 100.0, default_values["humidity"], 1.0, key="di_hum",
                           disabled=use_sensors and sensor_data is not None)
        soil_moisture = st.slider("🌱 Soil Moisture (%)", 10.0, 100.0, default_values["soil_moisture"], 1.0, key="di_moisture",
                                disabled=use_sensors and sensor_data is not None)
        rainfall = st.slider("🌧️ Rainfall (mm)", 0.0, 500.0, default_values["rainfall"], 5.0, key="di_rainfall",
                           disabled=use_sensors and sensor_data is not None)
    
    with col_env2:
        impact_factor = st.slider("⚖️ Disease Impact Factor", 0.0, 1.0, 0.5, 0.05, help="Risk adjustment intensity")
        
        scenario_mode = st.selectbox("🌪️ Climate Scenario", ["Balanced", "Extreme", "Drought", "Flood"], help="Scenario severity")
        scenario_multiplier = {"Balanced": 1.0, "Extreme": 1.5, "Drought": 1.3, "Flood": 1.3}.get(scenario_mode, 1.0)
        
        show_whatif = st.checkbox("🔮 Show What-If Analysis", value=False)
        
        if use_sensors and sensor_data:
            st.caption("📡 Values from ThingSpeak sensors. Disable to manually adjust.")
    
    st.markdown("### 🎛️ Score Weights")
    col_weights = st.columns(3)
    with col_weights[0]:
        climate_weight = st.slider("🛡️ Climate", 0.0, 1.0, 0.4, 0.05, key="climate_weight")
    with col_weights[1]:
        profit_weight = st.slider("💰 Profit Weight", 0.0, 1.0, 0.4, 0.05, key="profit_weight")
    with col_weights[2]:
        disease_weight = st.slider("🦠 Disease Weight", 0.0, 1.0, 0.2, 0.05, key="disease_weight")
    
    weights = {"stability": climate_weight, "profit": profit_weight, "disease": disease_weight}
    
    st.markdown("#### ✏️ Disease Override (Optional)")
    manual_override = st.checkbox("Manual Disease Override", value=False, 
                                 help="Manually set disease risk values instead of auto simulation")
    
    manual_disease_risks = {}
    if manual_override:
        st.markdown("**Set Disease Risk (%) for Each Crop:**")
        override_cols = st.columns(4)
        for i, crop in enumerate(selected_crops):
            with override_cols[i % 4]:
                manual_disease_risks[crop] = st.slider(
                    f"{crop}", 0, 100, 30, 5, 
                    key=f"manual_disease_{crop}",
                    help=f"Manual disease risk for {crop}"
                )
    
    st.markdown("---")
    
    # ============ ECONOMIC PARAMETERS ============
    st.markdown("### 💰 Economic Parameters (₹ per hectare) - Live from Government API")
    
    col_econ1, col_econ2 = st.columns(2)
    
    with col_econ1:
        market_prices = {}
        st.markdown("**Market Prices (₹/Quintal) - Live Data**")
        price_cols = st.columns([1, 1, 1, 1] + [1] * len(selected_crops))
        
        col_refresh, col_status = st.columns([1, 3])
        with col_refresh:
            if st.button("🔄 Refresh from API", key="refresh_prices_btn"):
                st.cache_data.clear()
                st.rerun()
        
        with col_status:
            st.caption("📡 Live prices from data.gov.in (Agmarknet)")
        
        live_prices = get_live_crop_prices()
        fallback_prices = {
            "Rice": 2200, "Wheat": 2100, "Maize": 1962, "Cotton": 5500, "Sugarcane": 350,
            "Potato": 1200, "Tomato": 1500, "Chickpea": 4500, "Onion": 1500, "Garlic": 8000,
            "Mustard": 4200, "Groundnut": 4800, "Soybean": 4000, "Pigeon Pea": 5000,
            "Green Gram": 4500, "Black Gram": 4200, "Jute": 4500, "Tea": 15000,
            "Coffee": 18000, "Bajra": 2000, "Jowar": 2100, "Ragi": 2200, "Barley": 1800
        }
        default_prices = {crop: live_prices.get(crop, fallback_prices.get(crop, 2000)) for crop in fallback_prices}
        
        price_cols = st.columns(4)
        for i, crop in enumerate(selected_crops):
            with price_cols[i % 4]:
                market_prices[crop] = st.number_input(f"{crop}", min_value=100, value=default_prices.get(crop, 2000), step=100, key=f"price_{crop}")
    
    with col_econ2:
        input_costs = {}
        st.markdown("**Input Costs (₹/hectare)**")
        cost_cols = st.columns(4)
        default_costs = {
            "Rice": 45000, "Wheat": 40000, "Maize": 35000, "Cotton": 55000, "Sugarcane": 60000,
            "Potato": 50000, "Tomato": 40000, "Chickpea": 30000, "Onion": 35000, "Garlic": 40000,
            "Mustard": 25000, "Groundnut": 35000, "Soybean": 30000, "Pigeon Pea": 28000,
            "Green Gram": 25000, "Black Gram": 25000, "Jute": 35000, "Tea": 80000,
            "Coffee": 90000, "Bajra": 20000, "Jowar": 22000, "Ragi": 22000, "Barley": 25000
        }
        for i, crop in enumerate(selected_crops):
            with cost_cols[i % 4]:
                input_costs[crop] = st.number_input(f"{crop}", min_value=5000, value=default_costs.get(crop, 40000), step=1000, key=f"cost_{crop}")
    
    st.markdown("---")
    
    if st.button("🔥 Run Intelligence Analysis", type="primary", use_container_width=True, key="run_analysis"):
        with st.spinner("Running AI Decision Engine v2.0..."):
            
            input_data = {
                "crops": selected_crops,
                "temperature": temperature,
                "humidity": humidity,
                "soil_moisture": soil_moisture,
                "rainfall": rainfall,
                "market_prices": market_prices,
                "input_costs": input_costs,
                "weights": weights,
                "impact_factor": impact_factor,
                "scenario_multiplier": scenario_multiplier
            }
            
            env_conditions = {"temperature": temperature, "humidity": humidity, "soil_moisture": soil_moisture}
            disease_df = calculate_batch_disease_risk(env_conditions, selected_crops)
            
            result = decision_engine_api(input_data)
            
            best_crop = result["best_crop"]
            best_score = result["best_score"]
            best_confidence = result["best_confidence"]
            stability_scores = result["stability_scores"]
            disease_risks = result["disease_risks"]
            profits = result["profits"]
            normalized_profits = result["normalized_profits"]
            final_scores = result["final_scores"]
            ranked_crops = result["ranking"]
            confidence_scores = result["confidence_scores"]
            all_crops_data = result["all_data"]
            ranking_df = result["ranking_df"]
            
            climate_resilience = {}
            for crop in selected_crops:
                all_data_crop = result["all_data"].get(crop, {})
                robustness = all_data_crop.get("robustness", 0)
                worst_case = all_data_crop.get("worst_case", 0)
                stability = stability_scores.get(crop, 0)
                climate_resilience[crop] = {
                    "stability": stability,
                    "robustness": robustness,
                    "worst_case": worst_case,
                    "scenario_probs": {"normal": worst_case, "drought": worst_case * 0.8, 
                                     "heatwave": worst_case * 0.7, "excess_rain": worst_case * 0.9}
                }
            
            sensor_reliability = 0.5
            sensor_source = "Manual"
            if sensor_data:
                sensor_status = get_sensor_status(sensor_data)
                sensor_reliability = calculate_sensor_reliability_score(sensor_status)
                sensor_source = sensor_data.get("source", "ThingSpeak")
            
            edge_score = 0
            if len(ranked_crops) > 1:
                edge_score = calculate_edge_score(ranked_crops[0][1], ranked_crops[1][1])
            
            all_scores = {crop: final_scores[crop] for crop in selected_crops}
            consistency = calculate_consistency_from_top_scores(all_scores)
            
            intel_metrics = calculate_intelligence_metrics(
                model_probability=best_score,
                sensor_reliability=sensor_reliability,
                climate_stability=stability_scores[best_crop],
                disease_resistance=1 - disease_risks[best_crop],
                consistency=consistency,
                edge_score=edge_score
            )
            
            best_data = all_crops_data[best_crop]
            
            st.markdown("---")
            
            st.markdown(f"""
            <div class="agri-hero" style="background: linear-gradient(135deg, rgba(99,102,241,0.20) 0%, rgba(34,197,94,0.15) 100%); border-color: rgba(99,102,241,0.5);">
                <div style="text-align:center; flex:1;">
                    <div style="font-size:0.7rem; color:var(--text-muted); text-transform:uppercase; letter-spacing:0.15em; margin-bottom:10px;">
                        🏆 Recommended Crop
                    </div>
                    <div style="font-size:3.5rem; font-weight:900; background: linear-gradient(135deg, #a5b4fc, #22c55e); -webkit-background-clip: text; color: transparent; margin-bottom:15px;">
                        🌾 {best_crop.upper()}
                    </div>
                    <div style="display:inline-flex; gap:20px; background:rgba(0,0,0,0.3); padding:12px 28px; border-radius:50px;">
                        <div>
                            <div style="font-size:0.65rem; color:var(--text-muted);">Final Score</div>
                            <div style="font-size:1.8rem; font-weight:700; color:var(--accent);">{best_score:.1%}</div>
                        </div>
                        <div style="width:1px; background:var(--border);"></div>
                        <div>
                            <div style="font-size:0.65rem; color:var(--text-muted);">Intelligence</div>
                            <div style="font-size:1.8rem; font-weight:700; color:var(--sky);">{intel_metrics['confidence']:.0%}</div>
                        </div>
                    </div>
                </div>
            </div>
            """, unsafe_allow_html=True)
            
            st.markdown("### 📊 Analysis Results")
            
            kpi_cols = st.columns(6)
            
            with kpi_cols[0]:
                st.markdown(f"""
                <div class="kpi-card">
                    <span class="kpi-icon">🛡️</span>
                    <span class="kpi-label">Climate Stability</span>
                    <span class="kpi-value">{intel_metrics['climate_score']:.0%}</span>
                </div>
                """, unsafe_allow_html=True)
            
            with kpi_cols[1]:
                disease_risk_percent = disease_risks[best_crop] * 100
                st.markdown(f"""
                <div class="kpi-card">
                    <span class="kpi-icon">🦠</span>
                    <span class="kpi-label">Disease Risk</span>
                    <span class="kpi-value">{disease_risk_percent:.0f}%</span>
                </div>
                """, unsafe_allow_html=True)
            
            with kpi_cols[2]:
                adj_profit = profits[best_crop]["adjusted_profit"]
                st.markdown(f"""
                <div class="kpi-card">
                    <span class="kpi-icon">💰</span>
                    <span class="kpi-label">Adjusted Profit</span>
                    <span class="kpi-value">₹{adj_profit/1000:.0f}K</span>
                </div>
                """, unsafe_allow_html=True)
            
            with kpi_cols[3]:
                st.markdown(f"""
                <div class="kpi-card">
                    <span class="kpi-icon">🔒</span>
                    <span class="kpi-label">Intelligence</span>
                    <span class="kpi-value">{intel_metrics['confidence']:.0%}</span>
                </div>
                """, unsafe_allow_html=True)
            
            with kpi_cols[4]:
                st.markdown(f"""
                <div class="kpi-card">
                    <span class="kpi-icon">📊</span>
                    <span class="kpi-label">Consistency</span>
                    <span class="kpi-value">{intel_metrics['consistency']:.0%}</span>
                </div>
                """, unsafe_allow_html=True)
            
            with kpi_cols[5]:
                st.markdown(f"""
                <div class="kpi-card">
                    <span class="kpi-icon">📈</span>
                    <span class="kpi-label">Edge Over 2nd</span>
                    <span class="kpi-value">+{intel_metrics['edge_score']:.1f}%</span>
                </div>
                """, unsafe_allow_html=True)
            
            # Confidence breakdown
            with st.expander("🔍 Intelligence Metrics Breakdown"):
                model_contrib = intel_metrics['model_contribution']
                sensor_contrib = intel_metrics['sensor_contribution']
                climate_contrib = intel_metrics['climate_contribution']
                disease_contrib = intel_metrics['disease_contribution']
                
                st.markdown(f"""
                **v2.0 Intelligence Formula:**  
                (Model × 0.40) + (Sensor × 0.20) + (Climate × 0.25) + (Disease × 0.15)
                
                | Factor | Value | Weight | Contribution | Description |
                |--------|-------|--------|--------------|-------------|
                | Model Score | {intel_metrics['model_score']:.1%} | 0.40 | {model_contrib:.1%} | ML recommendation confidence |
                | Sensor Reliability | {intel_metrics['sensor_score']:.0%} | 0.20 | {sensor_contrib:.1%} | {sensor_source} data quality |
                | Climate Stability | {intel_metrics['climate_score']:.1%} | 0.25 | {climate_contrib:.1%} | Environmental consistency |
                | Disease Resistance | {intel_metrics['disease_score']:.0%} | 0.15 | {disease_contrib:.1%} | Health & resilience |
                | **Total Intelligence** | - | - | **{intel_metrics['confidence']:.1%}** | Decision confidence level |
                """)
                
                st.markdown(f"""
                **Additional Metrics:**
                - **Consistency Score**: {intel_metrics['consistency']:.1%} (score variance across top crops)
                - **Edge Over 2nd**: {intel_metrics['edge_score']:.1%} (advantage vs runner-up)
                """)
            
            # ============ FULL RANKING TABLE ============
            st.markdown("### 📋 Complete Ranking Transparency")
            st.dataframe(ranking_df, width='stretch', hide_index=True)
            
            # ============ DISEASE ALERTS ============
            st.markdown("### 🦠 Disease Risk Analysis")
            
            alerts = get_disease_alerts(disease_df)
            
            alert_cols = st.columns(3)
            for i, alert in enumerate(alerts[:6]):
                with alert_cols[i % 3]:
                    if alert["type"] == "danger":
                        st.error(alert["message"])
                    elif alert["type"] == "warning":
                        st.warning(alert["message"])
                    else:
                        st.success(alert["message"])
            
            # ============ COMPARISON TABS ============
            st.markdown("### 📊 Detailed Analysis")
            
            tab_comp1, tab_comp2, tab_comp3, tab_comp4 = st.tabs([
                "🌡️ Climate", "🦠 Disease", "💰 Profit", "🏆 Scores"
            ])
            
            with tab_comp1:
                climate_data = []
                for crop in selected_crops:
                    res = climate_resilience[crop]
                    climate_data.append({
                        "Crop": crop,
                        "Stability": f"{res['stability']:.1%}",
                        "Robustness": f"{res['robustness']:.1%}",
                        "Worst-Case": f"{res['worst_case']:.1%}",
                        "Best Scenario": max(res["scenario_probs"].items(), key=lambda x: x[1])[0].replace("_", " ").title()
                    })
                st.dataframe(pd.DataFrame(climate_data), width='stretch', hide_index=True)
            
            with tab_comp2:
                disease_data = []
                for _, row in disease_df.iterrows():
                    risk_color = "🟢" if row["risk_level"] == "low" else ("🟡" if row["risk_level"] == "medium" else "🔴")
                    disease_data.append({
                        "Crop": row["crop"].title(),
                        "Risk %": f"{row['disease_risk_percent']:.1f}%",
                        "Level": f"{risk_color} {row['risk_level'].title()}",
                        "Disease Weight": f"{DISEASE_WEIGHTS.get(row['crop'].title(), 0.5):.1f}",
                        "Primary Disease": row.get("dominant_disease", "N/A").replace("_", " ").title() if pd.notna(row.get("dominant_disease")) else "N/A"
                    })
                st.dataframe(pd.DataFrame(disease_data), width='stretch', hide_index=True)
                
                primary_crop = ranked_crops[0][0]
                dominant_disease = disease_df[disease_df["crop"] == primary_crop]["dominant_disease"].values[0] if len(disease_df[disease_df["crop"] == primary_crop]) > 0 else None
                if dominant_disease:
                    recommendations = get_prevention_recommendations(primary_crop, dominant_disease)
                    with st.expander("🛡️ Disease Prevention Tips"):
                        for rec in recommendations:
                            st.markdown(f"- {rec}")
            
            with tab_comp3:
                profit_data = []
                for crop in selected_crops:
                    p = profits[crop]
                    profit_data.append({
                        "Crop": crop,
                        "Market Price": f"₹{market_prices[crop]:,}",
                        "Input Cost": f"₹{input_costs[crop]:,}",
                        "Base Profit": f"₹{p['base_profit']:,.0f}",
                        "Adj Profit": f"₹{p['adjusted_profit']:,.0f}",
                        "Risk Reduction": f"{p['disease_adjustment']:.1%}"
                    })
                st.dataframe(pd.DataFrame(profit_data), width='stretch', hide_index=True)
            
            with tab_comp4:
                score_data = []
                for crop in selected_crops:
                    score_data.append({
                        "Crop": crop,
                        "Climate Score": f"{weights['stability']:.2f} × {stability_scores[crop]:.2f}",
                        "Profit Score": f"{weights['profit']:.2f} × {normalized_profits.get(crop, 0):.2f}",
                        "Disease Score": f"{weights['disease']:.2f} × {(1-disease_risks[crop]*DISEASE_WEIGHTS.get(crop,0.5)):.2f}",
                        "Final": f"{final_scores[crop]:.1%}"
                    })
                st.dataframe(pd.DataFrame(score_data), width='stretch', hide_index=True)
            
            # ============ VISUAL ANALYTICS ============
            st.markdown("### 📈 Visual Analytics Dashboard")
            
            chart_cols = st.columns(2)
            
            with chart_cols[0]:
                fig_stability = go.Figure()
                sorted_by_stability = sorted(stability_scores.items(), key=lambda x: x[1], reverse=True)
                fig_stability.add_trace(go.Bar(
                    x=[s[0] for s in sorted_by_stability],
                    y=[s[1] for s in sorted_by_stability],
                    marker_color='#6366F1',
                    text=[f"{s[1]:.1%}" for s in sorted_by_stability],
                    textposition='outside'
                ))
                fig_stability.update_layout(
                    title="🛡️ Climate Stability Score",
                    **make_plotly_dark(),
                    height=350,
                    yaxis_range=[0, 1.1]
                )
                fig_stability = apply_dark_axes(fig_stability)
                st.plotly_chart(fig_stability, config={'displayModeBar': False, 'responsive': True})
            
            with chart_cols[1]:
                fig_disease = go.Figure()
                sorted_by_disease = sorted(disease_risks.items(), key=lambda x: x[1], reverse=False)
                colors = ['#22C55E' if d < 0.3 else ('#F59E0B' if d < 0.6 else '#EF4444') for _, d in sorted_by_disease]
                fig_disease.add_trace(go.Bar(
                    x=[s[0] for s in sorted_by_disease],
                    y=[s[1] * 100 for s in sorted_by_disease],
                    marker_color=colors,
                    text=[f"{s[1]*100:.0f}%" for s in sorted_by_disease],
                    textposition='outside'
                ))
                fig_disease.update_layout(
                    title="🦠 Disease Risk (%)",
                    **make_plotly_dark(),
                    height=350,
                    yaxis_range=[0, 100]
                )
                fig_disease = apply_dark_axes(fig_disease)
                st.plotly_chart(fig_disease, config={'displayModeBar': False, 'responsive': True})
            
            chart_cols2 = st.columns(2)
            
            with chart_cols2[0]:
                fig_profit = go.Figure()
                sorted_by_profit = sorted({c: profits[c]["adjusted_profit"] for c in selected_crops}.items(), key=lambda x: x[1], reverse=True)
                fig_profit.add_trace(go.Bar(
                    x=[s[0] for s in sorted_by_profit],
                    y=[s[1] for s in sorted_by_profit],
                    marker_color='#22C55E',
                    text=[f"₹{s[1]/1000:.0f}K" for s in sorted_by_profit],
                    textposition='outside'
                ))
                fig_profit.update_layout(
                    title="💰 Risk-Adjusted Profit (₹)",
                    **make_plotly_dark(),
                    height=350
                )
                fig_profit = apply_dark_axes(fig_profit)
                st.plotly_chart(fig_profit, config={'displayModeBar': False, 'responsive': True})
            
            with chart_cols2[1]:
                fig_final = go.Figure()
                fig_final.add_trace(go.Bar(
                    x=[s[0] for s in ranked_crops],
                    y=[s[1] for s in ranked_crops],
                    marker_color=['#6366F1' if s[0] == best_crop else '#94A3B8' for s in ranked_crops],
                    text=[f"{s[1]:.1%}" for s in ranked_crops],
                    textposition='outside'
                ))
                fig_final.update_layout(
                    title="🏆 Final Decision Score",
                    **make_plotly_dark(),
                    height=350,
                    yaxis_range=[0, 1.1]
                )
                fig_final = apply_dark_axes(fig_final)
                st.plotly_chart(fig_final, config={'displayModeBar': False, 'responsive': True})
            
            # Risk vs Profit Scatter
            with st.expander("📊 Risk vs Profit Scatter Plot"):
                fig_scatter = go.Figure()
                for crop in selected_crops:
                    fig_scatter.add_trace(go.Scatter(
                        x=[disease_risks[crop] * 100],
                        y=[profits[crop]["adjusted_profit"]],
                        mode='markers+text',
                        name=crop,
                        marker=dict(size=20, opacity=0.8),
                        text=[crop],
                        textposition='top center'
                    ))
                fig_scatter.update_layout(
                    title="🦠 Disease Risk (%) vs 💰 Profit (₹)",
                    **make_plotly_dark(),
                    height=400,
                    xaxis_title="Disease Risk (%)",
                    yaxis_title="Adjusted Profit (₹)"
                )
                fig_scatter = apply_dark_axes(fig_scatter)
                st.plotly_chart(fig_scatter, config={'displayModeBar': False, 'responsive': True})
            
            # Radar Chart
            with st.expander("📡 Multi-Factor Radar Comparison"):
                categories = ['Climate\nStability', 'Economic\nScore', 'Disease\nResistance', 'Final\nScore']
                fig_radar = go.Figure()
                
                palette = ['#6366F1', '#22C55E', '#38BDF8', '#F59E0B', '#EC4899', '#A855F7', '#14B8A6', '#F97316']
                
                for i, crop in enumerate(selected_crops[:5]):
                    values = [
                        stability_scores[crop],
                        normalized_profits.get(crop, 0),
                        1 - disease_risks[crop],
                        final_scores[crop]
                    ]
                    hex_color = palette[i % len(palette)]
                    r, g, b = int(hex_color[1:3], 16), int(hex_color[3:5], 16), int(hex_color[5:7], 16)
                    fig_radar.add_trace(go.Scatterpolar(
                        r=values + [values[0]],
                        theta=categories + [categories[0]],
                        fill='toself',
                        name=crop,
                        line_color=hex_color,
                        fillcolor=f"rgba({r},{g},{b},0.15)",
                        opacity=0.8
                    ))
                
                fig_radar.update_layout(
                    polar=dict(
                        radialaxis=dict(visible=True, range=[0, 1], gridcolor="rgba(255,255,255,0.1)"),
                        bgcolor="rgba(0,0,0,0)",
                        angularaxis=dict(gridcolor="rgba(255,255,255,0.1)")
                    ),
                    paper_bgcolor="rgba(0,0,0,0)",
                    font=dict(color="#94A3B8"),
                    showlegend=True,
                    height=450
                )
                st.plotly_chart(fig_radar, config={'displayModeBar': False, 'responsive': True})
            
            # ============ AI TRADE-OFF EXPLANATION ============
            st.markdown("### 🧠 AI Trade-off Reasoning")
            
            all_crops_data = {
                crop: {
                    "stability": stability_scores[crop],
                    "disease_risk": disease_risks[crop],
                    "normalized_profit": normalized_profits.get(crop, 0),
                    "final_score": final_scores[crop],
                    "adjusted_profit": profits[crop]["adjusted_profit"]
                }
                for crop in selected_crops
            }
            
            tradeoff_result = generate_ai_tradeoff_reasoning(
                best_crop, all_crops_data, intel_metrics, selected_crops
            )
            tradeoff_explanation = tradeoff_result["winner_analysis"]
            
            st.markdown(f"""
            <div class="glass-card" style="border-left: 3px solid var(--accent);">
                <div style="display:flex; align-items:flex-start; gap:12px;">
                    <div style="font-size:2rem;">🤖</div>
                    <div style="flex:1;">
                        <div style="font-size:0.75rem; color:var(--text-muted); text-transform:uppercase; letter-spacing:0.1em; margin-bottom:8px;">
                            Intelligent Reasoning & Trade-off Analysis
                        </div>
                        <div style="color:var(--text-secondary); font-size:0.95rem; line-height:1.7;">
                            {tradeoff_explanation.replace('**', '').replace('-', '•')}
                        </div>
                    </div>
                </div>
            </div>
            """, unsafe_allow_html=True)
            
            # Why NOT others section
            with st.expander("❌ Why NOT Other Crops? (Detailed Rejection Analysis)"):
                for crop in selected_crops:
                    if crop == best_crop:
                        continue
                    data = all_crops_data[crop]
                    best_data = all_crops_data[best_crop]
                    
                    weaknesses = []
                    margin_lost = (best_score - final_scores[crop]) * 100
                    
                    if data['stability'] < best_data['stability'] - 0.05:
                        weaknesses.append(f"lower climate stability ({data['stability']:.0%} vs {best_data['stability']:.0%})")
                    if data['disease_risk'] > best_data['disease_risk'] + 0.1:
                        weaknesses.append(f"higher disease vulnerability ({data['disease_risk']*100:.0f}% vs {best_data['disease_risk']*100:.0f}%)")
                    if data['normalized_profit'] < best_data['normalized_profit'] - 0.1:
                        weaknesses.append(f"lower profit potential")
                    if data['final_score'] < best_data['final_score'] - 0.05:
                        weaknesses.append(f"{margin_lost:.1f}% behind in overall ranking")
                    
                    if weaknesses:
                        st.warning(f"**{crop}**: {'; '.join(weaknesses)}")
                
                st.markdown(f"""
                ---
                **Summary:** {best_crop} leads with **{intel_metrics['confidence']:.0%}** confidence, 
                beating runner-up **{ranked_crops[1][0]}** by **{intel_metrics['edge_score']:.1%}** 
                with **{intel_metrics['consistency']:.0%}** score consistency.
                """)
            
            # Key insights
            with st.expander("💡 Key Insights & Actionable Recommendations"):
                
                best_normal = max(selected_crops, key=lambda c: profits[c]["base_profit"])
                most_stable = max(selected_crops, key=lambda c: stability_scores[c])
                safest = max(selected_crops, key=lambda c: 1 - disease_risks[c])
                
                col_insights = st.columns(4)
                with col_insights[0]:
                    st.markdown(f"""
                    **💰 Highest Base Profit**
                    {best_normal} (₹{profits[best_normal]['base_profit']/1000:.0f}K/ha)
                    """)
                with col_insights[1]:
                    st.markdown(f"""
                    **🛡️ Most Climate Stable**
                    {most_stable} ({stability_scores[most_stable]:.0%})
                    """)
                with col_insights[2]:
                    st.markdown(f"""
                    **🦠 Lowest Disease Risk**
                    {safest} ({disease_risks[safest]*100:.0f}%)
                    """)
                with col_insights[3]:
                    st.markdown(f"""
                    **📡 Data Source**
                    {sensor_source} ({intel_metrics['sensor_score']:.0%} reliability)
                    """)
                
                st.markdown("---")
                st.markdown("**📋 Actionable Recommendations:**")
                
                if best_crop != best_normal:
                    st.info(f"💡 **{best_normal}** offers higher base profit but **{best_crop}** is safer with better risk-adjusted returns.")
                
                high_disease_crops = [c for c in selected_crops if disease_risks[c] > 0.6]
                if high_disease_crops:
                    st.warning(f"⚠️ Avoid: {', '.join(high_disease_crops)} — High disease risk. Consider preventive measures if planting.")
                
                roi = (profits[best_crop]["adjusted_profit"] / input_costs[best_crop]) * 100
                st.success(f"✅ **Recommendation:** Plant {best_crop} for optimal risk-adjusted returns. Expected ROI: {roi:.1f}%")
                
                st.markdown(f"""
                ---
                **v2.0 Intelligence Summary:** {intel_metrics['confidence']:.0%} confidence with {intel_metrics['consistency']:.0%} consistency. 
                Edge over runner-up: **{intel_metrics['edge_score']:.1%}**
                """)
            
            # What-If Analysis
            if show_whatif:
                with st.expander("🔮 What-If Scenario Analysis"):
                    st.markdown("**Expected performance under different climate scenarios:**")
                    
                    whatif_scenarios = []
                    for scenario_name in ["normal", "drought", "heatwave", "excess_rain"]:
                        scenario_params = CLIMATE_SCENARIOS[scenario_name]
                        scenario_changes = scenario_params.get("changes", {})
                        
                        temp_mod = temperature + scenario_changes.get("temperature", 0)
                        hum_mod = humidity + scenario_changes.get("humidity", 0) * 100
                        moist_mod = soil_moisture + scenario_changes.get("soil_moisture", 0) * 100
                        
                        temp_resilience = calculate_climate_resilience(
                            temp_mod, hum_mod, moist_mod, rainfall, [best_crop], scenario_multiplier=1.5
                        )
                        
                        stability_factor = temp_resilience[best_crop]["stability"] / max(stability_scores[best_crop], 0.01)
                        scenario_profit = profits[best_crop]["adjusted_profit"] * stability_factor
                        
                        whatif_scenarios.append({
                            "Scenario": f"{scenario_params['icon']} {scenario_params['name']}",
                            "Expected Profit": f"₹{scenario_profit/1000:.0f}K",
                            "Stability": f"{temp_resilience[best_crop]['stability']:.0%}",
                            "Risk Level": scenario_params.get("description", "N/A")[:30]
                        })
                    
                    st.dataframe(pd.DataFrame(whatif_scenarios), width='stretch', hide_index=True)
            
            # ============ SAVE DECISION HISTORY ============
            try:
                DECISION_HISTORY_FILE = "decision_history.xlsx"
                history_cols = ["timestamp", "username", "temperature", "humidity", "soil_moisture", "rainfall",
                               "crops", "best_crop", "best_score", "confidence", "consistency", "edge_score",
                               "sensor_source", "climate_weight", "profit_weight", "disease_weight"]
                if not os.path.exists(DECISION_HISTORY_FILE):
                    pd.DataFrame(columns=history_cols).to_excel(DECISION_HISTORY_FILE, index=False)
                
                history_df = pd.read_excel(DECISION_HISTORY_FILE)
                new_entry = pd.DataFrame([{
                    "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    "username": st.session_state.username,
                    "temperature": temperature,
                    "humidity": humidity,
                    "soil_moisture": soil_moisture,
                    "rainfall": rainfall,
                    "crops": ", ".join(selected_crops),
                    "best_crop": best_crop,
                    "best_score": best_score,
                    "confidence": intel_metrics['confidence'],
                    "consistency": intel_metrics['consistency'],
                    "edge_score": intel_metrics['edge_score'],
                    "sensor_source": sensor_source,
                    "climate_weight": climate_weight,
                    "profit_weight": profit_weight,
                    "disease_weight": disease_weight
                }])
                history_df = pd.concat([history_df, new_entry], ignore_index=True)
                history_df.to_excel(DECISION_HISTORY_FILE, index=False)
            except Exception as e:
                pass
            
            log_activity(st.session_state.username, "DECISION_INTELLIGENCE", "Agri Decision Intelligence", 
                        f"Analyzed {len(selected_crops)} crops, recommended {best_crop} (score: {best_score:.1%})")
    
    # Sidebar info
    with st.sidebar:
        st.markdown("""
        <div class="glass-card" style="margin-top:16px;">
            <h4 style="color:var(--text-primary);margin:0 0 12px;">🧠 PD-CARE Engine™</h4>
            <p style="color:var(--text-secondary);font-size:0.82rem;line-height:1.6;margin:0;">
                <strong>Precision Decision for Agricultural Crop Analysis and Recommendations</strong><br><br>
                <strong>How it works:</strong><br>
                1. Climate resilience scoring<br>
                2. Disease risk modeling<br>
                3. Profit optimization<br>
                4. Multi-factor ranking<br><br>
                <strong>Formula:</strong><br>
                Final = W1×Stability + W2×Profit + W3×Health
            </p>
        </div>
        """, unsafe_allow_html=True)
        
        with st.expander("📜 Decision History"):
            try:
                if os.path.exists("decision_history.xlsx"):
                    hist_df = pd.read_excel("decision_history.xlsx")
                    user_history = hist_df[hist_df["username"] == st.session_state.username].tail(5)
                    if not user_history.empty:
                        for _, row in user_history.iterrows():
                            st.markdown(f"""
                            **{row['best_crop']}** ({row['timestamp'][:10]})<br>
                            <span style="color:var(--text-muted);font-size:0.75rem;">Score: {row['best_score']:.1%}</span>
                            """)
                            st.markdown("---")
                    else:
                        st.info("No history yet")
                else:
                    st.info("No history saved")
            except:
                st.info("No history available")

# ============================================================
# 19. FOOTER
# ============================================================

st.markdown("---")
st.markdown(f"""
<footer class="agri-footer">
  {tr('AgriSmart_Footer')} &nbsp;·&nbsp;
  <span>User: {st.session_state.username}</span> &nbsp;·&nbsp;
  <span>© 2025 AgriSmart v3.0 — Powered by AgriSmart Fusion™</span>
</footer>
""", unsafe_allow_html=True)

# Log page view
log_activity(st.session_state.username, "PAGE_VIEW", page, f"Viewed {page}")
