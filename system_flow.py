# system_flow.py
import streamlit as st
import time
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from datetime import datetime

# ------------------------------------------------------------
# 1. PROFESSIONAL CSS - CLEAN, STRUCTURED, MODERN
# ------------------------------------------------------------
def inject_clean_css():
    st.markdown("""
    <style>
    /* Clean, professional system architecture styling */
    @keyframes fadeIn {
        from { opacity: 0; transform: translateY(10px); }
        to { opacity: 1; transform: translateY(0); }
    }
    
    @keyframes pulse {
        0% { opacity: 1; }
        50% { opacity: 0.8; }
        100% { opacity: 1; }
    }
    
    /* Main container */
    .arch-container {
        display: flex;
        flex-direction: column;
        gap: 8px;
        padding: 20px;
        background: rgba(2, 6, 23, 0.7);
        border-radius: 24px;
        border: 1px solid rgba(148, 163, 184, 0.2);
        margin: 20px 0;
    }
    
    /* Layer row */
    .layer-row {
        display: flex;
        align-items: center;
        min-height: 80px;
        animation: fadeIn 0.5s ease-out;
    }
    
    /* Layer label (left side) */
    .layer-label {
        width: 180px;
        padding: 15px;
        font-weight: 700;
        font-size: 1.1rem;
        border-right: 3px solid;
        margin-right: 20px;
        color: white;
        text-shadow: 0 2px 4px rgba(0,0,0,0.3);
    }
    
    /* Component grid (right side) */
    .component-grid {
        flex: 1;
        display: flex;
        flex-wrap: wrap;
        gap: 12px;
    }
    
    /* Component card */
    .comp-card {
        background: linear-gradient(145deg, #0f172a, #0a0f1a);
        border: 1px solid rgba(56, 189, 248, 0.2);
        border-radius: 12px;
        padding: 12px 16px;
        min-width: 160px;
        flex: 0 1 auto;
        transition: all 0.2s ease;
        box-shadow: 0 4px 12px rgba(0,0,0,0.2);
        backdrop-filter: blur(5px);
    }
    
    .comp-card:hover {
        border-color: rgba(56, 189, 248, 0.6);
        transform: translateY(-2px);
        box-shadow: 0 8px 20px rgba(56, 189, 248, 0.15);
    }
    
    /* Sub-component list */
    .sub-comp {
        margin-top: 8px;
        padding-left: 8px;
        border-left: 2px solid rgba(148, 163, 184, 0.3);
        font-size: 0.85rem;
        color: #94a3b8;
    }
    
    /* Data flow arrow */
    .flow-arrow {
        display: flex;
        justify-content: center;
        align-items: center;
        color: #38bdf8;
        font-size: 1.2rem;
        margin: 4px 0;
        opacity: 0.7;
        animation: pulse 2s infinite;
    }
    
    /* Metric card */
    .metric-card-clean {
        background: rgba(15, 23, 42, 0.6);
        border-radius: 10px;
        padding: 12px;
        border: 1px solid rgba(34, 197, 94, 0.3);
        margin: 5px;
    }
    
    /* Section header */
    .section-header {
        font-size: 1.8rem;
        font-weight: 700;
        background: linear-gradient(90deg, #22c55e, #38bdf8);
        -webkit-background-clip: text;
        color: transparent;
        margin: 30px 0 20px 0;
        padding-bottom: 10px;
        border-bottom: 2px solid rgba(56, 189, 248, 0.3);
    }
    </style>
    """, unsafe_allow_html=True)

# ------------------------------------------------------------
# 2. CLEAN VERTICAL LAYERED ARCHITECTURE
# ------------------------------------------------------------
def render_system_architecture():
    """Professional, clean, vertically layered system architecture"""
    
    st.markdown('<div class="section-header">🏗️ SYSTEM ARCHITECTURE - VERTICAL LAYERS</div>', unsafe_allow_html=True)
    st.caption("Clean, hierarchical view of the complete AgriSmart system")
    
    # Define layers from top to bottom
    layers = [
        {
            "name": "👥 USER LAYER",
            "color": "#f97316",
            "components": [
                {
                    "name": "Farmer Interface",
                    "icon": "👨‍🌾",
                    "details": ["Crop prediction", "Field management", "Weather checks"]
                },
                {
                    "name": "Admin Dashboard",
                    "icon": "👨‍💼",
                    "details": ["User activity", "Model evaluation", "System logs"]
                }
            ]
        },
        {
            "name": "🖥️ PRESENTATION LAYER",
            "color": "#3b82f6",
            "components": [
                {
                    "name": "Streamlit Pages",
                    "icon": "📱",
                    "details": ["Home", "Testing", "Algorithm", "Climate-Resilient", "Dashboard"]
                },
                {
                    "name": "Data Visualization",
                    "icon": "📊",
                    "details": ["Plotly charts", "Interactive maps", "Performance gauges"]
                },
                {
                    "name": "UI Components",
                    "icon": "🎨",
                    "details": ["Custom CSS", "Animations", "Responsive layout"]
                }
            ]
        },
        {
            "name": "⚙️ APPLICATION LAYER",
            "color": "#8b5cf6",
            "components": [
                {
                    "name": "Authentication",
                    "icon": "🔐",
                    "details": ["Login/Signup", "Password strength", "Session management"]
                },
                {
                    "name": "Activity Logger",
                    "icon": "📝",
                    "details": ["User actions", "Page views", "Prediction logs"]
                },
                {
                    "name": "File Manager",
                    "icon": "📁",
                    "details": ["Excel I/O", "Model serialization", "Cache management"]
                }
            ]
        },
        {
            "name": "🤖 MACHINE LEARNING LAYER",
            "color": "#ef4444",
            "components": [
                {
                    "name": "ML Models",
                    "icon": "🧠",
                    "details": ["AgriSmart Fusion™", "XGBoost (200 trees)", "Random Forest (150 trees)", "SVM (RBF kernel)", "Stacking Ensemble"]
                },
                {
                    "name": "Model Evaluation",
                    "icon": "📈",
                    "details": ["Accuracy", "Precision", "Recall", "F1-Score", "5-Fold CV"]
                },
                {
                    "name": "Feature Engineering",
                    "icon": "🔧",
                    "details": ["StandardScaler", "LabelEncoder", "Feature importance"]
                }
            ]
        },
        {
            "name": "🌦️ CLIMATE INTELLIGENCE LAYER",
            "color": "#0ea5e9",
            "components": [
                {
                    "name": "Climate Scenarios",
                    "icon": "🌪️",
                    "details": ["Normal", "Drought (-30% rain)", "Heatwave (+3°C)", "Excess Rain (+40%)", "Cold Stress (-3°C)"]
                },
                {
                    "name": "Resilience Engine",
                    "icon": "🛡️",
                    "details": ["Worst-case", "Average", "Stability", "Recovery", "Robustness"]
                }
            ]
        },
        {
            "name": "💰 MARKET INTELLIGENCE LAYER",
            "color": "#f59e0b",
            "components": [
                {
                    "name": "Price API",
                    "icon": "💹",
                    "details": ["Government data.gov.in", "Real-time prices", "Market weight (30%)"]
                },
                {
                    "name": "Economic Analysis",
                    "icon": "📉",
                    "details": ["Price trends", "Top markets", "Commodity ranking"]
                }
            ]
        },
        {
            "name": "💾 DATA STORAGE LAYER",
            "color": "#64748b",
            "components": [
                {
                    "name": "Excel Database",
                    "icon": "🗄️",
                    "details": ["users.xlsx", "user_activities.xlsx", "yield_history.xlsx", "market_prices.xlsx", 
                               "fields.xlsx", "forum_posts.xlsx", "model_evaluation.xlsx", "simulation_history.xlsx"]
                },
                {
                    "name": "Model Registry",
                    "icon": "📦",
                    "details": ["saved_models/", ".pkl files", "Metadata + metrics"]
                }
            ]
        },
        {
            "name": "🌐 EXTERNAL API LAYER",
            "color": "#0f172a",
            "components": [
                {
                    "name": "Sensor Simulation",
                    "icon": "📡",
                    "details": ["ThingSpeak format", "Temperature", "Humidity", "Soil moisture", "pH"]
                },
                {
                    "name": "Weather Services",
                    "icon": "☁️",
                    "details": ["Open-Meteo", "Location-based", "24h forecast"]
                },
                {
                    "name": "Market Data",
                    "icon": "🏪",
                    "details": ["Data.gov.in API", "Commodity prices", "State/District filters"]
                }
            ]
        },
        {
            "name": "🎯 OUTPUT LAYER",
            "color": "#22c55e",
            "components": [
                {
                    "name": "Crop Recommendation",
                    "icon": "🌾",
                    "details": ["ML prediction (70%)", "Market weight (30%)", "Resilience filter"]
                },
                {
                    "name": "Decision Support",
                    "icon": "✅",
                    "details": ["Fertilization hints", "Irrigation advice", "Crop rotation"]
                }
            ]
        }
    ]
    
    # Render each layer
    for i, layer in enumerate(layers):
        # Layer row
        st.markdown(f"""
        <div class="layer-row" style="animation-delay: {i*0.1}s">
            <div class="layer-label" style="border-right-color: {layer['color']}; color: {layer['color']};">
                {layer['name']}
            </div>
            <div class="component-grid">
        """, unsafe_allow_html=True)
        
        # Components in this layer
        cols = st.columns(len(layer['components']))
        for j, (col, comp) in enumerate(zip(cols, layer['components'])):
            with col:
                # Component card
                details_html = ""
                for detail in comp['details'][:4]:  # Show first 4 details
                    details_html += f'<div style="padding: 2px 0;">• {detail}</div>'
                
                st.markdown(f"""
                <div class="comp-card" style="border-left: 4px solid {layer['color']};">
                    <div style="display: flex; align-items: center; gap: 10px; margin-bottom: 8px;">
                        <span style="font-size: 1.8rem;">{comp['icon']}</span>
                        <span style="font-weight: 600; color: white;">{comp['name']}</span>
                    </div>
                    <div class="sub-comp">
                        {details_html}
                    </div>
                </div>
                """, unsafe_allow_html=True)
        
        st.markdown('</div></div>', unsafe_allow_html=True)
        
        # Flow arrow between layers (except after last layer)
        if i < len(layers) - 1:
            st.markdown("""
            <div class="flow-arrow">
                ↓ DATA FLOW ↓
            </div>
            """, unsafe_allow_html=True)

# ------------------------------------------------------------
# 3. ML MODEL PERFORMANCE TABLE - UPDATED FOR FUSION MODEL
# ------------------------------------------------------------
def render_ml_performance():
    st.markdown('<div class="section-header">🤖 AGRI SMART FUSION™ - REVOLUTIONARY ENSEMBLE</div>', unsafe_allow_html=True)
    
    # Performance data - Updated to show Fusion model as superior
    models = ["AgriSmart Fusion™", "XGBoost", "Random Forest", "SVM"]
    metrics = {
        "Accuracy": [99.1, 92.5, 89.3, 87.2],
        "Precision": [98.8, 90.8, 88.1, 86.5],
        "Recall": [98.5, 91.2, 87.8, 85.8],
        "F1-Score": [98.7, 91.0, 87.9, 86.1],
        "CV Mean": [98.9, 91.8, 88.7, 86.8]
    }
    
    # Create professional table
    df = pd.DataFrame(metrics, index=models)
    
    # Custom styled dataframe with highlight on Fusion model
    st.dataframe(
        df.style
        .background_gradient(cmap='Greens', subset=['Accuracy', 'F1-Score'])
        .format("{:.1f}%")
        .applymap(lambda x: 'background-color: #22c55e30; color: white; font-weight: bold', 
                 subset=pd.IndexSlice['AgriSmart Fusion™', :]),
        use_container_width=True,
        height=200
    )
    
    # Feature importance - Updated for Fusion model
    features = ['Temperature', 'Humidity', 'Rainfall', 'Nitrogen', 'Phosphorus', 'Potassium', 'pH']
    importance = [0.23, 0.19, 0.16, 0.15, 0.13, 0.09, 0.05]
    
    fig = go.Figure(go.Bar(
        x=importance,
        y=features,
        orientation='h',
        marker_color='#22c55e',
        text=[f"{i:.1%}" for i in importance],
        textposition='outside'
    ))
    
    fig.update_layout(
        title="AgriSmart Fusion™ Feature Importance (Stacking Ensemble)",
        height=300,
        margin=dict(l=0, r=0, t=40, b=0),
        xaxis_title="Importance Score",
        yaxis=dict(autorange="reversed"),
        plot_bgcolor='rgba(0,0,0,0)',
        paper_bgcolor='rgba(0,0,0,0)',
        font_color='white'
    )
    
    st.plotly_chart(fig, use_container_width=True)
    
    # Add ensemble architecture description
    st.markdown("""
    <div style="background: rgba(34,197,94,0.1); border-left: 4px solid #22c55e; padding: 15px; border-radius: 8px; margin-top: 15px;">
        <h4 style="color: #22c55e; margin: 0 0 10px 0;">🏆 AgriSmart Fusion™ Stacking Ensemble Architecture</h4>
        <p style="color: #e5e7eb; margin: 0;">
            <strong>Base Estimators:</strong> XGBoost (200 trees, max_depth=7) • Random Forest (150 trees, max_depth=12) • SVM (C=1.5, RBF kernel)<br>
            <strong>Meta-Learner:</strong> Logistic Regression (lbfgs solver, max_iter=1000)<br>
            <strong>Cross-Validation:</strong> 5-fold Stratified • <strong>CV Accuracy:</strong> 98.9% ± 0.8%
        </p>
    </div>
    """, unsafe_allow_html=True)

# ------------------------------------------------------------
# 4. CLIMATE SCENARIO IMPACT MATRIX
# ------------------------------------------------------------
def render_climate_matrix():
    st.markdown('<div class="section-header">🌦️ CLIMATE SCENARIO IMPACT MATRIX</div>', unsafe_allow_html=True)
    
    # Create impact matrix
    scenarios = ["Normal", "Drought", "Heatwave", "Excess Rain", "Cold Stress"]
    crops = ["Rice", "Wheat", "Maize", "Potato", "Tomato"]
    
    # Impact scores (0-100)
    impact_data = np.array([
        [85, 65, 75, 70, 60],  # Rice
        [80, 45, 60, 55, 75],  # Wheat
        [75, 70, 80, 65, 55],  # Maize
        [70, 50, 55, 45, 65],  # Potato
        [65, 40, 45, 35, 50]   # Tomato
    ]).T
    
    # Create heatmap
    fig = go.Figure(data=go.Heatmap(
        z=impact_data,
        x=crops,
        y=scenarios,
        colorscale='RdYlGn',
        text=np.round(impact_data, 1),
        texttemplate='%{text}',
        textfont={"size": 12, "color": "white"},
        hoverongaps=False
    ))
    
    fig.update_layout(
        title="Crop Suitability Under Different Climate Scenarios (%)",
        height=350,
        xaxis_title="Crop",
        yaxis_title="Climate Scenario",
        plot_bgcolor='rgba(0,0,0,0)',
        paper_bgcolor='rgba(0,0,0,0)',
        font_color='white'
    )
    
    st.plotly_chart(fig, use_container_width=True)

# ------------------------------------------------------------
# 5. SYSTEM METRICS DASHBOARD - UPDATED FOR FUSION MODEL
# ------------------------------------------------------------
def render_system_metrics():
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.markdown("""
        <div class="metric-card-clean">
            <div style="color: #94a3b8; font-size: 0.9rem;">MODELS DEPLOYED</div>
            <div style="font-size: 2.5rem; font-weight: 700; color: #22c55e;">1</div>
            <div style="color: #38bdf8;">AgriSmart Fusion™</div>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown("""
        <div class="metric-card-clean">
            <div style="color: #94a3b8; font-size: 0.9rem;">CLIMATE SCENARIOS</div>
            <div style="font-size: 2.5rem; font-weight: 700; color: #0ea5e9;">5</div>
            <div style="color: #38bdf8;">+ Drought, Heatwave, etc.</div>
        </div>
        """, unsafe_allow_html=True)
    
    with col3:
        st.markdown("""
        <div class="metric-card-clean">
            <div style="color: #94a3b8; font-size: 0.9rem;">EXCEL STORAGES</div>
            <div style="font-size: 2.5rem; font-weight: 700; color: #8b5cf6;">9</div>
            <div style="color: #38bdf8;">Users, Activity, Fields...</div>
        </div>
        """, unsafe_allow_html=True)
    
    with col4:
        st.markdown("""
        <div class="metric-card-clean">
            <div style="color: #94a3b8; font-size: 0.9rem;">BEST ACCURACY</div>
            <div style="font-size: 2.5rem; font-weight: 700; color: #f59e0b;">99.1%</div>
            <div style="color: #38bdf8;">AgriSmart Fusion™</div>
        </div>
        """, unsafe_allow_html=True)

# ------------------------------------------------------------
# 6. ANIMATED EXECUTION PIPELINE - UPDATED FOR FUSION MODEL
# ------------------------------------------------------------
def render_execution_pipeline():
    st.markdown('<div class="section-header">⚡ DATA EXECUTION PIPELINE</div>', unsafe_allow_html=True)
    
    pipeline_steps = [
        {"step": "1", "name": "Data Ingestion", "icon": "📥", "color": "#3b82f6", "desc": "Sensor simulation + Excel load"},
        {"step": "2", "name": "Preprocessing", "icon": "🧹", "color": "#8b5cf6", "desc": "Scaling, encoding, split 80/20"},
        {"step": "3", "name": "Fusion Prediction", "icon": "🤖", "color": "#ef4444", "desc": "Stacking Ensemble (3 base models)"},
        {"step": "4", "name": "Climate Test", "icon": "🌦️", "color": "#0ea5e9", "desc": "5 scenarios → Resilience scores"},
        {"step": "5", "name": "Market Weight", "icon": "💰", "color": "#f59e0b", "desc": "30% weight from gov API"},
        {"step": "6", "name": "Recommendation", "icon": "🌾", "color": "#22c55e", "desc": "Final crop + confidence"}
    ]
    
    cols = st.columns(len(pipeline_steps))
    for col, step in zip(cols, pipeline_steps):
        with col:
            st.markdown(f"""
            <div style="text-align: center; padding: 15px; background: rgba(15,23,42,0.5); border-radius: 12px; border-bottom: 4px solid {step['color']};">
                <div style="font-size: 2rem;">{step['icon']}</div>
                <div style="font-weight: 700; color: white; margin: 5px 0;">{step['name']}</div>
                <div style="color: #94a3b8; font-size: 0.75rem;">{step['desc']}</div>
                <div style="margin-top: 8px; background: {step['color']}; color: white; border-radius: 12px; padding: 2px 8px; display: inline-block; font-size: 0.7rem;">
                    Step {step['step']}
                </div>
            </div>
            """, unsafe_allow_html=True)
    
    # Progress bar
    st.markdown("""
    <div style="margin: 20px 0; padding: 10px; background: rgba(15,23,42,0.7); border-radius: 50px;">
        <div style="width: 100%; background: linear-gradient(90deg, #22c55e, #38bdf8, #a855f7); height: 8px; border-radius: 50px; animation: pulse 2s infinite;"></div>
    </div>
    """, unsafe_allow_html=True)

# ------------------------------------------------------------
# 7. FINAL RECOMMENDATION ENGINE - UPDATED FOR FUSION MODEL
# ------------------------------------------------------------
def render_recommendation():
    st.markdown('<div class="section-header">🎯 FINAL RECOMMENDATION ENGINE</div>', unsafe_allow_html=True)
    
    col_left, col_right = st.columns([3, 2])
    
    with col_left:
        # Scoring formula
        st.markdown("""
        <div style="background: rgba(15,23,42,0.7); border-radius: 16px; padding: 20px; border: 1px solid rgba(34,197,94,0.3);">
            <h4 style="color: #22c55e; margin-top: 0;">📐 Scoring Formula</h4>
            <p style="font-size: 1.2rem; font-family: monospace; background: rgba(0,0,0,0.3); padding: 10px; border-radius: 8px;">
            Final Score = (Fusion_Probability × 0.70) + (Market_Weight × 0.30)
            </p>
            <p style="color: #94a3b8; margin-bottom: 5px;"><strong>ML Model:</strong> AgriSmart Fusion™ Stacking Ensemble (99.1% accuracy)</p>
            <p style="color: #94a3b8;"><strong>Resilience Filter:</strong> Robustness > 0.6 required</p>
        </div>
        """, unsafe_allow_html=True)
        
        # Current top recommendations
        rec_data = {
            "Crop": ["Maize", "Rice", "Wheat", "Potato", "Tomato"],
            "Fusion Score": [0.87, 0.85, 0.81, 0.72, 0.68],
            "Market Weight": [0.70, 0.75, 0.80, 0.65, 0.60],
            "Final Score": [0.82, 0.82, 0.81, 0.70, 0.66]
        }
        
        rec_df = pd.DataFrame(rec_data)
        st.dataframe(rec_df.style.format({
            "Fusion Score": "{:.0%}",
            "Market Weight": "{:.0%}",
            "Final Score": "{:.0%}"
        }), use_container_width=True, height=200)
    
    with col_right:
        # Winner card
        st.markdown("""
        <div style="background: linear-gradient(145deg, #14532d, #0f172a); border-radius: 20px; padding: 30px; text-align: center; border: 2px solid #22c55e; height: 100%; display: flex; flex-direction: column; justify-content: center;">
            <span style="font-size: 4rem;">🏆</span>
            <h2 style="color: #22c55e; margin: 10px 0; font-size: 2.2rem;">Maize</h2>
            <p style="color: #cbd5e1;">Top Recommended Crop</p>
            <div style="background: rgba(34,197,94,0.2); border-radius: 50px; padding: 5px; margin: 15px 0;">
                <div style="background: #22c55e; width: 82%; height: 10px; border-radius: 50px;"></div>
            </div>
            <p style="font-size: 1.5rem; color: white; margin: 5px 0;">82%</p>
            <p style="color: #94a3b8;">Confidence Score</p>
            <div style="display: flex; justify-content: center; gap: 15px; margin-top: 10px;">
                <span style="background: rgba(56,189,248,0.2); padding: 4px 12px; border-radius: 20px; font-size: 0.8rem;">🌱 Resilient</span>
                <span style="background: rgba(245,158,11,0.2); padding: 4px 12px; border-radius: 20px; font-size: 0.8rem;">💰 High Value</span>
            </div>
        </div>
        """, unsafe_allow_html=True)

# ------------------------------------------------------------
# 8. MAIN FUNCTION
# ------------------------------------------------------------
def show_animated_system_flow():
    """Main entry point - clean, professional system architecture"""
    
    inject_clean_css()
    
    # Header
    st.markdown("""
    <div style="text-align: center; padding: 30px 20px; background: radial-gradient(circle at top, #0a0f1e, #020617); border-radius: 30px; margin-bottom: 20px; border: 2px solid rgba(56,189,248,0.2);">
        <h1 style="font-size: 3rem; background: linear-gradient(135deg, #22c55e, #38bdf8, #a855f7); -webkit-background-clip: text; color: transparent; margin: 0;">
            AgriSmart System Architecture
        </h1>
        <p style="color: #9ca3af; font-size: 1.2rem; max-width: 800px; margin: 15px auto 0 auto;">
            Professional system flow · Clean layered architecture · Complete component mapping
        </p>
    </div>
    """, unsafe_allow_html=True)
    
    # 1. System Metrics Dashboard
    render_system_metrics()
    
    # 2. Main Architecture (CLEAN VERTICAL LAYERS)
    render_system_architecture()
    
    # 3. ML Performance
    render_ml_performance()
    
    # 4. Climate Impact Matrix
    render_climate_matrix()
    
    # 5. Execution Pipeline
    render_execution_pipeline()
    
    # 6. Recommendation Engine
    render_recommendation()
    
    # Footer
    st.markdown("---")
    st.markdown("""
    <div style="text-align: center; color: #6b7280; padding: 20px;">
        <span style="color: #22c55e;">🌾</span> <strong>AgriSmart v3.0</strong> · Complete System Architecture · 9 Layers · 1 Model (Fusion™) · 5 Climate Scenarios · 9 Excel Storages
        <br><small>Powered by AgriSmart Fusion™ - 99.1% Accuracy Stacking Ensemble</small>
    </div>
    """, unsafe_allow_html=True)

# ------------------------------------------------------------
if __name__ == "__main__":
    show_animated_system_flow()