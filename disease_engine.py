# disease_engine.py - PD-CARE Disease Risk Engine
import numpy as np
import pandas as pd

DISEASE_THRESHOLDS = {
    "rice": {
        "blast": {"temp_range": (24, 28), "humidity_range": (80, 100), "base_risk": 0.7},
        "bacterial_leaf_blight": {"temp_range": (26, 34), "humidity_range": (70, 100), "base_risk": 0.6},
        "brown_spot": {"temp_range": (28, 32), "humidity_range": (60, 90), "base_risk": 0.5},
    },
    "maize": {
        "stalk_rot": {"temp_range": (25, 35), "humidity_range": (70, 95), "base_risk": 0.65},
        "leaf_blight": {"temp_range": (20, 30), "humidity_range": (60, 85), "base_risk": 0.5},
        "rust": {"temp_range": (15, 25), "humidity_range": (70, 90), "base_risk": 0.55},
    },
    "wheat": {
        "rust": {"temp_range": (15, 25), "humidity_range": (60, 80), "base_risk": 0.6},
        "powdery_mildew": {"temp_range": (15, 22), "humidity_range": (70, 95), "base_risk": 0.55},
        "septoria": {"temp_range": (15, 20), "humidity_range": (70, 90), "base_risk": 0.5},
    },
    "cotton": {
        "boll_rot": {"temp_range": (25, 35), "humidity_range": (75, 100), "base_risk": 0.65},
        "leaf_curl": {"temp_range": (25, 35), "humidity_range": (40, 70), "base_risk": 0.4},
        "wilt": {"temp_range": (28, 38), "humidity_range": (50, 80), "base_risk": 0.5},
    },
    "sugarcane": {
        "red_rot": {"temp_range": (25, 32), "humidity_range": (70, 95), "base_risk": 0.6},
        "wilt": {"temp_range": (30, 40), "humidity_range": (40, 70), "base_risk": 0.45},
        "smut": {"temp_range": (25, 35), "humidity_range": (60, 85), "base_risk": 0.5},
    },
    "potato": {
        "late_blight": {"temp_range": (15, 22), "humidity_range": (80, 100), "base_risk": 0.75},
        "early_blight": {"temp_range": (25, 30), "humidity_range": (60, 85), "base_risk": 0.55},
        "black_leg": {"temp_range": (15, 25), "humidity_range": (70, 90), "base_risk": 0.4},
    },
    "tomato": {
        "late_blight": {"temp_range": (15, 22), "humidity_range": (80, 100), "base_risk": 0.8},
        "bacterial_wilt": {"temp_range": (28, 35), "humidity_range": (70, 95), "base_risk": 0.6},
        "leaf_mold": {"temp_range": (22, 28), "humidity_range": (80, 100), "base_risk": 0.65},
    },
    "chickpea": {
        "fusarium_wilt": {"temp_range": (20, 30), "humidity_range": (50, 80), "base_risk": 0.55},
        "botrytis_gray_mold": {"temp_range": (15, 25), "humidity_range": (75, 95), "base_risk": 0.6},
        "rust": {"temp_range": (20, 28), "humidity_range": (60, 85), "base_risk": 0.45},
    },
    "onion": {
        "purple_blotch": {"temp_range": (20, 28), "humidity_range": (70, 95), "base_risk": 0.6},
        "stemphylium_blight": {"temp_range": (22, 30), "humidity_range": (75, 90), "base_risk": 0.55},
    },
    "garlic": {
        "rust": {"temp_range": (15, 22), "humidity_range": (60, 80), "base_risk": 0.5},
        "purple_blotch": {"temp_range": (20, 28), "humidity_range": (70, 90), "base_risk": 0.55},
    },
    "mustard": {
        "alternaria_blight": {"temp_range": (18, 25), "humidity_range": (70, 90), "base_risk": 0.55},
        "white_rust": {"temp_range": (15, 22), "humidity_range": (75, 95), "base_risk": 0.6},
    },
    "groundnut": {
        "tikka_disease": {"temp_range": (25, 32), "humidity_range": (70, 90), "base_risk": 0.65},
        "leaf_spot": {"temp_range": (22, 30), "humidity_range": (75, 95), "base_risk": 0.6},
    },
    "soybean": {
        "rust": {"temp_range": (20, 28), "humidity_range": (75, 95), "base_risk": 0.7},
        "anthracnose": {"temp_range": (22, 30), "humidity_range": (70, 90), "base_risk": 0.55},
    },
    "pigeonpea": {
        "wilt": {"temp_range": (25, 35), "humidity_range": (50, 80), "base_risk": 0.6},
        "phytophthora": {"temp_range": (22, 30), "humidity_range": (75, 95), "base_risk": 0.55},
    },
    "greengram": {
        "yellow_mosaic": {"temp_range": (25, 32), "humidity_range": (60, 80), "base_risk": 0.55},
        "powdery_mildew": {"temp_range": (20, 28), "humidity_range": (70, 90), "base_risk": 0.5},
    },
    "blackgram": {
        "leaf_curl": {"temp_range": (25, 32), "humidity_range": (50, 75), "base_risk": 0.5},
        "powdery_mildew": {"temp_range": (20, 28), "humidity_range": (70, 90), "base_risk": 0.55},
    },
    "jute": {
        "stem_rot": {"temp_range": (28, 35), "humidity_range": (80, 100), "base_risk": 0.65},
        "black_banded": {"temp_range": (25, 32), "humidity_range": (75, 95), "base_risk": 0.55},
    },
    "tea": {
        "blister_blight": {"temp_range": (18, 25), "humidity_range": (85, 100), "base_risk": 0.7},
        "red_spot": {"temp_range": (22, 28), "humidity_range": (80, 95), "base_risk": 0.55},
    },
    "coffee": {
        "rust": {"temp_range": (20, 26), "humidity_range": (80, 100), "base_risk": 0.75},
        "berry_disease": {"temp_range": (22, 28), "humidity_range": (85, 95), "base_risk": 0.65},
    },
    "bajra": {
        "downy_mildew": {"temp_range": (20, 28), "humidity_range": (70, 95), "base_risk": 0.6},
        "rust": {"temp_range": (22, 30), "humidity_range": (65, 85), "base_risk": 0.5},
    },
    "jowar": {
        "grain_mold": {"temp_range": (22, 30), "humidity_range": (75, 95), "base_risk": 0.6},
        "rust": {"temp_range": (20, 28), "humidity_range": (65, 85), "base_risk": 0.55},
    },
    "ragi": {
        "blast": {"temp_range": (22, 28), "humidity_range": (80, 100), "base_risk": 0.65},
        "brown_spot": {"temp_range": (24, 30), "humidity_range": (70, 90), "base_risk": 0.55},
    },
    "barley": {
        "rust": {"temp_range": (15, 22), "humidity_range": (60, 80), "base_risk": 0.55},
        "powdery_mildew": {"temp_range": (15, 22), "humidity_range": (70, 90), "base_risk": 0.6},
    },
}

CROP_ALIASES = {
    "rice": ["rice", "paddy", "basmati"],
    "maize": ["maize", "corn", "makka"],
    "wheat": ["wheat", "gehu", "graham"],
    "cotton": ["cotton", "kapas"],
    "sugarcane": ["sugarcane", "cane", "ganna"],
    "potato": ["potato", "aloo"],
    "tomato": ["tomato", "tamatar"],
    "chickpea": ["chickpea", "chana", "gram"],
    "onion": ["onion", "pyaj", "kanda"],
    "garlic": ["garlic", "lahsun"],
    "mustard": ["mustard", "sarson", "rai"],
    "groundnut": ["groundnut", "moongfali", "peanut"],
    "soybean": ["soybean", "soy", "soya"],
    "pigeonpea": ["pigeonpea", "arhar", "tur", "toor"],
    "greengram": ["greengram", "mung", "moong"],
    "blackgram": ["blackgram", "urad", "mas"],
    "jute": ["jute", "pat"],
    "tea": ["tea", "chai"],
    "coffee": ["coffee", "café"],
    "bajra": ["bajra", "pearlmillet"],
    "jowar": ["jowar", "sorghum"],
    "ragi": ["ragi", "finger millet", "madua"],
    "barley": ["barley", "jau"],
}


def normalize_crop_name(crop_input):
    """Normalize crop name to standard format"""
    crop_lower = crop_input.lower().strip()
    for standard, aliases in CROP_ALIASES.items():
        if crop_lower in aliases or crop_lower == standard:
            return standard
    return crop_lower


def calculate_disease_risk(temperature, humidity, crop, soil_moisture=None):
    """
    Calculate disease risk for a crop based on environmental conditions
    
    Args:
        temperature: Temperature in Celsius
        humidity: Humidity percentage (0-100)
        crop: Crop name (string)
        soil_moisture: Optional soil moisture percentage
    
    Returns:
        Dictionary with disease risk information
    """
    normalized_crop = normalize_crop_name(crop)
    diseases = DISEASE_THRESHOLDS.get(normalized_crop, {})
    
    if not diseases:
        base_risk = 0.3
        dominant_disease = "unknown"
    else:
        total_risk = 0
        max_risk = 0
        dominant_disease = None
        
        for disease_name, disease_params in diseases.items():
            temp_range = disease_params["temp_range"]
            humidity_range = disease_params["humidity_range"]
            base_risk_disease = disease_params["base_risk"]
            
            temp_optimal = (temp_range[0] + temp_range[1]) / 2
            temp_diff = abs(temperature - temp_optimal)
            temp_factor = max(0, 1 - (temp_diff / (temp_range[1] - temp_range[0] + 1)))
            
            humidity_factor = 0
            if humidity_range[0] <= humidity <= humidity_range[1]:
                humidity_factor = (humidity - humidity_range[0]) / (humidity_range[1] - humidity_range[0] + 1)
            elif humidity > humidity_range[1]:
                humidity_factor = 1.0
            else:
                humidity_factor = max(0, 1 - (humidity_range[0] - humidity) / humidity_range[0])
            
            combined_factor = (temp_factor * 0.4 + humidity_factor * 0.6)
            disease_risk = base_risk_disease * combined_factor
            
            total_risk += disease_risk
            
            if disease_risk > max_risk:
                max_risk = disease_risk
                dominant_disease = disease_name
        
        base_risk = min(1.0, total_risk / max(len(diseases), 1))
    
    if soil_moisture is not None:
        moisture_factor = 1 + (soil_moisture - 50) / 200
        base_risk = min(1.0, base_risk * moisture_factor)
    
    return {
        "crop": crop,
        "normalized_crop": normalized_crop,
        "disease_risk": base_risk,
        "disease_risk_percent": base_risk * 100,
        "risk_level": get_risk_level(base_risk),
        "dominant_disease": dominant_disease,
        "warning": base_risk > 0.6
    }


def get_risk_level(risk_value):
    """Get risk level category"""
    if risk_value < 0.3:
        return "low"
    elif risk_value < 0.6:
        return "medium"
    else:
        return "high"


def calculate_batch_disease_risk(environmental_conditions, crops):
    """
    Calculate disease risk for multiple crops
    
    Args:
        environmental_conditions: dict with temperature, humidity, soil_moisture
        crops: list of crop names
    
    Returns:
        DataFrame with disease risk for each crop
    """
    results = []
    
    for crop in crops:
        risk_info = calculate_disease_risk(
            temperature=environmental_conditions.get("temperature", 25),
            humidity=environmental_conditions.get("humidity", 60),
            crop=crop,
            soil_moisture=environmental_conditions.get("soil_moisture")
        )
        results.append(risk_info)
    
    return pd.DataFrame(results)


def get_disease_alerts(disease_df):
    """
    Generate alerts based on disease risk
    
    Args:
        disease_df: DataFrame from calculate_batch_disease_risk
    
    Returns:
        List of alert messages
    """
    alerts = []
    
    high_risk = disease_df[disease_df["risk_level"] == "high"]
    if not high_risk.empty:
        for _, row in high_risk.iterrows():
            alert_msg = f"🔴 {row['crop'].title()}: High disease risk ({row['disease_risk_percent']:.0f}%)"
            if row.get("dominant_disease"):
                alert_msg += f" - Watch for {row['dominant_disease'].replace('_', ' ')}"
            alerts.append({"type": "danger", "message": alert_msg, "crop": row["crop"]})
    
    medium_risk = disease_df[disease_df["risk_level"] == "medium"]
    if not medium_risk.empty:
        for _, row in medium_risk.iterrows():
            alert_msg = f"🟡 {row['crop'].title()}: Medium disease risk ({row['disease_risk_percent']:.0f}%)"
            alerts.append({"type": "warning", "message": alert_msg, "crop": row["crop"]})
    
    low_risk = disease_df[disease_df["risk_level"] == "low"]
    if not low_risk.empty:
        for _, row in low_risk.iterrows():
            alerts.append({"type": "success", "message": f"🟢 {row['crop'].title()}: Low disease risk ({row['disease_risk_percent']:.0f}%)", "crop": row["crop"]})
    
    return alerts


def get_prevention_recommendations(crop, dominant_disease):
    """Get prevention recommendations for a specific disease"""
    recommendations = {
        "blast": ["Apply fungicide at early infection", "Maintain proper spacing", "Reduce nitrogen application"],
        "bacterial_leaf_blight": ["Use resistant varieties", "Avoid working in wet fields", "Apply copper-based sprays"],
        "brown_spot": ["Seed treatment with fungicide", "Balanced fertilization", "Proper water management"],
        "stalk_rot": ["Avoid excessive irrigation", "Maintain plant spacing", "Apply calcium-based fertilizers"],
        "leaf_blight": ["Remove infected debris", "Crop rotation", "Fungicide application"],
        "rust": ["Early planting", "Resistant varieties", "Apply sulfur-based fungicides"],
        "boll_rot": ["Improve drainage", "Proper plant density", "Apply recommended fungicides"],
        "leaf_curl": ["Control whitefly vectors", "Use resistant varieties", "Remove infected plants"],
        "wilt": ["Soil solarization", "Crop rotation", "Use disease-free seeds"],
        "red_rot": ["Use healthy seed sets", "Avoid waterlogging", "Apply lime to soil"],
        "smut": ["Seed treatment with hot water", "Use resistant varieties", "Remove infected plants"],
        "late_blight": ["Apply preventive fungicides", "Improve air circulation", "Remove infected leaves"],
        "early_blight": ["Crop rotation", "Proper spacing", "Apply fungicides"],
        "black_leg": ["Use disease-free seed potatoes", "Improve drainage", "Avoid overwatering"],
        "bacterial_wilt": ["Soil sterilization", "Crop rotation", "Remove infected plants"],
        "leaf_mold": ["Improve ventilation", "Reduce humidity", "Apply fungicides"],
        "fusarium_wilt": ["Use resistant varieties", "Soil solarization", "Crop rotation"],
        "botrytis_gray_mold": ["Improve air circulation", "Reduce humidity", "Apply fungicides"],
        "septoria": ["Remove infected leaves", "Crop rotation", "Apply fungicides"],
    }
    return recommendations.get(dominant_disease, ["Monitor crop regularly", "Maintain field hygiene", "Consult local agricultural extension"])


def format_disease_report(disease_df):
    """Format disease risk data for display"""
    formatted = disease_df.copy()
    formatted["Risk Level"] = formatted["risk_level"].str.title()
    formatted["Risk %"] = formatted["disease_risk_percent"].round(1)
    
    risk_emoji = {"Low": "🟢", "Medium": "🟡", "High": "🔴"}
    formatted["Status"] = formatted["Risk Level"].map(risk_emoji)
    
    return formatted[["crop", "Status", "Risk %", "Risk Level", "dominant_disease"]].rename(columns={
        "crop": "Crop",
        "dominant_disease": "Primary Disease"
    })
