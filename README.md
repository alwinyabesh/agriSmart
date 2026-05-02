# AgriSmart - Intelligent Crop Decision Support System

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10+-blue?style=for-the-badge&logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/Streamlit-1.28+-red?style=for-the-badge&logo=streamlit&logoColor=white" alt="Streamlit">
  <img src="https://img.shields.io/badge/ML-Accuracy_99.1%-brightgreen?style=for-the-badge" alt="Accuracy">
  <img src="https://img.shields.io/badge/License-MIT-yellow?style=for-the-badge" alt="License">
</p>

<p align="center">
  <strong>A multi-modal crop recommendation system that integrates ML, climate resilience, disease risk assessment, and live market intelligence.</strong>
</p>

---

## Overview

AgriSmart is an AI-powered agricultural decision support platform designed to help farmers make informed crop selection decisions. Unlike traditional tools that consider only one factor, AgriSmart analyzes **soil nutrients, weather patterns, climate scenarios, disease risks, and market prices** simultaneously to provide risk-adjusted crop recommendations.

## Key Features

- **AgriSmart Fusion Model** - Stacking ensemble (XGBoost + Random Forest + SVM) with 99.1% accuracy
- **Climate Scenario Engine** - Simulates 5 weather conditions (Normal, Drought, Heatwave, Excess Rain, Cold Stress)
- **PD-CARE Disease Risk Engine** - Predicts disease vulnerability for 22 crops based on environmental thresholds
- **Market Intelligence** - Real-time price data from Government of India APIs
- **IoT Integration** - ThingSpeak sensor data support (simulated)
- **Weather API** - Open-Meteo integration for location-based forecasts
- **Premium Dark UI** - Streamlit-based interface with glassmorphism design
- **Multi-language** - English and Tamil support
- **Community Forum** - Knowledge sharing platform for farmers

## Tech Stack

| Category | Technologies |
|----------|-------------|
| Language | Python 3.10+ |
| ML Framework | Scikit-learn, XGBoost |
| Web Framework | Streamlit |
| Visualization | Plotly, Folium |
| Data Processing | Pandas, NumPy |
| APIs | Open-Meteo, data.gov.in, ThingSpeak |
| Storage | Excel (OpenPyXL), Joblib |

## System Architecture

```
User Input (Soil + Weather)
    |
    v
Preprocessing (Scaling + Encoding)
    |
    v
AgriSmart Fusion Model (ML Prediction)
    |
    v
Climate Scenario Engine (5 scenarios)
    |
    v
PD-CARE Disease Risk Assessment
    |
    v
Market Intelligence (Price weighting)
    |
    v
Final Recommendation (Score = ML*0.70 + Market*0.30)
```

## Model Performance

| Model | Accuracy | Precision | Recall | F1-Score |
|-------|----------|-----------|--------|----------|
| **AgriSmart Fusion** | **99.1%** | **98.8%** | **98.5%** | **98.7%** |
| XGBoost | 92.5% | 90.8% | 91.2% | 91.0% |
| Random Forest | 89.3% | 88.1% | 87.8% | 87.9% |
| SVM (RBF) | 87.2% | 86.5% | 85.8% | 86.1% |

## Installation

1. Clone the repository:
```bash
git clone https://github.com/alwinyabesh/agriSmart.git
cd agriSmart
```

2. Create a virtual environment:
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

4. Run the application:
```bash
streamlit run app.py
```

## Usage

1. **Login/Sign Up** - Create an account or use demo credentials
2. **Navigate to Testing** - Enter soil parameters (N, P, K, pH) and environmental conditions
3. **Get Recommendations** - View ranked crops with confidence scores
4. **Explore Climate Scenarios** - See how crops perform under different weather conditions
5. **Check Disease Risks** - Review vulnerability assessments for each crop
6. **View Market Prices** - Access real-time commodity prices
7. **Community Learning** - Share knowledge and field experiences

## Dataset

This project uses the [Kaggle Crop Recommendation Dataset](https://www.kaggle.com/datasets/atharvaingle/crop-recommendation-dataset):
- 2,200 samples across 22 crop classes
- Features: Nitrogen, Phosphorus, Potassium, Temperature, Humidity, pH, Rainfall
- Balanced dataset with ~100 samples per crop

## API Integrations

| API | Purpose |
|-----|---------|
| Open-Meteo | Real-time weather data and 24-hour forecasts |
| data.gov.in | Government market price data |
| ThingSpeak | IoT sensor data (simulated) |

## Project Structure

```
agriSmart/
|-- app.py                  # Main Streamlit application
|-- climate_scenarios.py    # Climate simulation engine
|-- disease_engine.py       # PD-CARE disease risk engine
|-- resilience_scoring.py   # Resilience metrics calculation
|-- system_flow.py          # System architecture visualization
|-- requirements.txt        # Python dependencies
|-- models/                 # Serialized ML models
|-- PROJECT_REPORT.md       # Detailed project documentation
|-- crop_recommendation.csv # Dataset
```

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Author

**Alwin Yabesh**
- LinkedIn: https://linkedin.com/in/alwin-yabesh
- Email: alwinyabesh@gmail.com

## Acknowledgments

- Kaggle Crop Recommendation Dataset
- Open-Meteo Weather API
- Government of India Open Data Portal
- Streamlit Community
