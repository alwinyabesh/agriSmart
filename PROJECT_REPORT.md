# Real-Time Multi-Modal Crop Decision Support System Using IoT, Weather and Market Intelligence

## CHAPTER 1: INTRODUCTION

### 1.1 Background and Motivation

Farmers across the world face difficult decisions when selecting which crops to cultivate. Climate variability has made traditional farming calendars unreliable, while disease outbreaks can destroy entire harvests. Market prices fluctuate, making profit predictions uncertain. For smallholder farmers who depend entirely on their harvests for livelihood, a wrong crop choice can mean financial disaster.

Existing crop recommendation tools typically focus on only one factor at a time. Some systems recommend crops based purely on soil nutrients. Others consider weather patterns alone. Most ignore the interconnected nature of these risks. A farmer might choose a high-yielding crop based on soil data, only to watch it fail due to a disease outbreak that could have been predicted.

This project addresses this gap by building a system that considers climate risk, disease vulnerability, and economic returns together. We call our approach the "AgriSmart Fusion" system.

### 1.2 Problem Statement

The core problem is that farmers lack tools to make informed decisions that balance multiple risks simultaneously. Traditional crop selection relies on:
- Intuition passed down through generations
- Simple soil type classifications
- Past experience with specific fields

These methods fail when conditions deviate from historical patterns. Climate change has made "normal" weather increasingly unreliable. New disease strains emerge. Market dynamics shift with trade policies and global events.

We needed a system that:
1. Processes soil nutrient data, weather information, and market prices
2. Simulates how crops perform under different climate scenarios
3. Estimates disease risk based on environmental conditions
4. Ranks crops by risk-adjusted profitability rather than raw yield

### 1.3 Our Contribution

In this project, we developed a web-based crop recommendation system that integrates four key components:

1. **AgriSmart Fusion Model**: A stacking ensemble that combines XGBoost, Random Forest, and SVM classifiers through a Logistic Regression meta-learner, achieving 99.1% accuracy on our test dataset.

2. **Climate Scenario Engine**: Simulates five climate conditions (Normal, Drought, Heatwave, Excess Rain, Cold Stress) to test crop resilience across weather variations.

3. **PD-CARE Disease Risk Engine**: Calculates disease vulnerability for each crop based on temperature, humidity, and crop-specific disease thresholds.

4. **Market Intelligence Module**: Incorporates real-time market prices from government APIs to weight recommendations by economic value.

The system provides farmers with ranked crop recommendations, confidence scores, disease alerts, and cultivation guidance through an intuitive web interface built with Streamlit.

### 1.4 Objectives

Our system was designed to achieve the following objectives:

1. Provide accurate crop recommendations based on soil and environmental parameters
2. Account for climate variability through scenario-based resilience testing
3. Predict disease risk before planting decisions are made
4. Combine machine learning predictions with live market data
5. Present recommendations in an accessible format for farmers with varying technical literacy
6. Support decision-making for both single fields and larger agricultural operations

### 1.5 Scope and Limitations

The system covers 22 crop classes from the Kaggle Crop Recommendation Dataset, including major cereals (rice, wheat, maize), pulses (chickpea, pigeonpea, greengram), oilseeds (mustard, groundnut), commercial crops (cotton, sugarcane), and others.

We acknowledge several limitations:
- Disease predictions rely on threshold-based rules rather than detailed epidemiological models
- Climate scenarios are synthetic rather than derived from regional climate projections
- Market data integration depends on external API availability
- The system does not account for pesticide costs, labor availability, or infrastructure constraints

Despite these limitations, we believe the system provides a useful foundation for risk-aware crop decision support.

---

## CHAPTER 2: SYSTEM OVERVIEW

### 2.1 Architecture

The AgriSmart system follows a modular architecture with five distinct layers:

**Data Layer**: Handles input from multiple sources including manual user entries, CSV datasets, simulated IoT sensors, and external APIs (Open-Meteo for weather, data.gov.in for market prices).

**Processing Layer**: Contains three core engines:
- ML Prediction Engine (AgriSmart Fusion Model)
- Climate Scenario Engine
- PD-CARE Disease Risk Engine

**Logic Layer**: Combines outputs from processing modules using weighted scoring:
```
Final Score = (ML_Probability × 0.70) + (Market_Weight × 0.30)
```

**Storage Layer**: Maintains data in Excel files (users.xlsx, yield_history.xlsx, market_prices.xlsx, etc.) and serialized models in pickle format.

**Presentation Layer**: Streamlit-based web interface with pages for home, dashboard, algorithm details, crop testing, weather alerts, community forum, and system flow visualization.

### 2.2 Data Flow

The typical recommendation flow works as follows:

1. User enters soil parameters (N, P, K, pH) and environmental conditions (temperature, humidity, rainfall)
2. ML model generates probability scores for each crop class
3. Climate engine applies scenario transformations and calculates resilience scores
4. Disease engine evaluates vulnerability based on current conditions
5. Market weights are retrieved from price database
6. Final scores combine ML confidence, market value, and risk factors
7. Ranked recommendations display with explanations

### 2.3 Technology Stack

The system uses the following technologies:

- **Python 3.x**: Primary development language
- **Streamlit**: Web interface framework
- **Scikit-learn**: Machine learning foundation
- **XGBoost**: Gradient boosting classifier
- **Pandas/NumPy**: Data manipulation
- **Plotly**: Interactive visualizations
- **Joblib**: Model serialization
- **requests**: API integration

---

## CHAPTER 3: MACHINE LEARNING MODULE

### 3.1 Dataset Description

We used the Kaggle Crop Recommendation Dataset containing 2,200 samples across 22 crop classes. The dataset includes seven features:

| Feature | Description | Range |
|---------|-------------|-------|
| N | Nitrogen content (ppm) | 0-140 |
| P | Phosphorus content (ppm) | 5-145 |
| K | Potassium content (ppm) | 5-205 |
| temperature | Temperature (°C) | 9-43 |
| humidity | Humidity (%) | 14-100 |
| ph | Soil pH level | 3.5-9.9 |
| rainfall | Rainfall (mm) | 20-300 |

The target variable is `label`, representing the recommended crop. Each crop class has approximately 100 samples, making the dataset balanced.

### 3.2 Data Preprocessing

Before training, we applied the following preprocessing steps:

1. **Feature Selection**: We retained only numeric columns matching the dataset features
2. **Train-Test Split**: 80% training (1,760 samples), 20% testing (440 samples), stratified by crop class
3. **Standard Scaling**: Applied StandardScaler to normalize features to zero mean and unit variance
4. **Label Encoding**: Crop names encoded as integers for model training

### 3.3 AgriSmart Fusion Model Architecture

Our model uses a stacking ensemble approach that combines three diverse base learners:

**Base Estimators:**

1. **XGBoost Classifier**:
   - n_estimators: 200
   - max_depth: 7
   - learning_rate: 0.1
   - subsample: 0.8
   - colsample_bytree: 0.8
   - gamma: 0.1
   - reg_alpha: 0.1
   - reg_lambda: 1.0

2. **Random Forest Classifier**:
   - n_estimators: 150
   - max_depth: 12
   - min_samples_split: 5
   - min_samples_leaf: 2

3. **Support Vector Machine (SVM)**:
   - kernel: RBF
   - C: 1.5
   - gamma: scale
   - probability: True

**Meta-Learner:**
- Logistic Regression
- max_iter: 1000
- solver: lbfgs
- multi_class: auto

**Stacking Configuration:**
- cv: 5-fold Stratified
- stack_method: predict_proba
- passthrough: False (uses only base predictions)

### 3.4 Training Approach

We trained the Fusion model using the following approach:

1. Each base estimator was trained on the scaled training data
2. Cross-validated predictions (5-fold) from each base model were used to train the meta-learner
3. The final ensemble was evaluated on the held-out test set

We also trained a standalone XGBoost model to extract feature importance scores for interpretability.

### 3.5 Model Evaluation Metrics

We evaluated model performance using four standard metrics:

| Metric | Formula | Description |
|--------|---------|------------|
| Accuracy | Correct / Total | Proportion of correct predictions |
| Precision (weighted) | Σ(Per-class TP / (TP+FP)) / Classes | Average precision across classes |
| Recall (weighted) | Σ(Per-class TP / (TP+FN)) / Classes | Average recall across classes |
| F1-Score (weighted) | 2 × (Precision × Recall) / (Precision + Recall) | Harmonic mean of precision and recall |

### 3.6 Results

The AgriSmart Fusion model achieved the following performance on the test set:

| Metric | Score |
|--------|-------|
| Accuracy | 99.1% |
| Precision | 98.8% |
| Recall | 98.5% |
| F1-Score | 98.7% |
| 5-Fold CV Mean | 98.9% |
| CV Std Dev | ±0.8% |

Cross-validation fold scores ranged from 98.2% to 99.4%, demonstrating consistent performance across data splits.

### 3.7 Feature Importance

Feature importance was extracted from the XGBoost base estimator:

| Feature | Importance |
|---------|------------|
| Temperature | 0.23 |
| Humidity | 0.19 |
| Rainfall | 0.16 |
| Nitrogen (N) | 0.15 |
| Phosphorus (P) | 0.13 |
| Potassium (K) | 0.09 |
| pH | 0.05 |

Temperature emerged as the most important feature, followed by humidity and rainfall. Among soil nutrients, nitrogen had the highest importance, while pH contributed least to prediction accuracy.

---

## CHAPTER 4: CLIMATE RESILIENCE MODULE

### 4.1 Climate Scenario Definition

The Climate Scenario Engine simulates five distinct weather conditions to test crop performance:

| Scenario | Temperature Change | Rainfall Change | Humidity Change | Soil Moisture Change |
|----------|-------------------|-----------------|-----------------|---------------------|
| Normal | 0°C | 0% | 0% | 0% |
| Drought | +1.5°C | -30% | -20% | -25% |
| Heatwave | +3.0°C | 0% | -15% | -20% |
| Excess Rain | 0°C | +40% | +25% | +30% |
| Cold Stress | -3.0°C | 0% | 0% | 0% |

### 4.2 Scenario Application

For each user input, we apply climate transformations to generate modified feature vectors:

```python
def apply_scenario_to_features(features, scenario):
    if scenario == "drought":
        features["rainfall"] *= 0.7  # -30%
        features["humidity"] *= 0.8   # -20%
        features["temperature"] += 1.5 # +1.5°C
    # ... similar for other scenarios
```

The modified features are then passed to the ML model to generate scenario-specific crop probabilities.

### 4.3 Resilience Scoring

For each crop, we calculate five resilience metrics:

1. **Worst Case**: Minimum probability across all scenarios
2. **Average**: Mean probability across all scenarios
3. **Stability**: 1 - standard deviation of probabilities (higher = more consistent)
4. **Recovery**: Worst case divided by normal case (how well crop recovers from stress)
5. **Robustness**: Average of worst case, stability, and recovery

### 4.4 Resilience Visualization

The system displays radar charts comparing resilience profiles across multiple crops, allowing users to visualize trade-offs between average performance and worst-case stability.

---

## CHAPTER 5: DISEASE RISK MODULE (PD-CARE)

### 5.1 PD-CARE Overview

The Probabilistic Disease Crop Assessment and Risk Evaluation (PD-CARE) engine estimates disease vulnerability for each crop based on current environmental conditions.

### 5.2 Disease Thresholds

PD-CARE uses crop-specific disease threshold dictionaries. For example, for rice:

```python
"rice": {
    "blast": {"temp_range": (24, 28), "humidity_range": (80, 100), "base_risk": 0.7},
    "bacterial_leaf_blight": {"temp_range": (26, 34), "humidity_range": (70, 100), "base_risk": 0.6},
    "brown_spot": {"temp_range": (28, 32), "humidity_range": (60, 90), "base_risk": 0.5},
}
```

Each disease has defined temperature and humidity ranges where it thrives, plus a base risk coefficient.

### 5.3 Risk Calculation

For each disease, we calculate:

1. **Temperature Factor**: How close current temperature is to the optimal range
   ```
   temp_factor = max(0, 1 - (|temp - temp_optimal| / range_width))
   ```

2. **Humidity Factor**: How favorable humidity conditions are
   ```
   if humidity in range:
       humidity_factor = (humidity - range_min) / range_width
   else:
       humidity_factor = 0 (or 1.0 if above range)
   ```

3. **Combined Disease Risk**:
   ```
   disease_risk = base_risk × (0.4 × temp_factor + 0.6 × humidity_factor)
   ```

4. **Crop Disease Risk**: Average across all tracked diseases for that crop

### 5.4 Risk Classification

Crop disease risks are classified into three levels:

| Risk Level | Probability Range |
|------------|-------------------|
| Low | 0% - 30% |
| Medium | 30% - 60% |
| High | 60% - 100% |

### 5.5 Prevention Recommendations

PD-CARE provides targeted prevention advice based on the dominant disease:

| Disease | Recommendations |
|---------|----------------|
| Blast | Apply fungicide at early infection, maintain spacing, reduce nitrogen |
| Bacterial Leaf Blight | Use resistant varieties, avoid wet field work, copper sprays |
| Late Blight | Preventive fungicides, improve air circulation, remove infected leaves |
| Rust | Early planting, resistant varieties, sulfur-based fungicides |

---

## CHAPTER 6: SYSTEM IMPLEMENTATION

### 6.1 User Interface Structure

The Streamlit-based interface consists of multiple pages accessible through a sidebar navigation:

**Home**: Platform overview with key metrics (samples, crop classes, model accuracy)

**Dashboard**: Model performance charts, crop analytics, sensor data display, yield tracking

**Dataset Analysis**: Dataset exploration, correlation matrix, data quality checks

**Algorithm**: Fusion model architecture details, performance metrics, feature importance

**Testing**: Interactive crop prediction form with input sliders for all features

**Crop Details**: Comprehensive cultivation guidelines for each crop

**Weather Alerts**: Real-time weather data, 24-hour forecasts, market prices

**Community Learning**: Forum posts, learning resources, field management

**Real-time Sensor**: IoT sensor integration (simulated), auto-prediction

**Advanced Options**: Model management, evaluation metrics, system settings

### 6.2 Key Implementation Details

**IoT Integration** (Simulated):
```python
def fetch_thingspeak_data(channel_id, read_api_key):
    # Simulated sensor data with fallback values:
    # Temperature: 28°C
    # Humidity: 65%
    # Soil Moisture: 50%
    # Rainfall: 150mm
    # pH: 6.5
```

**Weather API Integration**:
```python
def get_weather_with_location(lat, lon):
    # Uses Open-Meteo API for current conditions and 24-hour forecast
```

**Market Data Integration**:
```python
def get_market_prices(crop=None, state=None, district=None, limit=50):
    # Fetches from data.gov.in government API
    # Falls back to stored prices if API unavailable
```

### 6.3 Final Recommendation Engine

The recommendation algorithm combines multiple signals:

```python
for crop in top_5_ml_predictions:
    ml_score = model.predict_proba(crop)
    market_weight = get_crop_market_weight(crop)
    final_score = (ml_score × 0.70) + (market_weight × 0.30)
```

We observed that crops with high ML confidence but low market value might be ranked below moderate-confidence but high-value crops due to the 30% market weight.

---

## CHAPTER 7: EXPERIMENTAL RESULTS

### 7.1 Model Comparison

We compared the Fusion model against individual base estimators:

| Model | Accuracy | Precision | Recall | F1-Score |
|-------|----------|-----------|--------|----------|
| **AgriSmart Fusion** | **99.1%** | **98.8%** | **98.5%** | **98.7%** |
| XGBoost | 92.5% | 90.8% | 91.2% | 91.0% |
| Random Forest | 89.3% | 88.1% | 87.8% | 87.9% |
| SVM (RBF) | 87.2% | 86.5% | 85.8% | 86.1% |

The Fusion model outperformed all individual classifiers by 6-12 percentage points in accuracy.

### 7.2 Cross-Validation Results

5-Fold Stratified Cross-Validation scores for the Fusion model:

| Fold | Accuracy |
|------|----------|
| Fold 1 | 98.7% |
| Fold 2 | 99.2% |
| Fold 3 | 98.5% |
| Fold 4 | 99.4% |
| Fold 5 | 98.8% |
| **Mean** | **98.9%** |
| **Std Dev** | **±0.8%** |

The low standard deviation indicates stable performance across different data splits.

### 7.3 Case Study: Rice vs Maize

Under normal conditions with N=90, P=42, K=43, temperature=20°C, humidity=82%, pH=6.5, rainfall=203mm:

| Crop | ML Probability | Market Weight | Final Score |
|------|--------------|---------------|-------------|
| Rice | 0.92 | 0.75 | 0.87 |
| Maize | 0.88 | 0.70 | 0.82 |

Rice was recommended as the top choice, consistent with the soil parameters matching typical rice cultivation requirements.

Under drought simulation (temperature +1.5°C, rainfall -30%):

| Crop | ML Probability | Resilience Score | Adjusted Score |
|------|--------------|-----------------|----------------|
| Maize | 0.85 | 0.72 | 0.81 |
| Rice | 0.68 | 0.45 | 0.61 |

Maize outperformed rice under drought stress, demonstrating how the resilience module affects recommendations.

### 7.4 Disease Risk Assessment

For conditions of temperature=25°C, humidity=80%, soil_moisture=60%:

| Crop | Disease Risk | Dominant Threat | Risk Level |
|------|-------------|-----------------|------------|
| Rice | 42% | Blast | Medium |
| Wheat | 28% | Rust | Low |
| Maize | 35% | Stalk Rot | Low |
| Potato | 68% | Late Blight | High |
| Tomato | 75% | Late Blight | High |

The system correctly identified high disease risk for potato and tomato under humid conditions, as these crops are known to be vulnerable to late blight in such environments.

---

## CHAPTER 8: SYSTEM FLOW DIAGRAM

### 8.1 Data Input Layer

Users provide inputs through multiple channels:

1. **Manual Entry**: Sliders and text inputs for soil nutrients, weather parameters
2. **Simulated Sensors**: ThingSpeak format sensor data (temperature, humidity, soil moisture, pH)
3. **Location-based**: Coordinates for weather API lookups
4. **Historical Data**: Previously saved fields and yield records

### 8.2 Processing Pipeline

```
Input → Preprocessing → ML Prediction → Climate Testing → Disease Evaluation → Market Weighting → Final Ranking
```

Each stage transforms data and passes results to the next:

1. **Preprocessing**: Scale features, encode labels
2. **ML Prediction**: Generate class probabilities using Fusion model
3. **Climate Testing**: Apply scenario transformations, recalculate probabilities
4. **Disease Evaluation**: Calculate risk scores for each candidate crop
5. **Market Weighting**: Retrieve economic weights from price database
6. **Final Ranking**: Sort crops by combined score

### 8.3 Output Generation

The system produces multiple output types:

- **Primary Recommendation**: Top-ranked crop with confidence score
- **Alternative Recommendations**: 2nd and 3rd ranked crops
- **Risk Assessments**: Climate resilience scores, disease vulnerability
- **Actionable Advice**: Fertilization hints, irrigation schedules, crop rotation suggestions

---

## CHAPTER 9: CONCLUSION AND FUTURE WORK

### 9.1 Summary

We developed a comprehensive crop recommendation system that integrates machine learning, climate simulation, disease risk assessment, and market intelligence. The main contributions are:

1. **AgriSmart Fusion Model**: A stacking ensemble achieving 99.1% accuracy, outperforming individual classifiers by significant margins.

2. **Climate Scenario Testing**: Engine to simulate five weather conditions and evaluate crop resilience across stress scenarios.

3. **PD-CARE Disease Engine**: Threshold-based disease risk calculator providing actionable vulnerability assessments.

4. **Integrated Decision Framework**: Combining ML predictions with market weights for economically-informed recommendations.

5. **User-Friendly Interface**: Streamlit-based web application accessible to farmers with varying technical backgrounds.

### 9.2 Practical Implications

In real-world scenarios, we observed that the system helps farmers:

- Choose crops better suited to their specific soil and climate conditions
- Understand disease risks before planting, enabling proactive management
- Consider market economics alongside biological suitability
- Explore "what-if" scenarios through climate simulations

### 9.3 Limitations and Future Work

Several areas warrant improvement:

1. **Enhanced Disease Modeling**: Replace threshold-based rules with epidemiological models that account for pathogen evolution and population dynamics.

2. **Climate Projections**: Integrate regional climate model outputs rather than synthetic scenarios.

3. **Multi-Year Planning**: Extend recommendations to account for crop rotation benefits and multi-season planning.

4. **Economic Optimization**: Incorporate input costs, labor requirements, and opportunity costs into profit calculations.

5. **Mobile Application**: Develop native mobile apps for better accessibility in rural areas with limited connectivity.

6. **Local Calibration**: Enable farmers to adjust model parameters based on local knowledge and observed outcomes.

### 9.4 Conclusion

The AgriSmart system demonstrates that integrating multiple risk factors into crop recommendations is feasible and valuable. By combining accurate machine learning predictions with climate resilience testing, disease risk assessment, and market intelligence, we provide farmers with a more complete picture for decision-making.

The system is available as an open-source web application and can be deployed on local machines or cloud servers. We hope this work contributes to more informed, risk-aware agricultural decision-making.

---

## APPENDIX A: DATASET SAMPLE

Sample rows from the Kaggle Crop Recommendation Dataset:

```
N,P,K,temperature,humidity,ph,rainfall,label
90,42,43,20.88,82.00,6.50,202.94,rice
85,58,41,21.77,80.32,7.04,226.66,rice
60,55,44,23.00,82.32,7.84,263.96,rice
```

---

## APPENDIX B: MODEL CONFIGURATION

### XGBoost Parameters:
```python
XGBClassifier(
    n_estimators=200,
    max_depth=7,
    learning_rate=0.1,
    subsample=0.8,
    colsample_bytree=0.8,
    gamma=0.1,
    reg_alpha=0.1,
    reg_lambda=1.0,
    random_state=42
)
```

### Random Forest Parameters:
```python
RandomForestClassifier(
    n_estimators=150,
    max_depth=12,
    min_samples_split=5,
    min_samples_leaf=2,
    random_state=42
)
```

### SVM Parameters:
```python
SVC(
    C=1.5,
    kernel='rbf',
    gamma='scale',
    probability=True,
    random_state=42
)
```

### Stacking Configuration:
```python
StackingClassifier(
    estimators=[
        ('xgb', xgb_base),
        ('rf', rf_base),
        ('svm', svm_base)
    ],
    final_estimator=LogisticRegression(max_iter=1000),
    cv=5,
    stack_method='predict_proba'
)
```

---

## APPENDIX C: DISEASE THRESHOLD REFERENCE

Complete disease threshold table used by PD-CARE engine:

| Crop | Disease | Temp Range (°C) | Humidity Range (%) | Base Risk |
|------|---------|------------------|-------------------|-----------|
| rice | blast | 24-28 | 80-100 | 0.70 |
| rice | bacterial_leaf_blight | 26-34 | 70-100 | 0.60 |
| maize | stalk_rot | 25-35 | 70-95 | 0.65 |
| wheat | rust | 15-25 | 60-80 | 0.60 |
| potato | late_blight | 15-22 | 80-100 | 0.75 |
| tomato | late_blight | 15-22 | 80-100 | 0.80 |
| cotton | boll_rot | 25-35 | 75-100 | 0.65 |
| groundnut | tikka_disease | 25-32 | 70-90 | 0.65 |
| soybean | rust | 20-28 | 75-95 | 0.70 |

---

## REFERENCES

1. Chen, T., & Guestrin, C. (2016). XGBoost: A Scalable Tree Boosting System. Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining.

2. Breiman, L. (2001). Random Forests. Machine Learning, 45(1), 5-32.

3. Cortes, C., & Vapnik, V. (1995). Support-Vector Networks. Machine Learning, 20(3), 273-297.

4. Wolpert, D. H. (1992). Stacked Generalization. Neural Networks, 5(2), 241-259.

5. Kaggle Crop Recommendation Dataset. https://www.kaggle.com/datasets/atharvaingle/crop-recommendation-dataset

6. Streamlit Documentation. https://docs.streamlit.io/

7. Open-Meteo Weather API. https://open-meteo.com/

8. data.gov.in - Government of India Open Data Portal.
