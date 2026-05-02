# climate_scenarios.py
import numpy as np

CLIMATE_SCENARIOS = {
    "normal": {
        "name": "Normal Conditions",
        "changes": {},
        "description": "Current weather patterns",
        "icon": "🌤️"
    },
    "drought": {
        "name": "Drought",
        "changes": {
            "rainfall": -0.3,
            "soil_moisture": -0.25,
            "humidity": -0.2,
            "temperature": +1.5
        },
        "description": "Reduced rainfall, higher temperatures",
        "icon": "🏜️"
    },
    "heatwave": {
        "name": "Heatwave",
        "changes": {
            "temperature": +3.0,
            "humidity": -0.15,
            "soil_moisture": -0.2
        },
        "description": "Extreme heat conditions",
        "icon": "🔥"
    },
    "excess_rain": {
        "name": "Excess Rainfall",
        "changes": {
            "rainfall": +0.4,
            "humidity": +0.25,
            "soil_moisture": +0.3
        },
        "description": "Heavy rainfall and flooding risk",
        "icon": "🌧️"
    },
    "cold_stress": {
        "name": "Cold Stress",
        "changes": {
            "temperature": -3.0
        },
        "description": "Unusually cold conditions",
        "icon": "❄️"
    }
}

def apply_scenario_to_features(features_dict, scenario_name, feature_names):
    """
    Apply climate scenario changes to feature values
    
    Args:
        features_dict: Dictionary of feature values
        scenario_name: Name of the climate scenario
        feature_names: List of actual feature names in the dataset
    
    Returns:
        Modified feature values as numpy array
    """
    scenario = CLIMATE_SCENARIOS.get(scenario_name, CLIMATE_SCENARIOS["normal"])
    
    # Create a copy of features as numpy array for easier manipulation
    if isinstance(features_dict, dict):
        # Convert dict to list in correct order
        result = []
        for feature in feature_names:
            result.append(features_dict.get(feature, 0))
        result = np.array(result)
    else:
        result = np.array(features_dict)
    
    # Apply changes based on feature mapping
    changes = scenario["changes"]
    
    # Map climate parameters to dataset features
    feature_mapping = {
        "rainfall": ["rainfall", "Rainfall", "rain"],
        "temperature": ["temperature", "Temperature", "temp"],
        "humidity": ["humidity", "Humidity"],
        "soil_moisture": ["moisture", "soil_moisture", "soilmoisture"]
    }
    
    # Apply changes to relevant features
    for climate_param, change in changes.items():
        if climate_param in feature_mapping:
            possible_names = feature_mapping[climate_param]
            for i, feature_name in enumerate(feature_names):
                if any(name.lower() in feature_name.lower() for name in possible_names):
                    if isinstance(change, float) and -1 < change < 1:
                        result[i] = result[i] * (1 + change)
                    else:
                        result[i] = result[i] + change
    
    return result

def get_scenario_description(scenario_name):
    """Get formatted description of a scenario"""
    scenario = CLIMATE_SCENARIOS.get(scenario_name, CLIMATE_SCENARIOS["normal"])
    return f"{scenario['icon']} **{scenario['name']}**: {scenario['description']}"