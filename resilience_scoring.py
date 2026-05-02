# resilience_scoring.py
import numpy as np

def calculate_resilience_scores(probabilities_dict):
    """
    Calculate resilience scores for each crop across scenarios
    
    Args:
        probabilities_dict: {
            "crop1": {"normal": 0.8, "drought": 0.4, ...},
            "crop2": {"normal": 0.7, "drought": 0.6, ...}
        }
    
    Returns:
        Dictionary with resilience metrics for each crop
    """
    resilience_scores = {}
    
    for crop, scenario_probs in probabilities_dict.items():
        probs = list(scenario_probs.values())
        
        if not probs:
            continue
            
        # Calculate various resilience metrics
        worst_case = np.min(probs)
        average = np.mean(probs)
        stability = 1 - np.std(probs) if len(probs) > 1 else 1
        stability = max(0, min(1, stability))  # Clip to [0, 1]
        
        # Recovery index: how close worst-case is to normal
        normal_prob = scenario_probs.get("normal", average)
        if normal_prob > 0:
            recovery = worst_case / normal_prob
        else:
            recovery = 0
        
        resilience_scores[crop] = {
            "worst_case": worst_case,
            "average": average,
            "stability": stability,
            "recovery": recovery,
            "robustness": (worst_case + stability + recovery) / 3
        }
    
    return resilience_scores

def get_resilient_recommendation(probabilities_dict, method="robustness"):
    """
    Get most resilient crop based on selected method
    
    Args:
        probabilities_dict: Dictionary of crop probabilities across scenarios
        method: 'worst_case', 'average', 'stability', 'recovery', or 'robustness'
    
    Returns:
        (best_crop, best_score, all_scores)
    """
    resilience_scores = calculate_resilience_scores(probabilities_dict)
    
    if not resilience_scores:
        return None, 0, {}
    
    best_crop = None
    best_score = -1
    
    for crop, scores in resilience_scores.items():
        if scores[method] > best_score:
            best_score = scores[method]
            best_crop = crop
    
    return best_crop, best_score, resilience_scores

def format_resilience_scores(scores):
    """Format resilience scores for display"""
    formatted = {}
    for crop, metrics in scores.items():
        formatted[crop] = {
            "Worst Case": f"{metrics['worst_case']:.1%}",
            "Average": f"{metrics['average']:.1%}",
            "Stability": f"{metrics['stability']:.1%}",
            "Recovery": f"{metrics['recovery']:.1%}",
            "Robustness": f"{metrics['robustness']:.1%}"
        }
    return formatted