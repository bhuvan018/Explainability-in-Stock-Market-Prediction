"""
Ensemble method module.
Combines predictions from multiple models to improve robustness.
"""

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

def align_predictions(predictions_dict, probabilities_dict):
    """
    Align predictions and probabilities to the same length (minimum length).
    CRITICAL: Trims from the END (not beginning) to ensure all models predict on same time period.
    LSTM sequences consume first 30 days, leaving only LAST samples. Other models must match this.
    
    Parameters:
    -----------
    predictions_dict : dict
        Dictionary mapping model names to binary predictions
    probabilities_dict : dict
        Dictionary mapping model names to prediction probabilities
        
    Returns:
    --------
    tuple
        (aligned_predictions_dict, aligned_probabilities_dict, min_length)
    """
    # Find minimum length
    all_lengths = [len(probabilities_dict[name]) for name in probabilities_dict.keys()]
    min_length = min(all_lengths) if all_lengths else 0
    
    # Log original lengths
    print(f"  Alignment - Original lengths: {dict(zip(probabilities_dict.keys(), all_lengths))}")
    print(f"  Alignment - Minimum length: {min_length}")
    
    # Align all predictions to minimum length by trimming from the END
    # This ensures all models predict on the same time period (last min_length days)
    aligned_predictions = {}
    aligned_probabilities = {}
    
    for name in predictions_dict.keys():
        # Trim from the end to match LSTM's time period
        aligned_predictions[name] = predictions_dict[name][-min_length:]
        aligned_probabilities[name] = probabilities_dict[name][-min_length:]
    
    # Assert all aligned predictions have same length
    assert all(len(preds) == min_length for preds in aligned_predictions.values()), \
        f"Alignment failed: lengths are {[len(preds) for preds in aligned_predictions.values()]}"
    assert all(len(probs) == min_length for probs in aligned_probabilities.values()), \
        f"Alignment failed: lengths are {[len(probs) for probs in aligned_probabilities.values()]}"
    
    print(f"  Alignment - All predictions aligned to length {min_length}")
    
    return aligned_predictions, aligned_probabilities, min_length

def ensemble_predictions(predictions_dict, probabilities_dict, method='average', weights=None):
    """
    Combine predictions from multiple models.
    
    Parameters:
    -----------
    predictions_dict : dict
        Dictionary mapping model names to binary predictions
    probabilities_dict : dict
        Dictionary mapping model names to prediction probabilities
    method : str
        Ensemble method: 'average', 'weighted', 'majority_vote' (default: 'average')
    weights : dict, optional
        Dictionary mapping model names to weights (for weighted average)
        
    Returns:
    --------
    tuple
        (ensemble_predictions, ensemble_probabilities)
    """
    # Align predictions to same length first
    predictions_dict, probabilities_dict, min_length = align_predictions(
        predictions_dict, probabilities_dict
    )
    
    model_names = list(predictions_dict.keys())
    
    if method == 'average':
        # Simple average of probabilities
        probs_array = np.array([probabilities_dict[name] for name in model_names])
        ensemble_probs = np.mean(probs_array, axis=0)
        ensemble_preds = (ensemble_probs > 0.5).astype(int)
        
    elif method == 'weighted':
        # Weighted average of probabilities
        if weights is None:
            # Equal weights if not provided
            weights = {name: 1.0 / len(model_names) for name in model_names}
        
        ensemble_probs = np.zeros(len(probabilities_dict[model_names[0]]))
        total_weight = sum(weights.values())
        
        for name in model_names:
            weight = weights.get(name, 0) / total_weight
            ensemble_probs += weight * probabilities_dict[name]
        
        ensemble_preds = (ensemble_probs > 0.5).astype(int)
        
    elif method == 'majority_vote':
        # Majority voting
        preds_array = np.array([predictions_dict[name] for name in model_names])
        ensemble_preds = (np.mean(preds_array, axis=0) > 0.5).astype(int)
        ensemble_probs = np.mean(preds_array, axis=0)  # Average as proxy for probability
        
    else:
        raise ValueError(f"Unknown ensemble method: {method}")
    
    return ensemble_preds, ensemble_probs

def calculate_ensemble_weights(metrics_dict, metric='f1'):
    """
    Calculate ensemble weights based on model performance.
    
    Parameters:
    -----------
    metrics_dict : dict
        Dictionary mapping model names to metrics dictionaries
    metric : str
        Metric to use for weighting (default: 'f1')
        
    Returns:
    --------
    dict
        Dictionary mapping model names to weights
    """
    weights = {}
    metric_values = []
    
    for model_name, metrics in metrics_dict.items():
        if metric in metrics:
            metric_values.append(metrics[metric])
        else:
            metric_values.append(0)
    
    # Normalize to sum to 1
    total = sum(metric_values)
    if total > 0:
        for i, model_name in enumerate(metrics_dict.keys()):
            weights[model_name] = metric_values[i] / total
    else:
        # Equal weights if all metrics are 0
        equal_weight = 1.0 / len(metrics_dict)
        weights = {name: equal_weight for name in metrics_dict.keys()}
    
    return weights

def evaluate_ensemble(ensemble_preds, y_test, probabilities=None):
    """
    Evaluate ensemble model performance.
    
    Parameters:
    -----------
    ensemble_preds : np.array
        Ensemble binary predictions (already aligned to minimum length)
    y_test : np.array
        True labels (will be trimmed from end to match ensemble)
    probabilities : np.array, optional
        Ensemble probabilities
        
    Returns:
    --------
    dict
        Performance metrics
    """
    # Align y_test to match ensemble_preds length by trimming from the END
    # This ensures we evaluate on the same time period as ensemble predictions
    min_length = min(len(ensemble_preds), len(y_test))
    ensemble_preds_aligned = ensemble_preds[-min_length:]  # Take last min_length
    y_test_aligned = y_test[-min_length:]  # Take last min_length to match time period
    
    metrics = {
        'accuracy': accuracy_score(y_test_aligned, ensemble_preds_aligned),
        'precision': precision_score(y_test_aligned, ensemble_preds_aligned, zero_division=0),
        'recall': recall_score(y_test_aligned, ensemble_preds_aligned, zero_division=0),
        'f1': f1_score(y_test_aligned, ensemble_preds_aligned, zero_division=0)
    }
    
    return metrics

def compare_ensemble_vs_individual(models_dict, ensemble_preds, ensemble_probs, y_test):
    """
    Compare ensemble performance against individual models.
    
    Parameters:
    -----------
    models_dict : dict
        Dictionary mapping model names to model results (with 'predictions' and 'metrics')
    ensemble_preds : np.array
        Ensemble predictions (already aligned to minimum length)
    ensemble_probs : np.array
        Ensemble probabilities (already aligned to minimum length)
    y_test : np.array
        True labels (will be aligned to ensemble length by trimming from end)
        
    Returns:
    --------
    pd.DataFrame
        Comparison table
    """
    # Align y_test to match ensemble_preds length by trimming from the END
    min_length = min(len(ensemble_preds), len(y_test))
    ensemble_preds_aligned = ensemble_preds[-min_length:]  # Take last min_length
    y_test_aligned = y_test[-min_length:]  # Take last min_length to match time period
    
    # Calculate ensemble metrics
    ensemble_metrics = evaluate_ensemble(ensemble_preds_aligned, y_test_aligned, ensemble_probs[:min_length])
    
    # Collect all metrics
    comparison_data = []
    
    # Add individual models
    for model_name, model_results in models_dict.items():
        metrics = model_results.get('metrics', {})
        comparison_data.append({
            'Model': model_name,
            'Accuracy': metrics.get('accuracy', 0),
            'Precision': metrics.get('precision', 0),
            'Recall': metrics.get('recall', 0),
            'F1-Score': metrics.get('f1', 0)
        })
    
    # Add ensemble
    comparison_data.append({
        'Model': 'Ensemble',
        'Accuracy': ensemble_metrics['accuracy'],
        'Precision': ensemble_metrics['precision'],
        'Recall': ensemble_metrics['recall'],
        'F1-Score': ensemble_metrics['f1']
    })
    
    comparison_df = pd.DataFrame(comparison_data)
    return comparison_df

def create_ensemble_models_dict(models_dict):
    """
    Create ensemble from multiple model results.
    
    Parameters:
    -----------
    models_dict : dict
        Dictionary mapping model names to model results
        
    Returns:
    --------
    dict
        Ensemble results dictionary
    """
    # Extract predictions and probabilities
    predictions_dict = {}
    probabilities_dict = {}
    metrics_dict = {}
    
    # Debug: Print prediction lengths
    print("Ensemble Debug - Prediction lengths:")
    for model_name, model_results in models_dict.items():
        preds = model_results.get('predictions', [])
        probs = model_results.get('probabilities', [])
        predictions_dict[model_name] = preds
        probabilities_dict[model_name] = probs
        metrics_dict[model_name] = model_results.get('metrics', {})
        print(f"  {model_name}: predictions={len(preds)}, probabilities={len(probs)}")
    
    # Find minimum length after alignment
    min_length = min([len(probs) for probs in probabilities_dict.values()]) if probabilities_dict else 0
    print(f"  Minimum length after alignment: {min_length}")
    
    # Equal weights ensemble
    ensemble_preds_equal, ensemble_probs_equal = ensemble_predictions(
        predictions_dict, probabilities_dict, method='average'
    )
    
    # Performance-based weights
    weights = calculate_ensemble_weights(metrics_dict, metric='f1')
    ensemble_preds_weighted, ensemble_probs_weighted = ensemble_predictions(
        predictions_dict, probabilities_dict, method='weighted', weights=weights
    )
    
    # Majority vote
    ensemble_preds_vote, ensemble_probs_vote = ensemble_predictions(
        predictions_dict, probabilities_dict, method='majority_vote'
    )
    
    return {
        'equal_weights': {
            'predictions': ensemble_preds_equal,
            'probabilities': ensemble_probs_equal,
            'method': 'average'
        },
        'performance_weights': {
            'predictions': ensemble_preds_weighted,
            'probabilities': ensemble_probs_weighted,
            'method': 'weighted',
            'weights': weights
        },
        'majority_vote': {
            'predictions': ensemble_preds_vote,
            'probabilities': ensemble_probs_vote,
            'method': 'majority_vote'
        }
    }

if __name__ == "__main__":
    print("Ensemble method module loaded successfully.")
    print("This module provides:")
    print("- Ensemble predictions (average, weighted, majority vote)")
    print("- Performance-based weight calculation")
    print("- Ensemble vs individual model comparison")
