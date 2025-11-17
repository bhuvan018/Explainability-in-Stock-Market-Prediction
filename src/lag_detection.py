"""
Lag detection module.
Tests whether models are truly predicting future prices or just memorizing past patterns.
Enhanced correlation analysis: compares correlation with past vs future prices.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import pearsonr

def calculate_lag_correlations(predictions, prices, max_lag=10):
    """
    Calculate correlations between predictions and prices at various lags.
    
    Parameters:
    -----------
    predictions : np.array
        Model predictions (probabilities or binary)
    prices : np.array or pd.Series
        Price series
    max_lag : int
        Maximum lag to test (default: 10)
        
    Returns:
    --------
    dict
        Dictionary with lag correlations
    """
    if isinstance(prices, pd.Series):
        prices = prices.values
    
    correlations = {}
    
    # Future correlation (t+1) - what we want
    if len(predictions) < len(prices):
        future_prices = prices[1:len(predictions)+1]
        try:
            corr_future, _ = pearsonr(predictions, future_prices)
            correlations['future_t+1'] = corr_future if not np.isnan(corr_future) else 0.0
        except:
            correlations['future_t+1'] = 0.0
    else:
        future_prices = prices[1:]
        try:
            corr_future, _ = pearsonr(predictions[:len(future_prices)], future_prices)
            correlations['future_t+1'] = corr_future if not np.isnan(corr_future) else 0.0
        except:
            correlations['future_t+1'] = 0.0
    
    # Past correlations (t-1, t-2, etc.) - what we don't want
    for lag in range(1, max_lag + 1):
        if len(predictions) <= len(prices) - lag:
            past_prices = prices[lag:len(predictions)+lag]
            try:
                corr_past, _ = pearsonr(predictions[:len(past_prices)], past_prices)
                correlations[f'past_t-{lag}'] = corr_past if not np.isnan(corr_past) else 0.0
            except:
                correlations[f'past_t-{lag}'] = 0.0
        else:
            past_prices = prices[lag:]
            try:
                corr_past, _ = pearsonr(predictions[:len(past_prices)], past_prices)
                correlations[f'past_t-{lag}'] = corr_past if not np.isnan(corr_past) else 0.0
            except:
                correlations[f'past_t-{lag}'] = 0.0
    
    return correlations

def detect_lagging_behavior(predictions, prices, max_lag=10):
    """
    Detect if model is lagging by comparing past vs future correlations.
    Enhanced: If past_corr > future_corr → Model is lagging
    
    Parameters:
    -----------
    predictions : np.array
        Model predictions
    prices : np.array or pd.Series
        Price series
    max_lag : int
        Maximum lag to test (default: 10)
        
    Returns:
    --------
    dict
        Lag detection results
    """
    correlations = calculate_lag_correlations(predictions, prices, max_lag)
    
    # Get future correlation
    future_corr = correlations.get('future_t+1', 0)
    
    # Get past correlations (use absolute values for comparison)
    past_corrs = {k: v for k, v in correlations.items() if k.startswith('past')}
    if past_corrs:
        max_past_corr = max([abs(v) for v in past_corrs.values()])
        # Get the actual value (not absolute) for the max correlation
        max_past_corr_key = max(past_corrs, key=lambda k: abs(past_corrs[k]))
        max_past_corr = past_corrs[max_past_corr_key]
        avg_past_corr = np.mean(list(past_corrs.values()))
    else:
        max_past_corr = 0
        avg_past_corr = 0
    
    # Use absolute values for comparison to handle negative correlations
    future_corr_abs = abs(future_corr)
    max_past_corr_abs = abs(max_past_corr)
    
    # Determine if lagging: if past correlation (absolute) > future correlation (absolute)
    is_lagging = max_past_corr_abs > future_corr_abs
    
    # Calculate lag ratio: max_past_corr / future_corr
    # If ratio > 1.0 → lagging (past correlation stronger)
    # If ratio < 1.0 → not lagging (future correlation stronger)
    if future_corr_abs != 0:
        lag_ratio = max_past_corr_abs / future_corr_abs
    else:
        # If future correlation is 0, can't determine
        lag_ratio = float('inf') if max_past_corr_abs > 0 else float('nan')
    
    return {
        'correlations': correlations,
        'future_correlation': future_corr,
        'max_past_correlation': max_past_corr,
        'avg_past_correlation': avg_past_corr,
        'is_lagging': is_lagging,
        'lag_ratio': lag_ratio,
        'lag_severity': 'high' if lag_ratio > 1.5 else 'medium' if lag_ratio > 1.1 else 'low'
    }

def identify_false_positives(predictions, y_true, prices, lag_threshold=1):
    """
    Identify "false positive" predictions that appear accurate but are lagged.
    
    Parameters:
    -----------
    predictions : np.array
        Binary predictions
    y_true : np.array
        True labels
    prices : np.array or pd.Series
        Price series
    lag_threshold : int
        Lag threshold to check (default: 1)
        
    Returns:
    --------
    dict
        False positive analysis
    """
    if isinstance(prices, pd.Series):
        prices = prices.values
    
    # Calculate price changes
    price_changes = np.diff(prices)
    
    # Align predictions with price changes
    min_len = min(len(predictions), len(price_changes))
    predictions_aligned = predictions[:min_len]
    price_changes_aligned = price_changes[:min_len]
    
    # Check if prediction matches current change (correct)
    correct = (predictions_aligned == (price_changes_aligned > 0).astype(int))
    
    # Check if prediction matches previous change (lagged/false positive)
    if len(price_changes_aligned) > lag_threshold:
        prev_changes = price_changes_aligned[:-lag_threshold]
        predictions_prev = predictions_aligned[lag_threshold:]
        lagged_match = (predictions_prev == (prev_changes > 0).astype(int))
        
        # False positives: appear correct but are actually lagged
        false_positives = lagged_match & ~correct[lag_threshold:]
    else:
        false_positives = np.array([])
    
    return {
        'false_positive_count': np.sum(false_positives),
        'false_positive_rate': np.mean(false_positives) if len(false_positives) > 0 else 0,
        'false_positive_indices': np.where(false_positives)[0] if len(false_positives) > 0 else np.array([])
    }

def create_lag_correlation_matrix(predictions_dict, prices, max_lag=10):
    """
    Create correlation matrix for multiple models across different lags.
    
    Parameters:
    -----------
    predictions_dict : dict
        Dictionary mapping model names to predictions
    prices : np.array or pd.Series
        Price series
    max_lag : int
        Maximum lag to test (default: 10)
        
    Returns:
    --------
    pd.DataFrame
        Correlation matrix
    """
    lag_labels = ['future_t+1'] + [f'past_t-{i}' for i in range(1, max_lag + 1)]
    correlation_matrix = pd.DataFrame(index=list(predictions_dict.keys()), columns=lag_labels)
    
    for model_name, predictions in predictions_dict.items():
        correlations = calculate_lag_correlations(predictions, prices, max_lag)
        for lag_label in lag_labels:
            correlation_matrix.loc[model_name, lag_label] = correlations.get(lag_label, 0)
    
    correlation_matrix = correlation_matrix.astype(float)
    return correlation_matrix

def plot_lag_correlation_heatmap(correlation_matrix, save_path=None):
    """
    Plot lag correlation heatmap.
    
    Parameters:
    -----------
    correlation_matrix : pd.DataFrame
        Correlation matrix from create_lag_correlation_matrix
    save_path : str, optional
        Path to save the plot
    """
    plt.figure(figsize=(12, 6))
    sns.heatmap(correlation_matrix, annot=True, fmt='.3f', cmap='RdYlGn', 
                center=0, vmin=-1, vmax=1, cbar_kws={'label': 'Correlation'})
    plt.title('Lag Correlation Analysis')
    plt.xlabel('Time Lag')
    plt.ylabel('Model')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()

def plot_lag_comparison(lag_results_dict, save_path=None):
    """
    Plot comparison of past vs future correlations for multiple models.
    
    Parameters:
    -----------
    lag_results_dict : dict
        Dictionary mapping model names to lag detection results
    save_path : str, optional
        Path to save the plot
    """
    models = list(lag_results_dict.keys())
    future_corrs = [lag_results_dict[m]['future_correlation'] for m in models]
    max_past_corrs = [lag_results_dict[m]['max_past_correlation'] for m in models]
    
    x = np.arange(len(models))
    width = 0.35
    
    plt.figure(figsize=(10, 6))
    plt.bar(x - width/2, future_corrs, width, label='Future (t+1)', color='green', alpha=0.7)
    plt.bar(x + width/2, max_past_corrs, width, label='Max Past', color='red', alpha=0.7)
    plt.xlabel('Model')
    plt.ylabel('Correlation')
    plt.title('Lag Detection: Future vs Past Correlations')
    plt.xticks(x, models, rotation=45)
    plt.legend()
    plt.grid(True, alpha=0.3, axis='y')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()

def generate_lag_report(lag_results_dict):
    """
    Generate text report of lag detection results.
    
    Parameters:
    -----------
    lag_results_dict : dict
        Dictionary mapping model names to lag detection results
        
    Returns:
    --------
    str
        Formatted report string
    """
    report = "=" * 60 + "\n"
    report += "LAG DETECTION ANALYSIS REPORT\n"
    report += "=" * 60 + "\n"
    report += "\nInterpretation:\n"
    report += "- Future Correlation (t+1): Correlation with NEXT day's price (what we want)\n"
    report += "- Max Past Correlation: Highest correlation with PREVIOUS days' prices\n"
    report += "- Lag Ratio = Max Past Correlation / Future Correlation\n"
    report += "  * If lag_ratio > 1.0 → Model is LAGGING (predicting past, not future)\n"
    report += "  * If lag_ratio < 1.0 → Model is NOT lagging (better at predicting future)\n"
    report += "=" * 60 + "\n\n"
    
    for model_name, results in lag_results_dict.items():
        report += f"Model: {model_name}\n"
        report += "-" * 40 + "\n"
        future_corr = results['future_correlation']
        max_past_corr = results['max_past_correlation']
        lag_ratio = results['lag_ratio']
        
        # Add severity interpretation
        if lag_ratio <= 1.0:
            severity = "NOT LAGGING (acceptable)"
            severity_icon = "✓"
        elif lag_ratio <= 1.1:
            severity = "BORDERLINE (acceptable)"
            severity_icon = "⚠"
        elif lag_ratio <= 1.5:
            severity = "MODERATE LAGGING (concerning)"
            severity_icon = "⚠️"
        else:
            severity = "SEVERE LAGGING (model unreliable)"
            severity_icon = "🚨"
        
        report += f"Severity: {severity_icon} {severity}\n"
        
        # Add SEVERE WARNING for models with lag_ratio > 1.2
        if lag_ratio > 1.2:
            report += f"⚠️ WARNING: Model shows significant lagging behavior. Predictions may not be actionable.\n"
            if lag_ratio > 1.5:
                report += f"🚨 CRITICAL: Model is strongly memorizing past patterns. Recommend REJECTING for production use.\n"
        
        report += f"Future Correlation (t+1): {future_corr:.4f}\n"
        report += f"Max Past Correlation: {max_past_corr:.4f}\n"
        report += f"Average Past Correlation: {results['avg_past_correlation']:.4f}\n"
        report += f"\nLag Ratio: {lag_ratio:.4f}\n"
        
        # Clear interpretation
        if np.isnan(lag_ratio) or np.isinf(lag_ratio):
            report += f"Status: Cannot determine (future correlation is 0 or invalid)\n"
        elif lag_ratio > 1.0:
            report += f"Status: ⚠️  LAGGING - Model correlates more with past prices than future\n"
            report += f"        This means the model is memorizing patterns, not predicting!\n"
        else:
            report += f"Status: ✓ NOT LAGGING - Model better at predicting future prices\n"
        
        # Add recommendation for production use
        if lag_ratio > 1.2:
            report += "Recommendation: REJECT for production use (lag_ratio > 1.2)\n"
        elif lag_ratio > 1.1:
            report += "Recommendation: Use with caution (moderate lagging detected)\n"
        else:
            report += "Recommendation: Acceptable for production use\n"
        
        report += "\n"
    
    return report

if __name__ == "__main__":
    print("Lag detection module loaded successfully.")
    print("This module provides:")
    print("- Enhanced correlation analysis (past vs future)")
    print("- Lag detection (if past_corr > future_corr → lagging)")
    print("- False positive identification")
    print("- Lag correlation matrix and visualizations")
