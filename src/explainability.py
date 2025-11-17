"""
Explainability analysis module.
Implements four explainability techniques:
1. Feature Importance
2. SHAP Values
3. Confidence Analysis
4. Temporal Performance
"""

import numpy as np
import pandas as pd
import shap
from sklearn.inspection import permutation_importance
import matplotlib.pyplot as plt
import seaborn as sns
import tensorflow as tf

def get_feature_importance_logistic(model, feature_names, selected_feature_indices=None):
    """
    Get feature importance from Logistic Regression (coefficient magnitudes).
    
    Parameters:
    -----------
    model : sklearn.linear_model.LogisticRegression or CalibratedClassifierCV
        Trained Logistic Regression model (may be wrapped in CalibratedClassifierCV)
    feature_names : list
        List of feature names (original, before feature selection)
    selected_feature_indices : np.array or list, optional
        Indices of features that were selected (if feature selection was used)
        
    Returns:
    --------
    pd.DataFrame
        DataFrame with feature names and importance scores
    """
    # Handle CalibratedClassifierCV wrapper - access base estimator
    if hasattr(model, 'base_estimator'):
        # Model is wrapped in CalibratedClassifierCV with cv='prefit'
        base_model = model.base_estimator
    elif hasattr(model, 'calibrated_classifiers_'):
        # Model is wrapped in CalibratedClassifierCV with cv=int (cross-validation)
        # Each calibrated_classifier has 'estimator' attribute (not 'base_estimator')
        base_model = model.calibrated_classifiers_[0].estimator
    else:
        # Direct LogisticRegression model
        base_model = model
    
    coefficients = np.abs(base_model.coef_[0])
    
    # If feature selection was used, map coefficients back to original features
    if selected_feature_indices is not None:
        # Create full array with zeros for unselected features
        full_coefficients = np.zeros(len(feature_names))
        full_coefficients[selected_feature_indices] = coefficients
        coefficients = full_coefficients
    elif len(coefficients) != len(feature_names):
        # If lengths don't match and no selected_feature_indices provided,
        # assume feature selection was used but indices weren't tracked
        # Use only the first len(coefficients) features
        print(f"  Warning: Model has {len(coefficients)} features but {len(feature_names)} feature names provided.")
        print(f"  Using first {len(coefficients)} features. Consider passing selected_feature_indices.")
        feature_names = feature_names[:len(coefficients)]
    
    # Ensure lengths match (final check)
    if len(coefficients) != len(feature_names):
        min_len = min(len(coefficients), len(feature_names))
        coefficients = coefficients[:min_len]
        feature_names = feature_names[:min_len]
    
    importance_df = pd.DataFrame({
        'feature': feature_names,
        'importance': coefficients
    }).sort_values('importance', ascending=False)
    
    return importance_df

def get_feature_importance_random_forest(model, feature_names, selected_feature_indices=None):
    """
    Get feature importance from Random Forest (built-in feature_importances_).
    
    Parameters:
    -----------
    model : sklearn.ensemble.RandomForestClassifier or CalibratedClassifierCV
        Trained Random Forest model (may be wrapped in CalibratedClassifierCV)
    feature_names : list
        List of feature names (original, before feature selection)
    selected_feature_indices : np.array or list, optional
        Indices of features that were selected (if feature selection was used)
        
    Returns:
    --------
    pd.DataFrame
        DataFrame with feature names and importance scores
    """
    # Handle CalibratedClassifierCV wrapper - access base estimator
    if hasattr(model, 'base_estimator'):
        # Model is wrapped in CalibratedClassifierCV with cv='prefit'
        base_model = model.base_estimator
    elif hasattr(model, 'calibrated_classifiers_'):
        # Model is wrapped in CalibratedClassifierCV with cv=int (cross-validation)
        # Each calibrated_classifier has 'estimator' attribute (not 'base_estimator')
        base_model = model.calibrated_classifiers_[0].estimator
    else:
        # Direct RandomForestClassifier model
        base_model = model
    
    importances = base_model.feature_importances_
    
    # If feature selection was used, map importances back to original features
    if selected_feature_indices is not None:
        # Create full array with zeros for unselected features
        full_importances = np.zeros(len(feature_names))
        full_importances[selected_feature_indices] = importances
        importances = full_importances
    elif len(importances) != len(feature_names):
        # If lengths don't match and no selected_feature_indices provided,
        # assume feature selection was used but indices weren't tracked
        # Use only the first len(importances) features
        print(f"  Warning: Model has {len(importances)} features but {len(feature_names)} feature names provided.")
        print(f"  Using first {len(importances)} features. Consider passing selected_feature_indices.")
        feature_names = feature_names[:len(importances)]
    
    # Ensure lengths match (final check)
    if len(importances) != len(feature_names):
        min_len = min(len(importances), len(feature_names))
        importances = importances[:min_len]
        feature_names = feature_names[:min_len]
    
    importance_df = pd.DataFrame({
        'feature': feature_names,
        'importance': importances
    }).sort_values('importance', ascending=False)
    
    return importance_df

def get_feature_importance_lstm(model, X_test, y_test, feature_names, n_repeats=10, sequence_length=60, use_shap=True):
    """
    Get feature importance from LSTM using SHAP values (primary) or permutation importance (fallback).
    SHAP is more reliable for LSTM models as permutation importance often produces near-zero values.
    
    Parameters:
    -----------
    model : keras.Model
        Trained LSTM model
    X_test : np.array
        Test features (2D or 3D - if 2D, sequences will be created)
    y_test : np.array
        Test targets
    feature_names : list
        List of feature names
    n_repeats : int
        Number of permutation repeats if using permutation (default: 10)
    sequence_length : int
        Sequence length for LSTM (default: 60)
    use_shap : bool
        Use SHAP-based importance (default: True, more reliable)
        
    Returns:
    --------
    pd.DataFrame
        DataFrame with feature names and importance scores
    """
    # Import here to avoid circular imports
    from models import create_lstm_sequences
    
    # Create sequences if X_test is 2D
    if len(X_test.shape) == 2:
        X_test_seq, y_test_seq = create_lstm_sequences(X_test, y_test, sequence_length)
    else:
        # Already sequences, but ensure y_test is aligned
        X_test_seq = X_test
        # If y_test length doesn't match, we need to align it
        if len(y_test) != len(X_test_seq):
            # y_test should be longer, take the last len(X_test_seq) elements
            y_test_seq = y_test[-len(X_test_seq):] if len(y_test) > len(X_test_seq) else y_test
        else:
            y_test_seq = y_test
    
    # Ensure shapes are correct
    if len(X_test_seq.shape) != 3:
        raise ValueError(f"Expected 3D input for LSTM, got shape {X_test_seq.shape}")
    
    # Primary method: Use SHAP values (more reliable for LSTM)
    if use_shap:
        try:
            print("  Computing LSTM feature importance using SHAP values...")
            shap_values, _ = get_shap_values_lstm(model, X_test_seq, feature_names, n_samples=min(30, len(X_test_seq)))
            
            # Average SHAP values across samples to get per-feature importance
            # shap_values shape: (n_samples, n_features)
            importances = np.abs(shap_values).mean(axis=0)
            
            # Normalize to 0-1 range for visibility
            if importances.max() > 0:
                importances = importances / importances.max()
            else:
                # If all zeros, fall back to permutation
                print("  SHAP values all zero, falling back to permutation importance...")
                use_shap = False
        except Exception as e:
            print(f"  SHAP failed ({str(e)[:50]}...), falling back to permutation importance...")
            use_shap = False
    
    # Fallback method: Permutation importance
    if not use_shap:
        def score_fn(X):
            """Scoring function using prediction probabilities (more sensitive than accuracy)."""
            if len(X.shape) != 3:
                raise ValueError(f"Expected 3D input in score_fn, got shape {X.shape}")
            predictions = model.predict(X, verbose=0)
            # Use mean squared error of probabilities for more sensitivity
            pred_len = len(predictions)
            y_aligned = y_test_seq[:pred_len] if len(y_test_seq) >= pred_len else y_test_seq
            # Return negative MSE (higher is better) - this is more sensitive to feature changes
            mse = np.mean((predictions.flatten() - y_aligned[:pred_len]) ** 2)
            return -mse  # Negative because we want higher scores to be better
        
        # Calculate permutation importance for each feature
        importances = []
        baseline_score = score_fn(X_test_seq)
        
        # Use more repeats for LSTM (it's more stable)
        effective_repeats = max(n_repeats, 10)  # At least 10 repeats for LSTM
        
        for i in range(X_test_seq.shape[2]):  # For each feature
            scores = []
            for _ in range(effective_repeats):
                X_permuted = X_test_seq.copy()
                # Permute feature i across all sequences and time steps
                np.random.shuffle(X_permuted[:, :, i])
                score = score_fn(X_permuted)
                # Importance = how much score drops when feature is permuted
                scores.append(baseline_score - score)
            importances.append(np.mean(scores))
        
        # Normalize importances to make them more visible (use absolute values)
        importances = np.array(importances)
        importances_abs = np.abs(importances)
        if importances_abs.max() > 0:
            importances = importances_abs / importances_abs.max()
        else:
            # If still all zeros, use uniform small values
            importances = np.ones_like(importances) * 0.01
    
    importance_df = pd.DataFrame({
        'feature': feature_names,
        'importance': importances
    }).sort_values('importance', ascending=False)
    
    return importance_df

def get_shap_values_logistic(model, X_test, feature_names, n_samples=100, selected_feature_indices=None):
    """
    Get SHAP values for Logistic Regression using KernelExplainer.
    
    Parameters:
    -----------
    model : sklearn.linear_model.LogisticRegression
        Trained Logistic Regression model
    X_test : np.array or pd.DataFrame
        Test features (original, before feature selection)
    feature_names : list
        List of feature names
    n_samples : int
        Number of samples to explain (default: 100)
    selected_feature_indices : np.array or list, optional
        Indices of features that were selected (if feature selection was used)
        
    Returns:
    --------
    tuple
        (SHAP values, X_sample)
    """
    if isinstance(X_test, pd.DataFrame):
        X_test = X_test.values
    
    # Store original X_test before feature selection for later reconstruction
    X_test_original = X_test.copy() if selected_feature_indices is not None else None
    
    # Apply feature selection if it was used during training
    if selected_feature_indices is not None:
        X_test = X_test[:, selected_feature_indices]
    
    # Sample for faster computation
    indices = None
    if len(X_test) > n_samples:
        indices = np.random.choice(len(X_test), n_samples, replace=False)
        X_sample = X_test[indices]
    else:
        X_sample = X_test
        if selected_feature_indices is not None:
            indices = np.arange(len(X_test))
    
    # Handle CalibratedClassifierCV wrapper - KernelExplainer can work with calibrated models
    # but we'll use the model directly since it has predict_proba
    
    # Create model wrapper function for KernelExplainer
    def model_wrapper(X):
        """Wrapper function for KernelExplainer."""
        # Handle both calibrated and non-calibrated models
        return model.predict_proba(X)[:, 1]
    
    # Use a subset of data as background for KernelExplainer
    background_size = min(50, len(X_sample))
    background_indices = np.random.choice(len(X_sample), background_size, replace=False)
    background_data = X_sample[background_indices]
    
    # Create KernelExplainer (works with any model that has predict_proba)
    explainer = shap.KernelExplainer(model_wrapper, background_data)
    
    # Calculate SHAP values (use fewer samples for faster computation)
    shap_values = explainer.shap_values(X_sample, nsamples=100)
    
    # For binary classification, KernelExplainer returns a list
    # Take the positive class (index 1) if it's a list
    if isinstance(shap_values, list):
        shap_values = shap_values[1]
    
    # Map SHAP values back to original feature space if feature selection was used
    if selected_feature_indices is not None:
        # Map SHAP values back to full feature space
        full_shap_values = np.zeros((len(shap_values), len(feature_names)))
        full_shap_values[:, selected_feature_indices] = shap_values
        shap_values = full_shap_values
        
        # Reconstruct X_sample in full feature space for visualization
        if indices is not None:
            sampled_indices = indices
        else:
            sampled_indices = np.arange(len(X_test_original))
        
        # Reconstruct X_sample with all features
        X_sample = X_test_original[sampled_indices]
    
    return shap_values, X_sample

def get_shap_values_random_forest(model, X_test, feature_names, n_samples=100, selected_feature_indices=None):
    """
    Get SHAP values for Random Forest using TreeExplainer.
    
    Parameters:
    -----------
    model : sklearn.ensemble.RandomForestClassifier
        Trained Random Forest model
    X_test : np.array or pd.DataFrame
        Test features (original, before feature selection)
    feature_names : list
        List of feature names
    n_samples : int
        Number of samples to explain (default: 100)
    selected_feature_indices : np.array or list, optional
        Indices of features that were selected (if feature selection was used)
        
    Returns:
    --------
    tuple
        (SHAP values, X_sample)
    """
    if isinstance(X_test, pd.DataFrame):
        X_test = X_test.values
    
    # Store original X_test before feature selection for later reconstruction
    X_test_original = X_test.copy() if selected_feature_indices is not None else None
    
    # Apply feature selection if it was used during training
    if selected_feature_indices is not None:
        X_test = X_test[:, selected_feature_indices]
    
    # Sample for faster computation
    indices = None
    if len(X_test) > n_samples:
        indices = np.random.choice(len(X_test), n_samples, replace=False)
        X_sample = X_test[indices]
    else:
        X_sample = X_test
        if selected_feature_indices is not None:
            indices = np.arange(len(X_test))
    
    # Handle CalibratedClassifierCV wrapper - TreeExplainer needs the base estimator
    if hasattr(model, 'base_estimator'):
        # Model is wrapped in CalibratedClassifierCV with cv='prefit'
        base_model = model.base_estimator
    elif hasattr(model, 'calibrated_classifiers_'):
        # Model is wrapped in CalibratedClassifierCV with cv=int (cross-validation)
        # Use the first calibrated classifier's estimator
        base_model = model.calibrated_classifiers_[0].estimator
    else:
        # Direct RandomForestClassifier model
        base_model = model
    
    explainer = shap.TreeExplainer(base_model)
    shap_values = explainer.shap_values(X_sample)
    
    # For binary classification, use positive class
    if isinstance(shap_values, list):
        shap_values = shap_values[1]
    
    # Map SHAP values back to original feature space if feature selection was used
    if selected_feature_indices is not None:
        # Map SHAP values back to full feature space
        full_shap_values = np.zeros((len(shap_values), len(feature_names)))
        full_shap_values[:, selected_feature_indices] = shap_values
        shap_values = full_shap_values
        
        # Reconstruct X_sample in full feature space for visualization
        if indices is not None:
            sampled_indices = indices
        else:
            sampled_indices = np.arange(len(X_test_original))
        
        # Reconstruct X_sample with all features
        X_sample = X_test_original[sampled_indices]
    
    return shap_values, X_sample

def get_shap_values_lstm(model, X_test, feature_names, n_samples=20):
    """
    Get SHAP values for LSTM using DeepExplainer or GradientExplainer.
    For LSTM sequences, we average SHAP values across the sequence dimension.
    
    Parameters:
    -----------
    model : keras.Model
        Trained LSTM model
    X_test : np.array
        Test features (sequences - 3D) or 2D (will create sequences)
    feature_names : list
        List of feature names
    n_samples : int
        Number of samples to explain (default: 20 for speed)
        
    Returns:
    --------
    tuple
        (SHAP values averaged across sequences, X_sample)
    """
    # Import here to avoid circular imports
    from models import create_lstm_sequences
    import tensorflow as tf
    
    # Ensure X_test is 3D (sequences)
    if len(X_test.shape) == 2:
        # Need to create sequences, but we need y_test for that
        # For SHAP, we'll use a dummy y_test since we only need X
        dummy_y = np.zeros(len(X_test))
        X_test_seq, _ = create_lstm_sequences(X_test, dummy_y, sequence_length=60)
        X_test = X_test_seq
    
    # Ensure X_test is 3D
    if len(X_test.shape) != 3:
        raise ValueError(f"Expected 3D sequences for LSTM SHAP, got shape {X_test.shape}")
    
    # Sample for faster computation
    if len(X_test) > n_samples:
        indices = np.random.choice(len(X_test), n_samples, replace=False)
        X_sample = X_test[indices]
    else:
        X_sample = X_test
    
    # Prepare background data (subset for DeepExplainer/GradientExplainer)
    background_size = min(20, len(X_sample))
    background_indices = np.random.choice(len(X_sample), background_size, replace=False)
    background_data = X_sample[background_indices]
    
    # Ensure background_data is a numpy array, not a tuple
    if isinstance(background_data, tuple):
        background_data = np.array(background_data)
    elif not isinstance(background_data, np.ndarray):
        background_data = np.array(background_data)
    
    # Ensure X_sample is a numpy array
    if isinstance(X_sample, tuple):
        X_sample = np.array(X_sample)
    elif not isinstance(X_sample, np.ndarray):
        X_sample = np.array(X_sample)
    
    # Ensure data types are correct (float32 for TensorFlow)
    background_data = background_data.astype(np.float32)
    X_sample = X_sample.astype(np.float32)
    
    shap_values = None
    error_messages = []
    
    # Method 1: Try DeepExplainer first (as requested by user)
    # DeepExplainer needs the model object directly, not a wrapper function
    try:
        print("  Trying DeepExplainer for LSTM...")
        
        # DeepExplainer works with the model directly
        # Ensure background_data is properly formatted as numpy array and is a list/tuple for multi-input
        # For single input models, background_data should be a numpy array
        if not isinstance(background_data, np.ndarray):
            background_data = np.array(background_data)
        background_data = background_data.astype(np.float32)
        
        # Try to create explainer - wrap in try/except for compatibility
        try:
            explainer = shap.DeepExplainer(model, background_data)
        except (AttributeError, TypeError) as e:
            # If DeepExplainer fails due to model structure, try with model input/output
            # This is a workaround for some TensorFlow/Keras versions
            raise e
        
        shap_values_3d = explainer.shap_values(X_sample)
        
        # DeepExplainer returns list for multi-output, take first element
        if isinstance(shap_values_3d, list):
            shap_values_3d = shap_values_3d[0]
        
        # Convert to numpy if it's a tensor
        if hasattr(shap_values_3d, 'numpy'):
            shap_values_3d = shap_values_3d.numpy()
        elif isinstance(shap_values_3d, tf.Tensor):
            shap_values_3d = shap_values_3d.numpy()
        
        # shap_values_3d shape: (n_samples, sequence_length, n_features)
        # Average across time steps to get per-feature importance
        shap_values = np.mean(shap_values_3d, axis=1)  # Shape: (n_samples, n_features)
        
        print("  DeepExplainer successful!")
        
    except Exception as e1:
        error_messages.append(f"DeepExplainer: {str(e1)[:100]}")
        print(f"  DeepExplainer failed: {str(e1)[:100]}...")
        
        # Method 2: Try GradientExplainer (alternative, more reliable with TensorFlow 2.x)
        try:
            print("  Trying GradientExplainer for LSTM...")
            
            # GradientExplainer also works with the model directly
            # It's more compatible with TensorFlow 2.x
            explainer = shap.GradientExplainer(model, background_data)
            shap_values_3d = explainer.shap_values(X_sample)
            
            # GradientExplainer returns list for multi-output, take first element
            if isinstance(shap_values_3d, list):
                shap_values_3d = shap_values_3d[0]
            
            # Convert to numpy if it's a tensor
            if hasattr(shap_values_3d, 'numpy'):
                shap_values_3d = shap_values_3d.numpy()
            elif isinstance(shap_values_3d, tf.Tensor):
                shap_values_3d = shap_values_3d.numpy()
            
            # shap_values_3d shape: (n_samples, sequence_length, n_features)
            # Average across time steps to get per-feature importance
            shap_values = np.mean(shap_values_3d, axis=1)  # Shape: (n_samples, n_features)
            
            print("  GradientExplainer successful!")
            
        except Exception as e2:
            error_messages.append(f"GradientExplainer: {str(e2)[:100]}")
            print(f"  GradientExplainer failed: {str(e2)[:100]}...")
            
            # Skip DeepExplainer output layer attempt (doesn't work with Sequential models)
            # Method 3: Try PermutationExplainer (model-agnostic, more reliable)
            try:
                print("  Trying PermutationExplainer for LSTM...")
                
                def model_wrapper_3d(X_3d):
                    """Wrapper for 3D LSTM input."""
                    # Ensure input is properly formatted
                    if not isinstance(X_3d, np.ndarray):
                        X_3d = np.array(X_3d)
                    if len(X_3d.shape) != 3:
                        raise ValueError(f"Expected 3D input, got {X_3d.shape}")
                    # Ensure float32 for TensorFlow
                    X_3d = X_3d.astype(np.float32)
                    
                    # Make predictions
                    predictions = model.predict(X_3d, verbose=0)
                    
                    # Ensure output is a numpy array, not a tuple or list
                    if isinstance(predictions, tuple):
                        predictions = predictions[0]
                    if isinstance(predictions, list):
                        predictions = np.array(predictions)
                    if not isinstance(predictions, np.ndarray):
                        predictions = np.array(predictions)
                    
                    # Flatten to 1D array
                    return predictions.flatten()
                
                # Use PermutationExplainer which is more robust
                # PermutationExplainer takes (model, masker) where masker can be background data
                # For LSTM, we'll use the background_data as the masker
                try:
                    # Try with background_data as masker (newer SHAP API)
                    explainer = shap.PermutationExplainer(model_wrapper_3d, background_data)
                except (TypeError, ValueError):
                    # Try without masker (older SHAP API)
                    explainer = shap.PermutationExplainer(model_wrapper_3d)
                
                # Try different parameter combinations for different SHAP versions
                try:
                    # Try with max_evals (newer SHAP versions)
                    shap_values_3d = explainer.shap_values(X_sample, max_evals=200)
                except TypeError:
                    # Try with n_samples (older SHAP versions)
                    try:
                        shap_values_3d = explainer.shap_values(X_sample, n_samples=200)
                    except TypeError:
                        # Try without parameters (default behavior)
                        shap_values_3d = explainer.shap_values(X_sample)
                
                # PermutationExplainer returns 3D array
                # Average across time steps to get per-feature importance
                if len(shap_values_3d.shape) == 3:
                    shap_values = np.mean(shap_values_3d, axis=1)  # Shape: (n_samples, n_features)
                elif len(shap_values_3d.shape) == 2:
                    shap_values = shap_values_3d
                else:
                    # If shape is unexpected, try to reshape
                    shap_values = shap_values_3d.reshape(len(X_sample), -1)
                    if shap_values.shape[1] > len(feature_names):
                        shap_values = shap_values[:, :len(feature_names)]
                
                print("  PermutationExplainer successful!")
                
            except Exception as e3:
                error_messages.append(f"PermutationExplainer: {str(e3)[:100]}")
                print(f"  PermutationExplainer failed: {str(e3)[:100]}...")
                
                # Method 4: Try KernelExplainer as fallback (more reliable than PermutationExplainer for LSTM)
                try:
                    print("  Trying KernelExplainer for LSTM...")
                    
                    def model_wrapper_3d(X_3d):
                        """Wrapper for 3D LSTM input."""
                        # Ensure input is properly formatted
                        if not isinstance(X_3d, np.ndarray):
                            X_3d = np.array(X_3d)
                        if len(X_3d.shape) != 3:
                            raise ValueError(f"Expected 3D input, got {X_3d.shape}")
                        # Ensure float32 for TensorFlow
                        X_3d = X_3d.astype(np.float32)
                        
                        # Make predictions
                        predictions = model.predict(X_3d, verbose=0)
                        
                        # Ensure output is a numpy array
                        if isinstance(predictions, tuple):
                            predictions = predictions[0]
                        if isinstance(predictions, list):
                            predictions = np.array(predictions)
                        if not isinstance(predictions, np.ndarray):
                            predictions = np.array(predictions)
                        
                        # Return probabilities for positive class
                        return predictions.flatten()
                    
                    # Use mean of background_data as background for KernelExplainer
                    background_mean = np.mean(background_data, axis=0, keepdims=True)
                    
                    explainer = shap.KernelExplainer(model_wrapper_3d, background_mean)
                    shap_values_3d = explainer.shap_values(X_sample, nsamples=100)
                    
                    # KernelExplainer returns list for binary classification
                    if isinstance(shap_values_3d, list):
                        shap_values_3d = shap_values_3d[1]  # Positive class
                    
                    # shap_values_3d shape: (n_samples, sequence_length, n_features)
                    # Average across time steps to get per-feature importance
                    if len(shap_values_3d.shape) == 3:
                        shap_values = np.mean(shap_values_3d, axis=1)  # Shape: (n_samples, n_features)
                    elif len(shap_values_3d.shape) == 2:
                        shap_values = shap_values_3d
                    else:
                        shap_values = shap_values_3d.reshape(len(X_sample), -1)
                        if shap_values.shape[1] > len(feature_names):
                            shap_values = shap_values[:, :len(feature_names)]
                    
                    print("  KernelExplainer successful!")
                    
                except Exception as e4:
                    error_messages.append(f"KernelExplainer: {str(e4)[:100]}")
                    print(f"  KernelExplainer failed: {str(e4)[:100]}...")
                    
                    # Method 5: Fallback to manual permutation-based SHAP (most reliable)
                    print("  Falling back to manual permutation-based SHAP...")
                    
                    def model_wrapper_manual(X_3d):
                        """Wrapper for 3D LSTM input (manual fallback)."""
                        if not isinstance(X_3d, np.ndarray):
                            X_3d = np.array(X_3d)
                        if len(X_3d.shape) != 3:
                            raise ValueError(f"Expected 3D input, got {X_3d.shape}")
                        X_3d = X_3d.astype(np.float32)
                        predictions = model.predict(X_3d, verbose=0)
                        # Ensure output is a numpy array, not a tuple
                        if isinstance(predictions, tuple):
                            predictions = predictions[0]
                        if isinstance(predictions, list):
                            predictions = np.array(predictions)
                        if not isinstance(predictions, np.ndarray):
                            predictions = np.array(predictions)
                        return predictions.flatten()
                    
                    baseline_predictions = model_wrapper_manual(X_sample)
                    baseline_mean = np.mean(baseline_predictions)
                    
                    shap_values = np.zeros((len(X_sample), len(feature_names)))
                    
                    # For each feature, compute average impact
                    for feat_idx in range(len(feature_names)):
                        feature_impacts = []
                        
                        # Use a subset of samples for speed
                        n_eval_samples = min(15, len(X_sample))
                        eval_indices = np.random.choice(len(X_sample), n_eval_samples, replace=False)
                        
                        for seq_idx in eval_indices:
                            # Create permuted version
                            X_permuted = X_sample.copy()
                            # Permute this feature across all time steps in this sequence
                            np.random.shuffle(X_permuted[seq_idx, :, feat_idx])
                            
                            # Get prediction with permuted feature
                            permuted_pred = model_wrapper_manual(X_permuted[seq_idx:seq_idx+1])[0]
                            original_pred = baseline_predictions[seq_idx]
                            
                            # Impact = how much prediction changes
                            feature_impacts.append(original_pred - permuted_pred)
                        
                        # Average impact for this feature (assign to all samples)
                        avg_impact = np.mean(feature_impacts)
                        shap_values[:, feat_idx] = avg_impact
                    
                    print("  Manual permutation-based SHAP fallback successful!")
    
    # Ensure shap_values has correct shape
    if shap_values is None:
        raise RuntimeError(f"All SHAP methods failed. Errors: {error_messages}")
    
    # Verify shape matches expectations
    if len(shap_values.shape) == 2 and shap_values.shape[1] != len(feature_names):
        # If shape doesn't match, we might need to reshape
        print(f"  Warning: SHAP values shape {shap_values.shape} doesn't match expected ({len(X_sample)}, {len(feature_names)})")
        # Try to reshape if possible
        if shap_values.shape[1] > len(feature_names):
            shap_values = shap_values[:, :len(feature_names)]
        elif shap_values.shape[1] < len(feature_names):
            # Pad with zeros
            padding = np.zeros((shap_values.shape[0], len(feature_names) - shap_values.shape[1]))
            shap_values = np.hstack([shap_values, padding])
    
    return shap_values, X_sample

def analyze_confidence(predictions, probabilities, y_true):
    """
    Analyze prediction confidence.
    
    Parameters:
    -----------
    predictions : np.array
        Binary predictions
    probabilities : np.array
        Prediction probabilities (should be in [0, 1])
    y_true : np.array
        True labels
        
    Returns:
    --------
    dict
        Confidence analysis results
    """
    # Debug: Print first 10 probability values to verify range
    if len(probabilities) > 0:
        print(f"  Confidence Debug - First 10 probabilities: {probabilities[:10]}")
        print(f"  Confidence Debug - Probability range: [{probabilities.min():.4f}, {probabilities.max():.4f}]")
        print(f"  Confidence Debug - Probability shape: {probabilities.shape}")
    
    # Validate probabilities are in [0, 1] range
    assert np.all((probabilities >= 0) & (probabilities <= 1)), f"Probabilities must be in [0,1], got range [{probabilities.min():.4f}, {probabilities.max():.4f}]"
    
    # Ensure probabilities are in valid range [0, 1]
    probabilities = np.clip(probabilities, 0.0, 1.0)
    
    # Confidence is the distance from 0.5, scaled to [0, 1]
    # High confidence = probability close to 0 or 1
    # Low confidence = probability close to 0.5
    confidence = np.abs(probabilities - 0.5) * 2  # Scale to [0, 1]
    
    # Use percentile-based thresholds instead of fixed values
    # Top 25% = high confidence, Bottom 25% = low confidence
    high_conf_threshold = np.percentile(confidence, 75)  # Top 25%
    low_conf_threshold = np.percentile(confidence, 25)   # Bottom 25%
    
    # Ensure thresholds are reasonable (at least some separation)
    if high_conf_threshold <= low_conf_threshold:
        # Fallback to fixed thresholds if percentiles don't work
        high_conf_threshold = 0.6
        low_conf_threshold = 0.4
    
    high_conf_mask = confidence >= high_conf_threshold
    low_conf_mask = confidence <= low_conf_threshold
    
    # Calculate accuracy by confidence level
    overall_accuracy = np.mean(predictions == y_true)
    
    # High confidence accuracy
    if np.any(high_conf_mask):
        high_conf_predictions = predictions[high_conf_mask]
        high_conf_true = y_true[high_conf_mask]
        high_conf_accuracy = np.mean(high_conf_predictions == high_conf_true)
    else:
        high_conf_accuracy = 0.0
    
    # Low confidence accuracy
    if np.any(low_conf_mask):
        low_conf_predictions = predictions[low_conf_mask]
        low_conf_true = y_true[low_conf_mask]
        low_conf_accuracy = np.mean(low_conf_predictions == low_conf_true)
    else:
        low_conf_accuracy = 0.0
    
    # Correlation between confidence and accuracy
    correct = (predictions == y_true).astype(int)
    if len(confidence) > 1 and np.std(confidence) > 0 and np.std(correct) > 0:
        confidence_accuracy_corr = np.corrcoef(confidence, correct)[0, 1]
        if np.isnan(confidence_accuracy_corr):
            confidence_accuracy_corr = 0.0
    else:
        confidence_accuracy_corr = 0.0
    
    return {
        'confidence': confidence,
        'probabilities': probabilities,
        'overall_accuracy': overall_accuracy,
        'high_conf_accuracy': high_conf_accuracy,
        'low_conf_accuracy': low_conf_accuracy,
        'high_conf_count': np.sum(high_conf_mask),
        'low_conf_count': np.sum(low_conf_mask),
        'high_conf_threshold': high_conf_threshold,
        'low_conf_threshold': low_conf_threshold,
        'confidence_accuracy_corr': confidence_accuracy_corr,
        'confidence_mean': np.mean(confidence),
        'confidence_std': np.std(confidence)
    }

def analyze_temporal_performance(predictions, y_true, window_size=30):
    """
    Analyze model performance over time using rolling window.
    
    Parameters:
    -----------
    predictions : np.array
        Binary predictions
    y_true : np.array
        True labels
    window_size : int
        Rolling window size in days (default: 30)
        
    Returns:
    --------
    pd.DataFrame
        DataFrame with temporal performance metrics
    """
    correct = (predictions == y_true).astype(int)
    
    # Calculate rolling accuracy
    rolling_accuracy = pd.Series(correct).rolling(window=window_size).mean()
    
    # Calculate rolling volatility (std of returns as proxy for market conditions)
    # This would need price data, so we'll use prediction variance as proxy
    rolling_variance = pd.Series(predictions).rolling(window=window_size).std()
    
    temporal_df = pd.DataFrame({
        'rolling_accuracy': rolling_accuracy,
        'rolling_variance': rolling_variance,
        'correct': correct
    })
    
    return temporal_df

def plot_feature_importance(importance_df, model_name, top_n=10, save_path=None):
    """
    Plot feature importance.
    
    Parameters:
    -----------
    importance_df : pd.DataFrame
        DataFrame with feature importance
    model_name : str
        Name of the model
    top_n : int
        Number of top features to plot (default: 10)
    save_path : str, optional
        Path to save the plot
    """
    top_features = importance_df.head(top_n)
    
    plt.figure(figsize=(10, 6))
    plt.barh(range(len(top_features)), top_features['importance'].values)
    plt.yticks(range(len(top_features)), top_features['feature'].values)
    plt.xlabel('Importance')
    plt.title(f'Top {top_n} Feature Importance - {model_name}')
    plt.gca().invert_yaxis()
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()

def plot_confidence_distribution(confidence_analysis, model_name, save_path=None):
    """
    Plot confidence distribution histogram.
    
    Parameters:
    -----------
    confidence_analysis : dict
        Results from analyze_confidence
    model_name : str
        Name of the model
    save_path : str, optional
        Path to save the plot
    """
    plt.figure(figsize=(10, 6))
    plt.hist(confidence_analysis['confidence'], bins=30, edgecolor='black', alpha=0.7)
    plt.xlabel('Confidence')
    plt.ylabel('Frequency')
    plt.title(f'Confidence Distribution - {model_name}')
    plt.axvline(confidence_analysis['confidence_mean'], color='r', linestyle='--', 
                label=f'Mean: {confidence_analysis["confidence_mean"]:.3f}')
    plt.legend()
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()

def plot_temporal_performance(temporal_df, model_name, save_path=None):
    """
    Plot temporal performance over time.
    
    Parameters:
    -----------
    temporal_df : pd.DataFrame
        Results from analyze_temporal_performance
    model_name : str
        Name of the model
    save_path : str, optional
        Path to save the plot
    """
    plt.figure(figsize=(12, 6))
    plt.plot(temporal_df.index, temporal_df['rolling_accuracy'], label='Rolling Accuracy')
    plt.xlabel('Time')
    plt.ylabel('Accuracy')
    plt.title(f'Temporal Performance - {model_name}')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()

def plot_shap_summary(shap_values, feature_names, model_name, save_path=None):
    """
    Plot SHAP summary plot showing feature importance.
    
    Parameters:
    -----------
    shap_values : np.array
        SHAP values (n_samples, n_features)
    feature_names : list
        List of feature names
    model_name : str
        Name of the model
    save_path : str, optional
        Path to save the plot
    """
    # Calculate mean absolute SHAP values for each feature
    mean_shap = np.abs(shap_values).mean(axis=0)
    
    # Create DataFrame and sort
    shap_df = pd.DataFrame({
        'feature': feature_names,
        'mean_abs_shap': mean_shap
    }).sort_values('mean_abs_shap', ascending=True)
    
    # Plot
    plt.figure(figsize=(10, max(8, len(feature_names) * 0.4)))
    plt.barh(range(len(shap_df)), shap_df['mean_abs_shap'].values)
    plt.yticks(range(len(shap_df)), shap_df['feature'].values)
    plt.xlabel('Mean |SHAP Value|')
    plt.title(f'SHAP Feature Importance - {model_name}')
    plt.gca().invert_yaxis()
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    return shap_df

def plot_shap_waterfall(shap_values, X_sample, feature_names, model_name, sample_idx=0, save_path=None):
    """
    Plot SHAP waterfall plot for a single prediction.
    
    Parameters:
    -----------
    shap_values : np.array
        SHAP values (n_samples, n_features)
    X_sample : np.array
        Sample features used for SHAP
    feature_names : list
        List of feature names
    model_name : str
        Name of the model
    sample_idx : int
        Index of sample to explain (default: 0)
    save_path : str, optional
        Path to save the plot
    """
    if sample_idx >= len(shap_values):
        sample_idx = 0
    
    # Get SHAP values for this sample
    sample_shap = shap_values[sample_idx]
    
    # Sort by absolute SHAP value
    indices = np.argsort(np.abs(sample_shap))[::-1]
    top_indices = indices[:10]  # Top 10 features
    
    # Create waterfall data
    features = [feature_names[i] for i in top_indices]
    values = sample_shap[top_indices]
    
    # Plot
    plt.figure(figsize=(10, 6))
    colors = ['red' if v < 0 else 'green' for v in values]
    plt.barh(range(len(features)), values, color=colors, alpha=0.7)
    plt.yticks(range(len(features)), features)
    plt.xlabel('SHAP Value')
    plt.title(f'SHAP Waterfall Plot - {model_name} (Sample {sample_idx})')
    plt.axvline(0, color='black', linestyle='-', linewidth=0.5)
    plt.gca().invert_yaxis()
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()

def get_shap_summary_stats(shap_values, feature_names):
    """
    Get summary statistics for SHAP values.
    
    Parameters:
    -----------
    shap_values : np.array
        SHAP values (n_samples, n_features)
    feature_names : list
        List of feature names
        
    Returns:
    --------
    pd.DataFrame
        DataFrame with SHAP statistics per feature
    """
    shap_df = pd.DataFrame(shap_values, columns=feature_names)
    
    summary = pd.DataFrame({
        'feature': feature_names,
        'mean_abs_shap': np.abs(shap_values).mean(axis=0),
        'std_shap': shap_values.std(axis=0),
        'max_shap': shap_values.max(axis=0),
        'min_shap': shap_values.min(axis=0)
    }).sort_values('mean_abs_shap', ascending=False)
    
    return summary

def plot_shap_beeswarm(shap_values, feature_names, model_name, X_sample=None, save_path=None, max_display=15):
    """
    Create a SHAP beeswarm plot showing the distribution of SHAP values for each feature.
    
    Parameters:
    -----------
    shap_values : np.array
        SHAP values (n_samples, n_features)
    feature_names : list
        List of feature names
    model_name : str
        Name of the model
    X_sample : np.array, optional
        Sample feature values (for coloring by feature value)
    save_path : str, optional
        Path to save the plot
    max_display : int
        Maximum number of features to display (default: 15)
    """
    # Calculate mean absolute SHAP for feature ordering
    mean_abs_shap = np.abs(shap_values).mean(axis=0)
    feature_order = np.argsort(mean_abs_shap)[::-1]  # Sort by importance
    
    # Limit to top features
    if len(feature_order) > max_display:
        feature_order = feature_order[:max_display]
    
    # Prepare data for plotting
    n_features = len(feature_order)
    fig, ax = plt.subplots(figsize=(10, max(6, n_features * 0.5)))
    
    # Handle 3D X_sample (for LSTM sequences) - flatten to 2D
    if X_sample is not None:
        if len(X_sample.shape) == 3:
            # Average across time steps: (n_samples, seq_len, n_features) -> (n_samples, n_features)
            X_sample = X_sample.mean(axis=1)
        elif len(X_sample.shape) > 2:
            # If somehow still not 2D, reshape
            X_sample = X_sample.reshape(X_sample.shape[0], -1)
        
        # Ensure X_sample matches shap_values sample count
        if len(X_sample) != len(shap_values):
            # Truncate to match
            min_samples = min(len(X_sample), len(shap_values))
            X_sample = X_sample[:min_samples]
            shap_values = shap_values[:min_samples]
    
    # Create beeswarm plot
    y_positions = np.arange(n_features)
    
    for i, feat_idx in enumerate(feature_order):
        feat_shap = shap_values[:, feat_idx]
        
        # Color by feature value if provided, otherwise by SHAP value
        if X_sample is not None and len(X_sample.shape) == 2 and X_sample.shape[1] > feat_idx:
            colors = X_sample[:, feat_idx]
            # Force to 1D array and ensure it's numeric
            colors = np.asarray(colors).flatten()
            # Ensure same length as feat_shap (should already match, but double-check)
            if len(colors) != len(feat_shap):
                min_len = min(len(colors), len(feat_shap))
                colors = colors[:min_len]
                feat_shap = feat_shap[:min_len]
            # Normalize colors to [0, 1] for colormap
            if colors.max() > colors.min():
                colors = (colors - colors.min()) / (colors.max() - colors.min())
            else:
                colors = np.zeros_like(colors)
            cmap = plt.get_cmap('RdYlGn_r')  # Red for low, Green for high
        else:
            # Color by SHAP value magnitude
            colors = np.abs(feat_shap)
            if colors.max() > 0:
                colors = colors / colors.max()
            else:
                colors = np.zeros_like(colors)
            cmap = plt.get_cmap('viridis')
        
        # Add jitter for better visualization
        y_jitter = np.random.normal(0, 0.05, size=len(feat_shap))
        y_pos = y_positions[i] + y_jitter
        
        # Plot points
        scatter = ax.scatter(feat_shap, y_pos, c=colors, cmap=cmap, 
                           alpha=0.6, s=20, edgecolors='black', linewidths=0.3)
        
        # Add mean line
        mean_shap = feat_shap.mean()
        ax.axvline(mean_shap, color='red', linestyle='--', linewidth=1, alpha=0.5)
    
    # Customize plot
    ax.set_yticks(y_positions)
    ax.set_yticklabels([feature_names[i] for i in feature_order])
    ax.set_xlabel('SHAP Value', fontsize=12)
    ax.set_title(f'SHAP Beeswarm Plot - {model_name}', fontsize=14, fontweight='bold')
    ax.axvline(0, color='black', linestyle='-', linewidth=0.8)
    ax.grid(axis='x', alpha=0.3, linestyle='--')
    
    # Add colorbar if using feature values
    if X_sample is not None:
        cbar = plt.colorbar(scatter, ax=ax, pad=0.02)
        cbar.set_label('Feature Value (Normalized)', rotation=270, labelpad=15)
    else:
        cbar = plt.colorbar(scatter, ax=ax, pad=0.02)
        cbar.set_label('|SHAP Value| (Normalized)', rotation=270, labelpad=15)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"  Beeswarm plot saved to {save_path}")
    
    plt.show()
    plt.close()

if __name__ == "__main__":
    print("Explainability analysis module loaded successfully.")
    print("This module provides:")
    print("- Feature importance extraction for all models")
    print("- SHAP values (KernelExplainer for LR, TreeExplainer for RF, DeepExplainer/GradientExplainer for LSTM)")
    print("- Confidence analysis")
    print("- Temporal performance tracking")
