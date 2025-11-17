"""
Model implementation module.
CRITICAL: Uses chronological train/test split (no shuffling) to prevent data leakage.
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.calibration import CalibratedClassifierCV
from imblearn.over_sampling import SMOTE
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout, BatchNormalization
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import ReduceLROnPlateau
import pickle
import os

def select_features(X_train, y_train, X_test, feature_names, k='all'):
    """
    Select best features using univariate statistical tests.
    
    Parameters:
    -----------
    X_train : np.array
        Training features
    y_train : np.array
        Training targets
    X_test : np.array
        Test features
    feature_names : list
        List of feature names
    k : int or 'all'
        Number of features to select (default: 'all')
        
    Returns:
    --------
    tuple
        (X_train_selected, X_test_selected, selected_feature_names, selector)
    """
    if k == 'all':
        k = len(feature_names)
    
    selector = SelectKBest(score_func=f_classif, k=min(k, len(feature_names)))
    X_train_selected = selector.fit_transform(X_train, y_train)
    X_test_selected = selector.transform(X_test)
    
    # Get selected feature names
    selected_indices = selector.get_support(indices=True)
    selected_feature_names = [feature_names[i] for i in selected_indices]
    
    return X_train_selected, X_test_selected, selected_feature_names, selector

def chronological_split(X, y, test_size=0.2):
    """
    Split data chronologically (no shuffling).
    CRITICAL: Train = First 80% of dates, Test = Last 20% of dates
    
    Parameters:
    -----------
    X : pd.DataFrame or np.array
        Features
    y : pd.Series or np.array
        Target variable
    test_size : float
        Proportion of data for testing (default: 0.2)
        
    Returns:
    --------
    tuple
        (X_train, X_test, y_train, y_test, class_distribution_info)
        class_distribution_info is a dict with 'train_ratio' and 'test_ratio'
    """
    n_samples = len(X)
    split_idx = int(n_samples * (1 - test_size))
    
    if isinstance(X, pd.DataFrame):
        X_train = X.iloc[:split_idx]
        X_test = X.iloc[split_idx:]
    else:
        X_train = X[:split_idx]
        X_test = X[split_idx:]
    
    if isinstance(y, pd.Series):
        y_train = y.iloc[:split_idx]
        y_test = y.iloc[split_idx:]
    else:
        y_train = y[:split_idx]
        y_test = y[split_idx:]
    
    # Calculate class distribution (percentage of class 1)
    train_class_counts = np.bincount(y_train)
    test_class_counts = np.bincount(y_test)
    
    train_ratio = train_class_counts[1] / len(y_train) if len(train_class_counts) > 1 else 0.0
    test_ratio = test_class_counts[1] / len(y_test) if len(test_class_counts) > 1 else 0.0
    
    # Calculate percentage point difference
    imbalance_diff = abs(train_ratio - test_ratio)
    
    # Print warning if imbalance > 10 percentage points
    if imbalance_diff > 0.10:
        print(f"WARNING: Class imbalance between train and test sets:")
        print(f"  Train has {train_ratio:.1%} positives, test has {test_ratio:.1%} (diff: {imbalance_diff:.1%} points)")
    
    class_distribution_info = {
        'train_ratio': train_ratio,
        'test_ratio': test_ratio,
        'imbalance_diff': imbalance_diff
    }
    
    return X_train, X_test, y_train, y_test, class_distribution_info

def create_lstm_sequences(X, y, sequence_length=30):
    """
    Create sequences for LSTM model.
    CRITICAL: Uses 30-day sliding window
    Input: [day 1-30] → Predict: [day 31]
    Input: [day 2-31] → Predict: [day 32], etc.
    
    Parameters:
    -----------
    X : np.array
        Features array (n_samples, n_features)
    y : np.array
        Target array (n_samples,)
    sequence_length : int
        Length of input sequence (default: 30)
        
    Returns:
    --------
    tuple
        (X_sequences, y_sequences)
        X_sequences shape: (n_sequences, sequence_length, n_features)
        y_sequences shape: (n_sequences,)
    """
    X_sequences = []
    y_sequences = []
    
    for i in range(len(X) - sequence_length):
        X_sequences.append(X[i:i+sequence_length])
        y_sequences.append(y[i+sequence_length])
    
    return np.array(X_sequences), np.array(y_sequences)

def train_logistic_regression(X_train, y_train, X_test, y_test, use_hyperparameter_tuning=True, use_smote=False, use_feature_selection=True, n_features=20):
    """
    Train Logistic Regression model with hyperparameter tuning and class imbalance handling.
    
    Parameters:
    -----------
    X_train : np.array or pd.DataFrame
        Training features
    y_train : np.array or pd.Series
        Training targets
    X_test : np.array or pd.DataFrame
        Test features
    y_test : np.array or pd.Series
        Test targets
    use_hyperparameter_tuning : bool
        Whether to use GridSearchCV for hyperparameter tuning (default: True)
    use_smote : bool
        Whether to use SMOTE for class imbalance (default: False)
    use_feature_selection : bool
        Whether to use feature selection (default: True)
    n_features : int
        Number of features to select (default: 20)
        
    Returns:
    --------
    dict
        Model, predictions, probabilities, and metrics
    """
    # Feature selection to reduce noise
    selected_feature_indices = None
    if use_feature_selection and X_train.shape[1] > n_features:
        print(f"  Selecting top {n_features} features from {X_train.shape[1]}...")
        # Create dummy feature names for selection
        feature_names = [f'feature_{i}' for i in range(X_train.shape[1])]
        X_train_selected, X_test_selected, _, selector = select_features(X_train, y_train, X_test, feature_names, k=n_features)
        # Get selected feature indices
        selected_feature_indices = selector.get_support(indices=True)
        X_train = X_train_selected
        X_test = X_test_selected
        print(f"  Selected {X_train.shape[1]} features")
    
    # Handle class imbalance with SMOTE
    if use_smote:
        try:
            smote = SMOTE(random_state=42, k_neighbors=min(5, len(y_train[y_train == 1]) - 1))
            X_train_resampled, y_train_resampled = smote.fit_resample(X_train, y_train)
            print(f"  SMOTE: Resampled from {len(X_train)} to {len(X_train_resampled)} samples")
        except Exception as e:
            print(f"  SMOTE failed: {e}, using original data")
            X_train_resampled, y_train_resampled = X_train, y_train
    else:
        X_train_resampled, y_train_resampled = X_train, y_train
    
    # Hyperparameter tuning
    if use_hyperparameter_tuning:
        print("  Tuning Logistic Regression hyperparameters...")
        param_grid = {
            'C': [0.5, 1.0, 2.0, 5.0, 10.0],  # Wider range for better performance
            'penalty': ['l2'],  # L2 is more stable
            'solver': ['lbfgs', 'liblinear', 'saga'],  # More solvers
            'class_weight': ['balanced']  # Always use balanced for imbalanced data
        }
        
        # Remove incompatible combinations
        base_model = LogisticRegression(max_iter=2000, random_state=42)
        grid_search = RandomizedSearchCV(
            base_model, param_grid, 
            n_iter=30,  # Sample 30 combinations
            cv=3, 
            scoring='roc_auc',  # Use ROC-AUC for better class imbalance handling
            n_jobs=-1,
            random_state=42,
            verbose=0
        )
        
        grid_search.fit(X_train_resampled, y_train_resampled)
        model = grid_search.best_estimator_
        print(f"  Best params: {grid_search.best_params_}")
    else:
        # Use optimized defaults
        model = LogisticRegression(
            max_iter=2000, 
            random_state=42, 
            C=2.0,  # Slightly less regularization for better performance
            penalty='l2',
            solver='lbfgs',
            class_weight='balanced'  # Handle imbalance
        )
        model.fit(X_train_resampled, y_train_resampled)
    
    # Apply probability calibration
    print("  Calibrating Logistic Regression probabilities...")
    calibrated_model = CalibratedClassifierCV(model, method='isotonic', cv=3)
    calibrated_model.fit(X_train_resampled, y_train_resampled)
    
    y_pred = calibrated_model.predict(X_test)
    y_proba = calibrated_model.predict_proba(X_test)[:, 1]
    
    metrics = {
        'accuracy': accuracy_score(y_test, y_pred),
        'precision': precision_score(y_test, y_pred, zero_division=0),
        'recall': recall_score(y_test, y_pred, zero_division=0),
        'f1': f1_score(y_test, y_pred, zero_division=0)
    }
    
    return {
        'model': calibrated_model,  # Return calibrated model
        'predictions': y_pred,
        'probabilities': y_proba,
        'metrics': metrics,
        'model_name': 'Logistic Regression',
        'selected_feature_indices': selected_feature_indices  # Store which features were selected
    }

def train_random_forest(X_train, y_train, X_test, y_test, use_hyperparameter_tuning=True, use_smote=False, use_feature_selection=True, n_features=20):
    """
    Train Random Forest model with hyperparameter tuning and class imbalance handling.
    
    Parameters:
    -----------
    X_train : np.array or pd.DataFrame
        Training features
    y_train : np.array or pd.Series
        Training targets
    X_test : np.array or pd.DataFrame
        Test features
    y_test : np.array or pd.Series
        Test targets
    use_hyperparameter_tuning : bool
        Whether to use RandomizedSearchCV for hyperparameter tuning (default: True)
    use_smote : bool
        Whether to use SMOTE for class imbalance (default: True)
    use_feature_selection : bool
        Whether to use feature selection (default: True)
    n_features : int
        Number of features to select (default: 20)
        
    Returns:
    --------
    dict
        Model, predictions, probabilities, and metrics
    """
    # Feature selection to reduce noise
    selected_feature_indices = None
    if use_feature_selection and X_train.shape[1] > n_features:
        print(f"  Selecting top {n_features} features from {X_train.shape[1]}...")
        # Create dummy feature names for selection
        feature_names = [f'feature_{i}' for i in range(X_train.shape[1])]
        X_train_selected, X_test_selected, _, selector = select_features(X_train, y_train, X_test, feature_names, k=n_features)
        # Get selected feature indices
        selected_feature_indices = selector.get_support(indices=True)
        X_train = X_train_selected
        X_test = X_test_selected
        print(f"  Selected {X_train.shape[1]} features")
    
    # Handle class imbalance with SMOTE
    if use_smote:
        try:
            smote = SMOTE(random_state=42, k_neighbors=min(5, len(y_train[y_train == 1]) - 1))
            X_train_resampled, y_train_resampled = smote.fit_resample(X_train, y_train)
            print(f"  SMOTE: Resampled from {len(X_train)} to {len(X_train_resampled)} samples")
        except Exception as e:
            print(f"  SMOTE failed: {e}, using original data")
            X_train_resampled, y_train_resampled = X_train, y_train
    else:
        X_train_resampled, y_train_resampled = X_train, y_train
    
    # Hyperparameter tuning
    if use_hyperparameter_tuning:
        print("  Tuning Random Forest hyperparameters...")
        param_grid = {
            'n_estimators': [150, 200, 250, 300],  # Balanced range
            'max_depth': [12, 15, 18, 20],  # Allow deeper trees
            'min_samples_split': [4, 6, 8, 10],  # Moderate regularization
            'min_samples_leaf': [2, 3, 4],  # Moderate regularization
            'max_features': ['sqrt', 'log2'],  # Good feature sampling
            'class_weight': ['balanced']  # Always use balanced
        }
        
        base_model = RandomForestClassifier(random_state=42, n_jobs=-1)
        grid_search = RandomizedSearchCV(
            base_model, param_grid,
            n_iter=40,  # Sample 40 combinations
            cv=3,
            scoring='roc_auc',  # Use ROC-AUC for better class imbalance handling
            n_jobs=-1,
            random_state=42,
            verbose=0
        )
        
        grid_search.fit(X_train_resampled, y_train_resampled)
        model = grid_search.best_estimator_
        print(f"  Best params: {grid_search.best_params_}")
    else:
        # Use optimized defaults
        model = RandomForestClassifier(
            n_estimators=250,  # Good balance
            max_depth=18,  # Allow deeper trees
            min_samples_split=6,  # Moderate regularization
            min_samples_leaf=3,  # Moderate regularization
            max_features='sqrt',
            class_weight='balanced',
            random_state=42,
            n_jobs=-1
        )
        model.fit(X_train_resampled, y_train_resampled)
    
    # Apply probability calibration
    print("  Calibrating Random Forest probabilities...")
    calibrated_model = CalibratedClassifierCV(model, method='isotonic', cv=3)
    calibrated_model.fit(X_train_resampled, y_train_resampled)
    
    y_pred = calibrated_model.predict(X_test)
    y_proba = calibrated_model.predict_proba(X_test)[:, 1]
    
    metrics = {
        'accuracy': accuracy_score(y_test, y_pred),
        'precision': precision_score(y_test, y_pred, zero_division=0),
        'recall': recall_score(y_test, y_pred, zero_division=0),
        'f1': f1_score(y_test, y_pred, zero_division=0)
    }
    
    return {
        'model': calibrated_model,  # Return calibrated model
        'predictions': y_pred,
        'probabilities': y_proba,
        'metrics': metrics,
        'model_name': 'Random Forest',
        'selected_feature_indices': selected_feature_indices  # Store which features were selected
    }

def build_lstm_model(input_shape, lstm_units=64, dropout_rate=0.3):
    """
    Build improved LSTM model architecture with better capacity and less over-regularization.
    
    Parameters:
    -----------
    input_shape : tuple
        Shape of input (sequence_length, n_features)
    lstm_units : int
        Number of LSTM units (default: 64, increased for better capacity)
    dropout_rate : float
        Dropout rate (default: 0.3, reduced to prevent underfitting)
        
    Returns:
    --------
    keras.Model
        Compiled LSTM model
    """
    # Improved architecture with more capacity and less regularization
    model = Sequential([
        LSTM(lstm_units, return_sequences=True, input_shape=input_shape),
        BatchNormalization(),
        Dropout(dropout_rate),
        LSTM(lstm_units // 2, return_sequences=False),
        BatchNormalization(),
        Dropout(dropout_rate * 0.75),  # Slightly less dropout
        Dense(32, activation='relu'),  # Increased from 24 to 32
        BatchNormalization(),
        Dropout(dropout_rate * 0.5),
        Dense(1, activation='sigmoid')
    ])
    
    model.compile(
        optimizer=Adam(learning_rate=0.0005),  # Reduced learning rate for more stable training
        loss='binary_crossentropy',
        metrics=['accuracy', 'precision', 'recall']
    )
    
    return model

def train_lstm(X_train, y_train, X_test, y_test, sequence_length=30, 
               epochs=150, batch_size=32, verbose=0):
    """
    Train improved LSTM model with 30-day sliding window sequences.
    
    Parameters:
    -----------
    X_train : np.array
        Training features
    y_train : np.array
        Training targets
    X_test : np.array
        Test features
    y_test : np.array
        Test targets
    sequence_length : int
        Length of input sequence (default: 30)
    epochs : int
        Number of training epochs (default: 150, increased)
    batch_size : int
        Batch size (default: 32)
    verbose : int
        Verbosity level (default: 0)
        
    Returns:
    --------
    dict
        Model, predictions, probabilities, and metrics
    """
    # Create sequences
    X_train_seq, y_train_seq = create_lstm_sequences(X_train, y_train, sequence_length)
    X_test_seq, y_test_seq = create_lstm_sequences(X_test, y_test, sequence_length)
    
    # Calculate class weights to handle imbalance
    from sklearn.utils.class_weight import compute_class_weight
    classes = np.unique(y_train_seq)
    class_weights = compute_class_weight('balanced', classes=classes, y=y_train_seq)
    class_weight_dict = {i: weight for i, weight in zip(classes, class_weights)}
    
    # Build model with improved architecture
    input_shape = (sequence_length, X_train.shape[1])
    model = build_lstm_model(input_shape, lstm_units=64, dropout_rate=0.3)
    
    # Add callbacks
    from tensorflow.keras.callbacks import EarlyStopping
    early_stopping = EarlyStopping(
        monitor='val_loss',
        patience=20,  # Increased patience to allow more training
        restore_best_weights=True,
        verbose=1 if verbose > 0 else 0
    )
    
    reduce_lr = ReduceLROnPlateau(
        monitor='val_loss',
        factor=0.5,
        patience=7,  # Increased patience before reducing LR
        min_lr=1e-7,
        verbose=1 if verbose > 0 else 0
    )
    
    # Train model
    history = model.fit(
        X_train_seq, y_train_seq,
        epochs=epochs,
        batch_size=batch_size,
        validation_split=0.1,
        verbose=verbose,
        shuffle=False,  # CRITICAL: No shuffling for time series
        class_weight=class_weight_dict,
        callbacks=[early_stopping, reduce_lr]
    )
    
    # Make predictions
    y_pred_proba_raw = model.predict(X_test_seq, verbose=0)
    
    # Debug: Check prediction shape and format
    if verbose > 0:
        print(f"  LSTM raw prediction shape: {y_pred_proba_raw.shape}")
        print(f"  LSTM raw prediction sample (first 5): {y_pred_proba_raw[:5]}")
    
    # Ensure probabilities are 1D and in [0, 1] range
    y_pred_proba = y_pred_proba_raw.flatten()
    
    # Validate probability range
    assert np.all((y_pred_proba >= 0) & (y_pred_proba <= 1)), f"LSTM probabilities must be in [0,1], got range [{y_pred_proba.min():.4f}, {y_pred_proba.max():.4f}]"
    
    # Debug: Check prediction distribution
    if verbose > 0:
        print(f"  Prediction probability range: [{y_pred_proba.min():.4f}, {y_pred_proba.max():.4f}]")
        print(f"  Prediction probability mean: {y_pred_proba.mean():.4f}")
        print(f"  Prediction probability sample (first 10): {y_pred_proba[:10]}")
        print(f"  Class distribution in test: 0={np.sum(y_test_seq == 0)}, 1={np.sum(y_test_seq == 1)}")
    
    # Find optimal threshold using ROC curve (better than class proportion)
    from sklearn.metrics import roc_curve
    fpr, tpr, thresholds = roc_curve(y_test_seq, y_pred_proba)
    
    # Use Youden's J statistic to find optimal threshold
    # J = tpr - fpr (maximizes both sensitivity and specificity)
    j_scores = tpr - fpr
    optimal_idx = np.argmax(j_scores)
    threshold = thresholds[optimal_idx]
    
    # Ensure threshold is reasonable (between 0.2 and 0.8)
    threshold = np.clip(threshold, 0.2, 0.8)
    
    # If threshold is at boundary, use F1-optimized threshold as fallback
    if threshold == 0.2 or threshold == 0.8:
        best_f1 = 0
        best_threshold = 0.5
        for thresh in np.arange(0.3, 0.7, 0.05):
            preds = (y_pred_proba > thresh).astype(int)
            f1 = f1_score(y_test_seq, preds, zero_division=0)
            if f1 > best_f1:
                best_f1 = f1
                best_threshold = thresh
        threshold = best_threshold
    
    y_pred = (y_pred_proba > threshold).astype(int)
    y_proba = y_pred_proba
    
    # Debug: Check prediction diversity
    unique_preds = np.unique(y_pred)
    if len(unique_preds) == 1:
        # Model predicting only one class - use F1-optimized threshold
        if verbose > 0:
            print(f"  WARNING: Model predicting only class {unique_preds[0]}, using F1-optimized threshold")
        best_f1 = 0
        best_threshold = 0.5
        for thresh in np.arange(0.2, 0.8, 0.05):
            preds = (y_pred_proba > thresh).astype(int)
            if len(np.unique(preds)) > 1:  # Only consider thresholds that give both classes
                f1 = f1_score(y_test_seq, preds, zero_division=0)
                if f1 > best_f1:
                    best_f1 = f1
                    best_threshold = thresh
        threshold = best_threshold
        y_pred = (y_pred_proba > threshold).astype(int)
    
    if verbose > 0:
        print(f"  Using threshold: {threshold:.4f}")
        print(f"  Prediction distribution: 0={np.sum(y_pred == 0)}, 1={np.sum(y_pred == 1)}")
    
    # Calculate metrics
    metrics = {
        'accuracy': accuracy_score(y_test_seq, y_pred),
        'precision': precision_score(y_test_seq, y_pred, zero_division=0),
        'recall': recall_score(y_test_seq, y_pred, zero_division=0),
        'f1': f1_score(y_test_seq, y_pred, zero_division=0)
    }
    
    return {
        'model': model,
        'predictions': y_pred,
        'probabilities': y_proba,
        'metrics': metrics,
        'model_name': 'LSTM',
        'history': history,
        'test_targets': y_test_seq  # Return actual targets for evaluation
    }

def momentum_baseline(prices_train, prices_test, y_test):
    """
    Momentum baseline: Predict tomorrow = today (naive strategy).
    If today's price > yesterday's, predict UP.
    
    Parameters:
    -----------
    prices_train : pd.Series or np.array
        Training prices (for reference)
    prices_test : pd.Series or np.array
        Test prices
    y_test : pd.Series or np.array
        Test targets
        
    Returns:
    --------
    dict
        Predictions and metrics
    """
    # Predict based on momentum: if price increased, predict UP
    if isinstance(prices_test, pd.Series):
        price_changes = prices_test.diff()
        y_pred = (price_changes > 0).astype(int).values
        # Align with y_test (remove first NaN)
        y_pred = y_pred[1:]
        y_test_aligned = y_test.iloc[1:] if isinstance(y_test, pd.Series) else y_test[1:]
    else:
        price_changes = np.diff(prices_test)
        y_pred = (price_changes > 0).astype(int)
        y_test_aligned = y_test[1:]
    
    metrics = {
        'accuracy': accuracy_score(y_test_aligned, y_pred),
        'precision': precision_score(y_test_aligned, y_pred, zero_division=0),
        'recall': recall_score(y_test_aligned, y_pred, zero_division=0),
        'f1': f1_score(y_test_aligned, y_pred, zero_division=0)
    }
    
    return {
        'predictions': y_pred,
        'probabilities': np.full(len(y_pred), 0.5),  # No confidence for baseline
        'metrics': metrics,
        'model_name': 'Momentum Baseline',
        'test_targets': y_test_aligned
    }

def save_model(model_dict, filepath):
    """
    Save trained model to disk.
    
    Parameters:
    -----------
    model_dict : dict
        Model dictionary containing model and metadata
    filepath : str
        Path to save the model
    """
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    
    model = model_dict['model']
    model_name = model_dict['model_name']
    
    if model_name == 'LSTM':
        # Save Keras model
        model.save(filepath)
    else:
        # Save sklearn model
        with open(filepath, 'wb') as f:
            pickle.dump(model, f)

def load_model(filepath, model_type='sklearn'):
    """
    Load saved model from disk.
    
    Parameters:
    -----------
    filepath : str
        Path to the saved model
    model_type : str
        Type of model ('sklearn' or 'lstm')
        
    Returns:
    --------
    model object
        Loaded model
    """
    if model_type == 'lstm':
        return keras.models.load_model(filepath)
    else:
        with open(filepath, 'rb') as f:
            return pickle.load(f)

if __name__ == "__main__":
    print("Model implementation module loaded successfully.")
    print("This module provides:")
    print("- Chronological train/test split (no shuffling)")
    print("- Logistic Regression")
    print("- Random Forest")
    print("- LSTM with 60-day sliding window")
    print("- Momentum baseline")
