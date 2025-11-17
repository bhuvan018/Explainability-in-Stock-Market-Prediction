"""
Model improvement functions for hyperparameter tuning and optimization.
"""

import numpy as np
from sklearn.model_selection import TimeSeriesSplit
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score, make_scorer
import optuna

def optimize_logistic_regression(X_train, y_train, n_trials=20):
    """
    Optimize Logistic Regression hyperparameters using Optuna.
    
    Parameters:
    -----------
    X_train : np.array
        Training features
    y_train : np.array
        Training targets
    n_trials : int
        Number of optimization trials (default: 20)
        
    Returns:
    --------
    dict
        Best hyperparameters
    """
    def objective(trial):
        C = trial.suggest_float('C', 0.01, 100.0, log=True)
        penalty = trial.suggest_categorical('penalty', ['l1', 'l2', 'elasticnet'])
        solver = 'saga' if penalty == 'l1' or penalty == 'elasticnet' else 'lbfgs'
        l1_ratio = trial.suggest_float('l1_ratio', 0.0, 1.0) if penalty == 'elasticnet' else None
        
        model = LogisticRegression(
            C=C,
            penalty=penalty,
            solver=solver,
            l1_ratio=l1_ratio,
            max_iter=1000,
            random_state=42
        )
        
        # Use time series cross-validation
        tscv = TimeSeriesSplit(n_splits=3)
        scores = []
        for train_idx, val_idx in tscv.split(X_train):
            X_tr, X_val = X_train[train_idx], X_train[val_idx]
            y_tr, y_val = y_train[train_idx], y_train[val_idx]
            
            model.fit(X_tr, y_tr)
            y_pred = model.predict(X_val)
            scores.append(f1_score(y_val, y_pred))
        
        return np.mean(scores)
    
    study = optuna.create_study(direction='maximize')
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
    
    return study.best_params

def optimize_random_forest(X_train, y_train, n_trials=20):
    """
    Optimize Random Forest hyperparameters using Optuna.
    
    Parameters:
    -----------
    X_train : np.array
        Training features
    y_train : np.array
        Training targets
    n_trials : int
        Number of optimization trials (default: 20)
        
    Returns:
    --------
    dict
        Best hyperparameters
    """
    def objective(trial):
        n_estimators = trial.suggest_int('n_estimators', 50, 300)
        max_depth = trial.suggest_int('max_depth', 5, 30)
        min_samples_split = trial.suggest_int('min_samples_split', 2, 20)
        min_samples_leaf = trial.suggest_int('min_samples_leaf', 1, 10)
        max_features = trial.suggest_categorical('max_features', ['sqrt', 'log2', None])
        
        model = RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            min_samples_split=min_samples_split,
            min_samples_leaf=min_samples_leaf,
            max_features=max_features,
            random_state=42,
            n_jobs=-1
        )
        
        # Use time series cross-validation
        tscv = TimeSeriesSplit(n_splits=3)
        scores = []
        for train_idx, val_idx in tscv.split(X_train):
            X_tr, X_val = X_train[train_idx], X_train[val_idx]
            y_tr, y_val = y_train[train_idx], y_train[val_idx]
            
            model.fit(X_tr, y_tr)
            y_pred = model.predict(X_val)
            scores.append(f1_score(y_val, y_pred))
        
        return np.mean(scores)
    
    study = optuna.create_study(direction='maximize')
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
    
    return study.best_params

def add_advanced_features(df):
    """
    Add advanced technical indicators that may improve predictions.
    
    Parameters:
    -----------
    df : pd.DataFrame
        DataFrame with OHLCV data
        
    Returns:
    --------
    pd.DataFrame
        DataFrame with additional features
    """
    close = df['Close']
    high = df['High']
    low = df['Low']
    volume = df['Volume']
    
    # Additional features
    features_df = df.copy()
    
    # 1. ATR (Average True Range) - volatility measure
    high_low = high - low
    high_close = np.abs(high - close.shift(1))
    low_close = np.abs(low - close.shift(1))
    true_range = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
    features_df['ATR'] = true_range.shift(1).rolling(window=14).mean()
    
    # 2. Stochastic Oscillator
    low_14 = low.shift(1).rolling(window=14).min()
    high_14 = high.shift(1).rolling(window=14).max()
    features_df['Stoch_K'] = 100 * ((close.shift(1) - low_14) / (high_14 - low_14))
    features_df['Stoch_D'] = features_df['Stoch_K'].rolling(window=3).mean()
    
    # 3. Williams %R
    features_df['Williams_R'] = -100 * ((high_14 - close.shift(1)) / (high_14 - low_14))
    
    # 4. Price Rate of Change (ROC)
    features_df['ROC_10'] = close.shift(1).pct_change(10)
    features_df['ROC_20'] = close.shift(1).pct_change(20)
    
    # 5. On Balance Volume (OBV)
    price_change = close.shift(1).diff()
    obv = (volume.shift(1) * np.sign(price_change)).fillna(0).cumsum()
    features_df['OBV'] = obv.shift(1)
    features_df['OBV_MA'] = features_df['OBV'].rolling(window=20).mean()
    
    # 6. Price position in range (0-1)
    features_df['Price_Position'] = (close.shift(1) - low_14) / (high_14 - low_14)
    
    # 7. Volume Price Trend (VPT)
    vpt = (volume.shift(1) * price_change / close.shift(1)).fillna(0).cumsum()
    features_df['VPT'] = vpt.shift(1)
    
    # 8. Commodity Channel Index (CCI)
    typical_price = (high.shift(1) + low.shift(1) + close.shift(1)) / 3
    sma_tp = typical_price.rolling(window=20).mean()
    mad = typical_price.rolling(window=20).apply(lambda x: np.abs(x - x.mean()).mean())
    features_df['CCI'] = (typical_price - sma_tp) / (0.015 * mad)
    
    return features_df

def feature_selection_importance(X_train, y_train, model, top_n=15):
    """
    Select top N features based on importance.
    
    Parameters:
    -----------
    X_train : np.array
        Training features
    y_train : np.array
        Training targets
    model : sklearn model
        Trained model with feature_importances_ or coef_
    top_n : int
        Number of top features to select
        
    Returns:
    --------
    np.array
        Boolean mask for selected features
    """
    if hasattr(model, 'feature_importances_'):
        importances = model.feature_importances_
    elif hasattr(model, 'coef_'):
        importances = np.abs(model.coef_[0])
    else:
        return np.ones(X_train.shape[1], dtype=bool)
    
    # Get top N features
    top_indices = np.argsort(importances)[-top_n:]
    mask = np.zeros(X_train.shape[1], dtype=bool)
    mask[top_indices] = True
    
    return mask

def optimize_lstm_hyperparameters(X_train, y_train, sequence_length=60, n_trials=10):
    """
    Optimize LSTM hyperparameters using Optuna.
    Note: This is computationally expensive.
    
    Parameters:
    -----------
    X_train : np.array
        Training features
    y_train : np.array
        Training targets
    sequence_length : int
        Sequence length
    n_trials : int
        Number of optimization trials (default: 10)
        
    Returns:
    --------
    dict
        Best hyperparameters
    """
    from models import create_lstm_sequences, build_lstm_model
    from tensorflow.keras.callbacks import EarlyStopping
    from tensorflow.keras.optimizers import Adam
    
    X_train_seq, y_train_seq = create_lstm_sequences(X_train, y_train, sequence_length)
    
    def objective(trial):
        lstm_units = trial.suggest_int('lstm_units', 16, 64)
        dropout_rate = trial.suggest_float('dropout_rate', 0.2, 0.5)
        learning_rate = trial.suggest_float('learning_rate', 1e-4, 1e-2, log=True)
        batch_size = trial.suggest_categorical('batch_size', [16, 32, 64])
        
        input_shape = (sequence_length, X_train.shape[1])
        model = build_lstm_model(input_shape, lstm_units=lstm_units, dropout_rate=dropout_rate)
        model.compile(
            optimizer=Adam(learning_rate=learning_rate),
            loss='binary_crossentropy',
            metrics=['accuracy']
        )
        
        # Use time series split
        split_idx = int(len(X_train_seq) * 0.8)
        X_tr, X_val = X_train_seq[:split_idx], X_train_seq[split_idx:]
        y_tr, y_val = y_train_seq[:split_idx], y_train_seq[split_idx:]
        
        early_stopping = EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True, verbose=0)
        
        model.fit(
            X_tr, y_tr,
            epochs=50,
            batch_size=batch_size,
            validation_data=(X_val, y_val),
            verbose=0,
            callbacks=[early_stopping]
        )
        
        y_pred = (model.predict(X_val, verbose=0) > 0.5).astype(int).flatten()
        return f1_score(y_val, y_pred)
    
    study = optuna.create_study(direction='maximize')
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
    
    return study.best_params

