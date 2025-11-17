import pandas as pd
import numpy as np

def calculate_rsi(prices, period=14):
    
    delta = prices.diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
    
    rs = gain / loss
    rsi = 100 - (100 / (1 + rs))
    
    return rsi

def calculate_sma(prices, period):
    
    
    return prices.shift(1).rolling(window=period).mean()

def calculate_macd(prices, fast=12, slow=26, signal=9):
    
    prices_shifted = prices.shift(1)
    
    ema_fast = prices_shifted.ewm(span=fast, adjust=False).mean()
    ema_slow = prices_shifted.ewm(span=slow, adjust=False).mean()
    
    macd_line = ema_fast - ema_slow
    signal_line = macd_line.ewm(span=signal, adjust=False).mean()
    histogram = macd_line - signal_line
    
    return macd_line, signal_line, histogram

def calculate_bollinger_bands(prices, period=20, std_dev=2):
    
    prices_shifted = prices.shift(1)
    sma = prices_shifted.rolling(window=period).mean()
    std = prices_shifted.rolling(window=period).std()
    
    upper_band = sma + (std * std_dev)
    lower_band = sma - (std * std_dev)
    band_width = (upper_band - lower_band) / sma
    
    return upper_band, lower_band, band_width

def calculate_volatility(prices, period=20):
    
    returns = prices.pct_change()
    
    volatility = returns.shift(1).rolling(window=period).std()
    return volatility

def calculate_volume_indicators(volume, prices, period=20):
    
    volume_shifted = volume.shift(1)
    volume_ma = volume_shifted.rolling(window=period).mean()
    volume_ratio = volume_shifted / volume_ma
    
    return volume_ma, volume_ratio

def engineer_features(df):
    
    features_df = df.copy()
    
    
    required_cols = ['Open', 'High', 'Low', 'Close', 'Volume']
    if not all(col in features_df.columns for col in required_cols):
        raise ValueError(f"Missing required columns. Need: {required_cols}")
    
    close = features_df['Close']
    volume = features_df['Volume']
    
    # 1. RSI (14-day)
    features_df['RSI'] = calculate_rsi(close, period=14)
    
    # 2. Moving Averages (SMA 20, 50 only - removed SMA_5, SMA_10 to reduce redundancy)
    # CRITICAL: All use shifted prices to prevent data leakage
    features_df['SMA_20'] = calculate_sma(close, period=20)
    features_df['SMA_50'] = calculate_sma(close, period=50)
    
    # Price relative to moving averages (removed Price_SMA5_Ratio since SMA_5 removed)
    features_df['Price_SMA20_Ratio'] = close.shift(1) / features_df['SMA_20']
    
    # 3. MACD
    macd_line, signal_line, histogram = calculate_macd(close)
    features_df['MACD'] = macd_line
    features_df['MACD_Signal'] = signal_line
    features_df['MACD_Histogram'] = histogram
    
    # 4. Bollinger Bands
    bb_upper, bb_lower, bb_width = calculate_bollinger_bands(close)
    features_df['BB_Upper'] = bb_upper
    features_df['BB_Lower'] = bb_lower
    features_df['BB_Width'] = bb_width
    features_df['BB_Position'] = (close.shift(1) - bb_lower) / (bb_upper - bb_lower)
    
    # 5. Volatility
    features_df['Volatility'] = calculate_volatility(close, period=20)
    
    # 6. Volume Indicators
    volume_ma, volume_ratio = calculate_volume_indicators(volume, close)
    features_df['Volume_MA'] = volume_ma
    features_df['Volume_Ratio'] = volume_ratio
    
    # 7. Price changes (using past data)
    features_df['Price_Change_1d'] = close.shift(1).pct_change(1)
    features_df['Price_Change_5d'] = close.shift(1).pct_change(5)
    features_df['Price_Change_10d'] = close.shift(1).pct_change(10)
    
    # 8. High-Low spread
    features_df['HL_Spread'] = (features_df['High'].shift(1) - features_df['Low'].shift(1)) / close.shift(1)
    features_df['HL_Ratio'] = features_df['High'].shift(1) / features_df['Low'].shift(1)
    
    # 9. Momentum indicators (removed Momentum_5, Momentum_10 - keeping only Momentum_20)
    features_df['Momentum_20'] = close.shift(1) / close.shift(21) - 1
    
    # 10. Rate of Change (ROC) - removed ROC_5, keeping only ROC_10
    features_df['ROC_10'] = (close.shift(1) - close.shift(11)) / close.shift(11)
    
    # 11. Stochastic Oscillator
    low_14 = features_df['Low'].shift(1).rolling(window=14).min()
    high_14 = features_df['High'].shift(1).rolling(window=14).max()
    features_df['Stoch_K'] = 100 * (close.shift(1) - low_14) / (high_14 - low_14)
    features_df['Stoch_D'] = features_df['Stoch_K'].rolling(window=3).mean()
    
    # 12. Average True Range (ATR)
    high_low = features_df['High'].shift(1) - features_df['Low'].shift(1)
    high_close = np.abs(features_df['High'].shift(1) - close.shift(2))
    low_close = np.abs(features_df['Low'].shift(1) - close.shift(2))
    tr = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
    features_df['ATR'] = tr.rolling(window=14).mean()
    features_df['ATR_Ratio'] = features_df['ATR'] / close.shift(1)
    
    # 13. Price position within daily range
    features_df['Price_Position'] = (close.shift(1) - features_df['Low'].shift(1)) / (features_df['High'].shift(1) - features_df['Low'].shift(1))
    
    # 14. Volume-Price Trend (removed OBV - redundant volume indicator)
    features_df['VPT'] = (close.shift(1).pct_change() * volume.shift(1)).cumsum()
    
    # Create target variable: binary classification (price up/down next day)
    # Target at day t = 1 if Close[t+1] > Close[t], else 0
    features_df['Target'] = (close.shift(-1) > close).astype(int)
    
    # Drop rows with NaN values (from indicator calculations)
    features_df = features_df.dropna()
    
    return features_df

def normalize_features(df, feature_cols, scaler=None):
    
    from sklearn.preprocessing import StandardScaler
    
    if scaler is None:
        scaler = StandardScaler()
        df_normalized = df.copy()
        df_normalized[feature_cols] = scaler.fit_transform(df[feature_cols])
    else:
        df_normalized = df.copy()
        df_normalized[feature_cols] = scaler.transform(df[feature_cols])
    
    return df_normalized, scaler

def get_feature_columns():
    
    return [
        'RSI',
        'SMA_20', 'SMA_50',  
        'Price_SMA20_Ratio',  
        'MACD', 'MACD_Signal', 'MACD_Histogram',
        'BB_Upper', 'BB_Lower', 'BB_Width', 'BB_Position',
        'Volatility',
        'Volume_MA', 'Volume_Ratio',
        'Price_Change_1d', 'Price_Change_5d', 'Price_Change_10d',
        'HL_Spread', 'HL_Ratio',
        'Momentum_20',  
        'ROC_10',  
        'Stoch_K', 'Stoch_D',
        'ATR', 'ATR_Ratio',
        'Price_Position',
        'VPT'  
    ]

if __name__ == "__main__":
    
    from data_collection import load_stock_data
    
    print("Testing feature engineering...")
    data = load_stock_data('AAPL')
    features = engineer_features(data)
    print(f"\nEngineered {len(get_feature_columns())} features")
    print(f"Features: {get_feature_columns()}")
    print(f"\nFeature DataFrame shape: {features.shape}")
    print(f"\nFirst few rows:\n{features[get_feature_columns() + ['Target']].head()}")
