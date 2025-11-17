import yfinance as yf
import pandas as pd
import os
from datetime import datetime, timedelta


STOCKS = ['AAPL', 'MSFT', 'GOOGL', 'TSLA', 'AMZN']

def download_stock_data(symbol, period='5y', data_dir='data/raw'):
    
    try:
        ticker = yf.Ticker(symbol)
        data = ticker.history(period=period)
        
        if data.empty:
            print(f"Warning: No data downloaded for {symbol}")
            return None
            
        # Ensure we have the required columns
        required_cols = ['Open', 'High', 'Low', 'Close', 'Volume']
        if not all(col in data.columns for col in required_cols):
            print(f"Warning: Missing required columns for {symbol}")
            return None
            
        # Save to CSV
        os.makedirs(data_dir, exist_ok=True)
        filepath = os.path.join(data_dir, f"{symbol}.csv")
        data.to_csv(filepath)
        print(f"Downloaded and saved {len(data)} days of data for {symbol}")
        
        return data
        
    except Exception as e:
        print(f"Error downloading data for {symbol}: {str(e)}")
        return None

def download_all_stocks(stocks=STOCKS, period='5y', data_dir='data/raw'):
    
    all_data = {}
    
    for symbol in stocks:
        data = download_stock_data(symbol, period, data_dir)
        if data is not None:
            all_data[symbol] = data
            
    return all_data

def load_stock_data(symbol, data_dir='data/raw'):
    
    filepath = os.path.join(data_dir, f"{symbol}.csv")
    
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Data file not found: {filepath}")
        
    data = pd.read_csv(filepath, index_col=0, parse_dates=True)
    return data

if __name__ == "__main__":
    
    print("Downloading stock data...")
    all_data = download_all_stocks()
    print(f"\nDownloaded data for {len(all_data)} stocks")
