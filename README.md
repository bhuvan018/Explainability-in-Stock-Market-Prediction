# Stock Market Prediction Explainability Framework

A comparative analysis framework that evaluates three machine learning models (Logistic Regression, Random Forest, and LSTM) for stock market prediction, focusing on understanding model behavior through explainability techniques and detecting prediction reliability issues.

## Core Objective

Instead of claiming high accuracy, this project emphasizes understanding why models make certain predictions, which features drive decisions, and when models fail—providing transparent, interpretable insights into stock prediction systems.

## Features

### 1. Model Comparison (3 Models)
- **Logistic Regression**: Interpretable baseline with coefficient analysis
- **Random Forest**: Tree-based model with built-in feature importance
- **LSTM**: Deep learning approach to test for lag/memorization issues
- **Momentum Baseline**: Naive strategy for comparison

### 2. Explainability Analysis (4 Techniques)
- **Feature Importance**: Identifies which market indicators actually influence predictions
- **SHAP Values**: Visualizes how each feature contributes to individual predictions
- **Confidence Analysis**: Shows when models are uncertain vs. confident
- **Temporal Performance**: Reveals under what market conditions each model performs well or poorly

### 3. Lag Detection (Critical Innovation)
- Mathematically tests whether models are truly predicting future prices or just memorizing past patterns
- Identifies "false positive" predictions that appear accurate but aren't actionable
- Validates model reliability through correlation analysis across time lags

### 4. Ensemble Approach
- Combines predictions from multiple models to improve robustness
- Demonstrates whether ensemble averaging outperforms individual models

## Project Structure

```
SEEv2/
├── data/
│   └── raw/              # Downloaded stock data
├── notebooks/
│   └── analysis.ipynb    # Main analysis notebook
├── src/
│   ├── data_collection.py
│   ├── feature_engineering.py
│   ├── models.py
│   ├── explainability.py
│   ├── lag_detection.py
│   └── ensemble.py
├── results/
│   ├── visualizations/   # Saved plots
│   └── report/           # Generated report
├── requirements.txt
└── README.md
```

## Installation

1. Clone the repository
2. Install dependencies:
```bash
pip install -r requirements.txt
```

## Usage

1. Run the main analysis notebook:
```bash
jupyter notebook notebooks/analysis.ipynb
```

2. The notebook will:
   - Download stock data
   - Engineer features
   - Train models
   - Generate explainability analysis
   - Perform lag detection
   - Create visualizations and report

## Key Outputs

1. **Performance Metrics**: Accuracy, precision, recall, F1-score for each model
2. **Explainability Visualizations**:
   - Feature importance rankings
   - SHAP summary plots showing feature impact
   - Confidence distribution histograms
   - Time-series performance charts
3. **Lag Analysis Results**: Quantifies whether models exhibit lagging behavior
4. **Actionable Insights**: Which features matter, when models work, and why they fail

## Scope

- **Data**: 5 stocks (AAPL, MSFT, GOOGL, TSLA, AMZN), 5 years of historical data
- **Features**: 8-10 technical indicators (RSI, moving averages, volatility, volume)
- **Deliverable**: Report and visualizations

## Unique Contribution

Unlike typical "black box" prediction systems, this project makes model decisions transparent and trustworthy through systematic explainability analysis and rigorous testing for common prediction errors.

## Critical Implementation Details

- **Chronological Data Splitting**: Train/test split uses first 80% / last 20% of dates (no shuffling)
- **LSTM Sequence Setup**: 60-day sliding window for sequence prediction
- **Data Leakage Prevention**: All technical indicators use only past data
- **Lag Detection**: Compares correlation with past vs future prices to detect lagging behavior
