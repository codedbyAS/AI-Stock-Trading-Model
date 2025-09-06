# AIMLTradingModel

A machine learning-based trading signal generator that uses technical indicators to predict next-day stock movement. Built with Python, scikit-learn, and the `ta` technical analysis library, this model helps identify BUY/SELL signals using historical price data.

---

## Features

- Automated feature engineering using `ta` indicators
- Fallback to manual indicators (SMA, RSI, MACD) if TA fails
- Binary classification (BUY/SELL) using Gradient Boosting
- Model persistence with `joblib`
- Prediction confidence output
- Modular design for easy extension

---

## How It Works

1. **Data Preprocessing**
   - Renames columns to match TA library expectations
   - Adds technical indicators using `ta.add_all_ta_features`
   - Creates a binary target: `1` if next day's close > current close, else `0`
   - Drops rows with missing values

2. **Model Training**
   - Uses `GradientBoostingClassifier` from scikit-learn
   - Splits data into train/test sets
   - Evaluates performance using classification report

3. **Prediction**
   - Loads latest data
   - Predicts next-day movement
   - Outputs BUY/SELL signal with confidence score

---

## Dependencies

Install required packages:

```bash
pip install numpy pandas scikit-learn ta joblib yfinance