import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
from ta import add_all_ta_features  # Technical analysis library
import joblib
import yfinance as yf  # For demo data (replace with NSE data in production)

class AIMLTradingModel:
    def __init__(self):
        self.model = None
        self.symbol = None
        self.feature_columns = None

    def preprocess_data(self, df):
        """Feature engineering and labeling with error handling"""
        # Ensure column names match what TA library expects
        df = df.rename(columns={
            'Open': 'open',
            'High': 'high',
            'Low': 'low',
            'Close': 'close',
            'Volume': 'volume'
        })

        try:
            # Add technical indicators
            df = add_all_ta_features(
                df, 
                open="open", 
                high="high", 
                low="low", 
                close="close", 
                volume="volume",
                fillna=True
            )
        except Exception as e:
            print(f"Error adding technical indicators: {e}")
            # Fallback to basic features if TA fails
            df['sma_20'] = df['close'].rolling(20).mean()
            df['rsi_14'] = self.compute_rsi(df['close'], 14)
            df['macd'] = df['close'].ewm(span=12).mean() - df['close'].ewm(span=26).mean()
            self.feature_columns = ['sma_20', 'rsi_14', 'macd']
        else:
            # Select relevant features if TA succeeded
            self.feature_columns = [
                'volume_adi', 'volume_obv', 'volume_cmf', 'volatility_bbm',
                'volatility_bbh', 'volatility_bbl', 'trend_macd', 'trend_adx'
            ]

        # Create target variable
        df['Target'] = np.where(df['close'].shift(-1) > df['close'], 1, 0)

        # Drop rows with missing values
        df = df.dropna(subset=self.feature_columns + ['Target'])

        return df


@staticmethod
def compute_rsi(prices, window=14):
    """Manual RSI calculation if TA library fails"""
    deltas = np.diff(prices)
    seed = deltas[:window+1]
    up = seed[seed >= 0].sum()/window
    down = -seed[seed < 0].sum()/window
    rs = up/down
    rsi = 100 - (100/(1+rs))
    return rsi

def train_model(self, df, test_size=0.2):
        """Train the ML model"""
        X = df[self.feature_columns]
        y = df['Target']
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, shuffle=False)
        
        # Initialize and train model
        self.model = GradientBoostingClassifier(
            n_estimators=100,
            learning_rate=0.1,
            max_depth=3,
            random_state=42
        )
        
        self.model.fit(X_train, y_train)
        
        # Evaluate
        print("Training Results:")
        print(classification_report(y_train, self.model.predict(X_train)))
        
        print("\nTesting Results:")
        print(classification_report(y_test, self.model.predict(X_test)))
        
        return self.model

def save_model(self, filename):
    """Save trained model to file"""
    if self.model:
        joblib.dump({
                'model': self.model,
                'feature_columns': self.feature_columns,
                'symbol': self.symbol
            }, filename)
        print(f"Model saved to {filename}")
    else:
        raise ValueError("No model trained yet")

    @staticmethod
    def load_model(filename):
        """Load trained model from file"""
        data = joblib.load(filename)
        model = AIMLTradingModel()
        model.model = data['model']
        model.feature_columns = data['feature_columns']
        model.symbol = data['symbol']
        return model

    def predict_next_day(self, latest_data):
        """Make prediction for next trading day"""
        if not self.model:
            raise ValueError("Model not trained or loaded")
            
        # Ensure we have all required features
        missing_features = set(self.feature_columns) - set(latest_data.columns)
        if missing_features:
            raise ValueError(f"Missing features: {missing_features}")
            
        # Prepare input data
        X = latest_data[self.feature_columns].tail(1)  # Use most recent data
        prediction = self.model.predict(X)[0]
        probability = self.model.predict_proba(X)[0][1]
        
        return {
            'symbol': self.symbol,
            'prediction': 'BUY' if prediction == 1 else 'SELL',
            'confidence': float(probability),
            'features': X.to_dict('records')[0]
        }

# Example Usage
if __name__ == "__main__":
    # 1. Initialize and train model
    ai_model = AIMLTradingModel()
    
    # 2. Fetch and prepare data (using RELIANCE as example)
    print("Fetching historical data...")
    df = ai_model.fetch_historical_data("RELIANCE", years=5)
    
    print("\nPreprocessing data...")
    processed_df = ai_model.preprocess_data(df)
    
    print("\nTraining model...")
    ai_model.train_model(processed_df)
    
    # 3. Save model
    ai_model.save_model("reliance_trading_model.pkl")
    
    # 4. Later, load and use the model
    loaded_model = AIMLTradingModel.load_model("reliance_trading_model.pkl")
    
    # 5. Make prediction (using latest available data)
    prediction = loaded_model.predict_next_day(processed_df)
    print("\nPrediction for next trading day:")
    print(prediction)