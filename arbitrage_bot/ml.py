import logging
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import numpy as np

logger = logging.getLogger(__name__)

def prepare_ml_data(trade_history):
    """Prepare features from trade history for ML model"""
    if not trade_history or len(trade_history) < 10:
        return None, None

    df = pd.DataFrame(trade_history)
    if 'time' not in df.columns:
        return None, None

    df['timestamp'] = pd.to_datetime(df['time'])
    df = df.sort_values('timestamp')

    # Basic features
    df['price_change'] = df['price'].pct_change()
    df['amount'] = df['amount']
    df['is_buy'] = (df['side'] == 'buy').astype(int)

    # Target: was the next trade profitable?
    df['next_profit'] = df['cost'].shift(-1) - df['cost']
    df['target'] = (df['next_profit'] > 0).astype(int)

    features = ['price_change', 'amount', 'is_buy']
    df = df.dropna()

    if len(df) < 10:
        return None, None

    X = df[features]
    y = df['target']

    return X, y


def train_ml_model(X, y):
    """Train RandomForest model"""
    if len(X) < 20:
        logger.warning("Not enough data to train ML model")
        return None

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = RandomForestClassifier(
        n_estimators=100,
        max_depth=5,
        random_state=42,
        n_jobs=-1
    )
    model.fit(X_train, y_train)

    # Evaluate
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    logger.info(f"ML Model trained — Accuracy: {acc:.2%}")

    return model


def predict_trade(model, latest_features):
    """Predict if a trade is likely to be profitable"""
    if model is None:
        return True  # fallback to always allow if no model

    try:
        proba = model.predict_proba([latest_features])[0]
        return proba[1] > 0.55  # >55% confidence it's profitable
    except Exception as e:
        logger.warning(f"ML prediction failed: {e}")
        return True