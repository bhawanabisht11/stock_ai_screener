
import joblib
import pandas as pd
from pathlib import Path


# ---------------------------------------------------------
# Paths
# ---------------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "model.pkl"
SCALER_PATH = BASE_DIR / "scaler.pkl"
FEATURES_PATH = BASE_DIR / "features.pkl"


# ---------------------------------------------------------
# Load trained artifacts
# ---------------------------------------------------------

def load_model_artifacts():
    """
    Load trained model, scaler and feature list.
    """

    model = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    features = joblib.load(FEATURES_PATH)

    return model, scaler, features


# ---------------------------------------------------------
# Predict stock direction
# ---------------------------------------------------------

def predict_stock(df: pd.DataFrame) -> pd.DataFrame:
    """
    Generate UP/DOWN predictions for the supplied
    feature dataframe.
    """

    # Load saved model artifacts
    model, scaler, features = load_model_artifacts()

    # -----------------------------------------------------
    # Check required features
    # -----------------------------------------------------

    missing_features = [
        feature
        for feature in features
        if feature not in df.columns
    ]

    if missing_features:
        raise ValueError(
            f"Missing required features: {missing_features}"
        )

    # -----------------------------------------------------
    # Select features in exact training order
    # -----------------------------------------------------

    X = df[features].copy()

    # -----------------------------------------------------
    # Scale features
    # -----------------------------------------------------

    X_scaled = scaler.transform(X)

    # -----------------------------------------------------
    # Generate predictions
    # -----------------------------------------------------

    predictions = model.predict(X_scaled)

    # -----------------------------------------------------
    # Generate probabilities
    # -----------------------------------------------------

    probabilities = model.predict_proba(X_scaled)

    # -----------------------------------------------------
    # Build result dataframe
    # -----------------------------------------------------

    result = df[
        [
            "symbol",
            "timestamp",
            "close",
        ]
    ].copy()

    result["prediction"] = predictions

    result["direction"] = result["prediction"].map(
        {
            0: "DOWN",
            1: "UP",
        }
    )

    result["down_probability"] = probabilities[:, 0]

    result["up_probability"] = probabilities[:, 1]

    result["confidence"] = probabilities.max(axis=1)

    return result

