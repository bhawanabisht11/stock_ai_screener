import pandas as pd


FEATURE_COLUMNS = [
    "sma_20",
    "sma_50",
    "ema_20",
    "ema_50",
    "rsi_14",
    "volume",
    "volume_sma_20",
    "relative_volume",
    "volume_spike",
]


def create_ml_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create features and target for ML training.

    Target:
        1 = next day's closing price is higher
        0 = next day's closing price is not higher
    """

    df = df.copy()

    # Sort chronologically
    df = df.sort_values("timestamp").reset_index(drop=True)

    # Next day's closing price
    df["next_close"] = (
    df.groupby("symbol")["close"]
    .shift(-1)
    )

    # Target
    df["target"] = (
        df["next_close"] > df["close"]
    ).astype(int)

    # Remove rows where technical indicators
    # or next-day price are unavailable
    df = df.dropna(
        subset=FEATURE_COLUMNS + ["next_close"]
    ).copy()

    return df