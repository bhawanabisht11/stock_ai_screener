import pandas as pd


def calculate_price_change(df: pd.DataFrame) -> pd.DataFrame:
    """
    Calculate percentage change from previous close.
    """

    df = df.copy()

    df["price_change_pct"] = (
        (df["ltp"] - df["prev_close"])
        / df["prev_close"]
    ) * 100

    return df


def calculate_market_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Calculate basic market microstructure and price features.
    """

    df = df.copy()

    # Intraday high-low range as percentage of previous close
    df["intraday_range_pct"] = (
        (df["high"] - df["low"])
        / df["prev_close"]
    ) * 100

    # Bid-ask spread
    df["bid_ask_spread"] = df["ask"] - df["bid"]

    # Bid-ask spread as percentage of LTP
    df["bid_ask_spread_pct"] = (
        df["bid_ask_spread"] / df["ltp"]
    ) * 100

    # Total volume relative to latest traded quantity
    df["volume_ltq_ratio"] = (
        df["volume"] / df["ltq"].replace(0, pd.NA)
    )

    # Distance from day's high
    df["distance_from_high_pct"] = (
        (df["high"] - df["ltp"])
        / df["high"]
    ) * 100

    # Distance from day's low
    df["distance_from_low_pct"] = (
        (df["ltp"] - df["low"])
        / df["low"]
    ) * 100

    return df


def calculate_technical_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """
    Calculate technical indicators separately for each stock.
    """

    df = df.copy()

    df = df.sort_values(
        ["symbol", "timestamp"]
    ).reset_index(drop=True)

    # SMA
    df["sma_20"] = (
        df.groupby("symbol")["close"]
        .transform(
            lambda x: x.rolling(20).mean()
        )
    )

    df["sma_50"] = (
        df.groupby("symbol")["close"]
        .transform(
            lambda x: x.rolling(50).mean()
        )
    )

    # EMA
    df["ema_20"] = (
        df.groupby("symbol")["close"]
        .transform(
            lambda x: x.ewm(
                span=20,
                adjust=False
            ).mean()
        )
    )

    df["ema_50"] = (
        df.groupby("symbol")["close"]
        .transform(
            lambda x: x.ewm(
                span=50,
                adjust=False
            ).mean()
        )
    )

    # RSI
    def calculate_rsi(series):

        delta = series.diff()

        gain = delta.clip(lower=0)
        loss = -delta.clip(upper=0)

        avg_gain = gain.rolling(14).mean()
        avg_loss = loss.rolling(14).mean()

        rs = avg_gain / avg_loss.replace(0, pd.NA)

        return 100 - (100 / (1 + rs))

    df["rsi_14"] = (
        df.groupby("symbol")["close"]
        .transform(calculate_rsi)
    )

    return df

def calculate_volume_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Calculate volume features separately for each stock.
    """

    df = df.copy()

    df = df.sort_values(
        ["symbol", "timestamp"]
    ).reset_index(drop=True)

    df["volume_sma_20"] = (
        df.groupby("symbol")["volume"]
        .transform(
            lambda x: x.rolling(20).mean()
        )
    )

    df["relative_volume"] = (
        df["volume"]
        / df["volume_sma_20"]
    )

    df["volume_spike"] = (
        df["relative_volume"] >= 1.5
    ).astype(int)

    return df