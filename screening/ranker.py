import pandas as pd


def calculate_ai_score(df: pd.DataFrame) -> pd.DataFrame:
    """
    Calculate an AI stock score using:
    - ML up probability
    - RSI
    - Moving-average trend
    - Relative volume

    Expected columns:
    up_probability
    rsi_14
    close
    sma_20
    sma_50
    ema_20
    ema_50
    relative_volume
    """

    result = df.copy()

    # ---------------------------------------------------------
    # 1. ML SCORE
    # ---------------------------------------------------------

    result["ml_score"] = result["up_probability"] * 100

    # ---------------------------------------------------------
    # 2. RSI SCORE
    # ---------------------------------------------------------
    # RSI between 40 and 70 is considered healthier for
    # momentum scoring.
    #
    # Very high RSI (>70) can indicate overbought conditions.
    # Very low RSI (<30) can indicate oversold conditions.

    def rsi_score(rsi):

        if rsi < 30:
            return 70

        elif rsi < 40:
            return 80

        elif rsi <= 60:
            return 100

        elif rsi <= 70:
            return 85

        else:
            return 60

    result["rsi_score"] = result["rsi_14"].apply(rsi_score)

    # ---------------------------------------------------------
    # 3. TREND SCORE
    # ---------------------------------------------------------

    result["trend_score"] = 0

    # Price above SMA20
    result.loc[
        result["close"] > result["sma_20"],
        "trend_score"
    ] += 25

    # SMA20 above SMA50
    result.loc[
        result["sma_20"] > result["sma_50"],
        "trend_score"
    ] += 25

    # EMA20 above EMA50
    result.loc[
        result["ema_20"] > result["ema_50"],
        "trend_score"
    ] += 25

    # Price above EMA20
    result.loc[
        result["close"] > result["ema_20"],
        "trend_score"
    ] += 25

    # ---------------------------------------------------------
    # 4. VOLUME SCORE
    # ---------------------------------------------------------

    result["volume_score"] = (
        result["relative_volume"]
        .clip(lower=0, upper=2)
        / 2
        * 100
    )

    # ---------------------------------------------------------
    # 5. FINAL AI SCORE
    # ---------------------------------------------------------

    result["ai_score"] = (
        result["ml_score"] * 0.50
        + result["rsi_score"] * 0.15
        + result["trend_score"] * 0.25
        + result["volume_score"] * 0.10
    )

    # ---------------------------------------------------------
    # 6. SIGNAL
    # ---------------------------------------------------------

    result["signal"] = "HOLD"

    result.loc[
        result["ai_score"] >= 70,
        "signal"
    ] = "BUY"

    result.loc[
        result["ai_score"] < 45,
        "signal"
    ] = "AVOID"

    return result


def rank_stocks(df: pd.DataFrame) -> pd.DataFrame:
    """
    Calculate AI scores and rank stocks from highest
    to lowest score.
    """

    result = calculate_ai_score(df)

    result = result.sort_values(
        by="ai_score",
        ascending=False
    ).reset_index(drop=True)

    result.insert(
        0,
        "rank",
        range(1, len(result) + 1)
    )

    return result
