
import pandas as pd

from indicators.technical import (
    calculate_price_change,
    calculate_market_features,
    calculate_technical_indicators,
    calculate_volume_features,
)


def test_calculate_price_change():
    df = pd.DataFrame(
        {
            "ltp": [110.0, 120.0],
            "prev_close": [100.0, 100.0],
        }
    )

    result = calculate_price_change(df)

    assert "price_change_pct" in result.columns
    assert result.loc[0, "price_change_pct"] == 10.0
    assert result.loc[1, "price_change_pct"] == 20.0


def test_calculate_market_features():
    df = pd.DataFrame(
        {
            "ltp": [105.0],
            "prev_close": [100.0],
            "high": [110.0],
            "low": [90.0],
            "bid": [104.0],
            "ask": [106.0],
            "volume": [10000],
            "ltq": [100],
        }
    )

    result = calculate_market_features(df)

    expected_columns = [
        "intraday_range_pct",
        "bid_ask_spread",
        "bid_ask_spread_pct",
        "volume_ltq_ratio",
        "distance_from_high_pct",
        "distance_from_low_pct",
    ]

    for column in expected_columns:
        assert column in result.columns

    assert result.loc[0, "bid_ask_spread"] == 2.0


def test_calculate_technical_indicators():
    rows = []

    for i in range(60):
        rows.append(
            {
                "symbol": "NSE:TEST-EQ",
                "timestamp": pd.Timestamp("2026-01-01")
                + pd.Timedelta(days=i),
                "close": 100 + i,
            }
        )

    df = pd.DataFrame(rows)

    result = calculate_technical_indicators(df)

    expected_columns = [
        "sma_20",
        "sma_50",
        "ema_20",
        "ema_50",
        "rsi_14",
    ]

    for column in expected_columns:
        assert column in result.columns

    # SMA 20 should exist after 20 observations
    assert pd.notna(result.loc[19, "sma_20"])

    # SMA 50 should exist after 50 observations
    assert pd.notna(result.loc[49, "sma_50"])

    # EMA values should be generated
    assert pd.notna(result.loc[49, "ema_20"])
    assert pd.notna(result.loc[49, "ema_50"])


def test_calculate_volume_features():
    rows = []

    for i in range(25):
        rows.append(
            {
                "symbol": "NSE:TEST-EQ",
                "timestamp": pd.Timestamp("2026-01-01")
                + pd.Timedelta(days=i),
                "volume": 1000,
            }
        )

    df = pd.DataFrame(rows)

    result = calculate_volume_features(df)

    assert "volume_sma_20" in result.columns
    assert "relative_volume" in result.columns
    assert "volume_spike" in result.columns

    # Once 20 observations exist, volume SMA should be available
    assert pd.notna(result.loc[19, "volume_sma_20"])

    # Equal current volume and SMA => relative volume = 1
    assert result.loc[19, "relative_volume"] == 1.0

    # 1.0 is below the 1.5 spike threshold
    assert result.loc[19, "volume_spike"] == 0

