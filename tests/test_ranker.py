import pandas as pd

from screening.ranker import calculate_ai_score, rank_stocks


def create_test_data():
    return pd.DataFrame(
        {
            "symbol": [
                "NSE:TEST1-EQ",
                "NSE:TEST2-EQ",
                "NSE:TEST3-EQ",
            ],
            "up_probability": [
                0.90,
                0.60,
                0.30,
            ],
            "rsi_14": [
                55.0,
                45.0,
                75.0,
            ],
            "close": [
                110.0,
                100.0,
                90.0,
            ],
            "sma_20": [
                105.0,
                105.0,
                100.0,
            ],
            "sma_50": [
                100.0,
                100.0,
                105.0,
            ],
            "ema_20": [
                103.0,
                102.0,
                100.0,
            ],
            "ema_50": [
                101.0,
                101.0,
                105.0,
            ],
            "relative_volume": [
                1.8,
                1.0,
                0.5,
            ],
        }
    )


def test_calculate_ai_score_creates_required_columns():
    df = create_test_data()

    result = calculate_ai_score(df)

    assert "ml_score" in result.columns
    assert "rsi_score" in result.columns
    assert "trend_score" in result.columns
    assert "volume_score" in result.columns
    assert "ai_score" in result.columns
    assert "signal" in result.columns


def test_ai_score_is_between_zero_and_hundred():
    df = create_test_data()

    result = calculate_ai_score(df)

    assert (result["ai_score"] >= 0).all()
    assert (result["ai_score"] <= 100).all()


def test_rank_stocks_orders_highest_score_first():
    df = create_test_data()

    result = rank_stocks(df)

    assert result["rank"].tolist() == [1, 2, 3]

    assert (
        result["ai_score"].iloc[0]
        >= result["ai_score"].iloc[1]
    )

    assert (
        result["ai_score"].iloc[1]
        >= result["ai_score"].iloc[2]
    )


def test_high_probability_stock_gets_buy_signal():
    df = create_test_data()

    result = calculate_ai_score(df)

    first_stock = result[
        result["symbol"] == "NSE:TEST1-EQ"
    ].iloc[0]

    assert first_stock["signal"] == "BUY"

