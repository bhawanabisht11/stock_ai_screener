
import pandas as pd

from screening.screener import screen_stocks


def test_screen_stocks_filters_low_volume():
    df = pd.DataFrame(
        {
            "symbol": [
                "NSE:GOOD-EQ",
                "NSE:LOWVOL-EQ",
            ],
            "volume": [
                200000,
                50000,
            ],
            "ltq": [
                1000,
                1000,
            ],
        }
    )

    result = screen_stocks(df)

    assert len(result) == 1
    assert result.iloc[0]["symbol"] == "NSE:GOOD-EQ"


def test_screen_stocks_filters_low_ltq():
    df = pd.DataFrame(
        {
            "symbol": [
                "NSE:GOOD-EQ",
                "NSE:LOWLTQ-EQ",
            ],
            "volume": [
                200000,
                200000,
            ],
            "ltq": [
                1000,
                100,
            ],
        }
    )

    result = screen_stocks(df)

    assert len(result) == 1
    assert result.iloc[0]["symbol"] == "NSE:GOOD-EQ"


def test_screen_stocks_empty_dataframe():
    df = pd.DataFrame()

    result = screen_stocks(df)

    assert result.empty

