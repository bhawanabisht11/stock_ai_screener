import pandas as pd
import numpy as np
from datetime import datetime


def get_mock_market_data() -> pd.DataFrame:
    """
    Temporary market data for development.

    Later this function will be replaced by live Fyers API data.
    """

    timestamp = datetime.now()

    data = [
        {
            "symbol": "NSE:RELIANCE-EQ",
            "timestamp": timestamp,
            "ltp": 1450.50,
            "open": 1435.00,
            "high": 1462.00,
            "low": 1428.00,
            "prev_close": 1438.50,
            "volume": 250000,
            "ltq": 1200,
            "bid": 1450.40,
            "ask": 1450.60,
        },
        {
            "symbol": "NSE:TCS-EQ",
            "timestamp": timestamp,
            "ltp": 3200.75,
            "open": 3180.00,
            "high": 3220.00,
            "low": 3170.00,
            "prev_close": 3190.50,
            "volume": 180000,
            "ltq": 850,
            "bid": 3200.65,
            "ask": 3200.85,
        },
        {
            "symbol": "NSE:INFY-EQ",
            "timestamp": timestamp,
            "ltp": 1510.25,
            "open": 1498.00,
            "high": 1520.00,
            "low": 1490.00,
            "prev_close": 1500.00,
            "volume": 310000,
            "ltq": 1500,
            "bid": 1510.15,
            "ask": 1510.35,
        },
        {
            "symbol": "NSE:HDFCBANK-EQ",
            "timestamp": timestamp,
            "ltp": 1750.00,
            "open": 1745.00,
            "high": 1765.00,
            "low": 1730.00,
            "prev_close": 1748.00,
            "volume": 95000,
            "ltq": 400,
            "bid": 1749.90,
            "ask": 1750.10,
        },
        {
            "symbol": "NSE:ICICIBANK-EQ",
            "timestamp": timestamp,
            "ltp": 1250.40,
            "open": 1238.00,
            "high": 1260.00,
            "low": 1230.00,
            "prev_close": 1240.00,
            "volume": 220000,
            "ltq": 950,
            "bid": 1250.30,
            "ask": 1250.50,
        },
    ]

    return pd.DataFrame(data)




def get_mock_historical_data(
    symbol: str,
    days: int = 60,
    start_price: float = 1000.0,
) -> pd.DataFrame:
    """
    Generate mock historical OHLCV data for development/testing.

    This will later be replaced with historical market data
    obtained through the broker/data API.
    """

    dates = pd.date_range(
        end=pd.Timestamp.today(),
        periods=days,
        freq="B",
    )
    seed = sum(ord(char) for char in symbol)

    rng = np.random.default_rng(seed)

    returns = rng.normal(
        loc=0.0005,
        scale=0.02,
        size=days,
    )

    close_prices = start_price * np.cumprod(1 + returns)

    data = []

    for i, close in enumerate(close_prices):

        daily_range = abs(
            rng.normal(
                loc=0.01,
                scale=0.005,
            )
        )

        high = close * (1 + daily_range)
        low = close * (1 - daily_range)

        open_price = rng.uniform(
            low,
            high,
        )

        volume = int(
            rng.integers(
                100_000,
                1_000_000,
            )
        )

        data.append(
            {
                "symbol": symbol,
                "timestamp": dates[i],
                "open": round(open_price, 2),
                "high": round(high, 2),
                "low": round(low, 2),
                "close": round(close, 2),
                "volume": volume,
            }
        )

    return pd.DataFrame(data)

def get_mock_multi_stock_data() -> pd.DataFrame:
    """
    Generate mock historical data for multiple stocks.
    """

    stocks = {
        "NSE:RELIANCE-EQ": 1450,
        "NSE:TCS-EQ": 3200,
        "NSE:INFY-EQ": 1510,
        "NSE:HDFCBANK-EQ": 1750,
        "NSE:ICICIBANK-EQ": 1250,
    }

    frames = []

    for symbol, start_price in stocks.items():

        stock_df = get_mock_historical_data(
            symbol=symbol,
            days=500,
            start_price=start_price,
        )

        frames.append(stock_df)

    return pd.concat(
        frames,
        ignore_index=True,
    )