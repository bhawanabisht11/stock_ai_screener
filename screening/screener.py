import pandas as pd


def screen_stocks(
    df: pd.DataFrame,
    min_volume: int = 100_000,
    min_ltq: int = 500,
) -> pd.DataFrame:
    """
    Filter stocks based on volume and LTQ.
    """

    if df.empty:
        return df

    result = df[
        (df["volume"] >= min_volume)
        & (df["ltq"] >= min_ltq)
    ].copy()

    return result