from data.market_data import get_mock_multi_stock_data

from indicators.technical import (
    calculate_technical_indicators,
    calculate_volume_features,
)

from features.feature_engineering import (
    create_ml_dataset,
)

from ml.train import train_model
from ml.predict import predict_stock
from screening.ranker import rank_stocks


def main():

    print("=" * 60)
    print("STOCK AI SCREENER")
    print("=" * 60)

    # ---------------------------------------------------------
    # 1. Load historical market data
    # ---------------------------------------------------------

    print("\nLoading multi-stock historical data...")

    df = get_mock_multi_stock_data()

    print("\nRaw Data Shape:")
    print(df.shape)

    # ---------------------------------------------------------
    # 2. Technical indicators
    # ---------------------------------------------------------

    print("\nCalculating technical indicators...")

    df = calculate_technical_indicators(df)

    # ---------------------------------------------------------
    # 3. Volume features
    # ---------------------------------------------------------

    print("\nCalculating volume features...")

    df = calculate_volume_features(df)

    # ---------------------------------------------------------
    # 4. Create ML dataset
    # ---------------------------------------------------------

    print("\nCreating ML dataset...")

    ml_df = create_ml_dataset(df)

    print("\nML Dataset Shape:")
    print(ml_df.shape)

    print("\nStocks:")
    print(ml_df["symbol"].value_counts())

    print("\nTarget Distribution:")
    print(ml_df["target"].value_counts())

    # ---------------------------------------------------------
    # 5. Display sample ML data
    # ---------------------------------------------------------

    print("\nSample ML Data:")

    print(
        ml_df[
            [
                "symbol",
                "timestamp",
                "close",
                "sma_20",
                "sma_50",
                "ema_20",
                "ema_50",
                "rsi_14",
                "relative_volume",
                "volume_spike",
                "target",
            ]
        ].tail(10).to_string(index=False)
    )

    # ---------------------------------------------------------
    # 6. Train ML model
    # ---------------------------------------------------------

    print("\nTraining ML model...")

    model, scaler, results = train_model(
        ml_df
    )

    # ---------------------------------------------------------
    # 7. Generate predictions
    # ---------------------------------------------------------

    
    print("\nGenerating stock predictions...")

    predictions = predict_stock(
        ml_df,
        model,
        scaler,
    )

    print("\n" + "=" * 60)
    print("STOCK PREDICTIONS")
    print("=" * 60)

    print(
        predictions[
            [
                "symbol",
                "timestamp",
                "close",
                "direction",
                "down_probability",
                "up_probability",
                "confidence",
            ]
        ].to_string(index=False)
    )

    # ---------------------------------------------------------
    # AI STOCK RANKING
    # ---------------------------------------------------------

    print("\nGenerating AI stock ranking...")

    # Get the latest row for each stock
    latest_features = (
        ml_df
        .sort_values("timestamp")
        .groupby("symbol")
        .tail(1)
        .copy()
    )

    # Merge ML predictions with technical features
    ranking_data = latest_features.merge(
        predictions[
            [
                "symbol",
                "timestamp",
                "up_probability",
                "down_probability",
                "confidence",
            ]
        ],
        on=["symbol", "timestamp"],
        how="inner",
    )

    # Calculate AI score and rank
    ranking = rank_stocks(ranking_data)

    print("\n" + "=" * 60)
    print("AI STOCK RANKING")
    print("=" * 60)

    print(
        ranking[
            [
                "rank",
                "symbol",
                "signal",
                "ai_score",
                "confidence",
                "rsi_14",
                "relative_volume",
            ]
        ].to_string(index=False)
    )


    
    # ---------------------------------------------------------
    # 8. Display predictions
    # ---------------------------------------------------------

    print("\n")
    print("=" * 60)
    print("STOCK PREDICTIONS")
    print("=" * 60)

    latest_predictions = (
        predictions
        .sort_values("timestamp")
        .groupby("symbol")
        .tail(1)
    )

    print(
        latest_predictions[
            [
                "symbol",
                "timestamp",
                "close",
                "direction",
                "down_probability",
                "up_probability",
                "confidence",
            ]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
