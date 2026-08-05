import joblib
import pandas as pd

from sklearn.dummy import DummyClassifier
from sklearn.ensemble import (
    RandomForestClassifier,
    GradientBoostingClassifier,
)
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
)

from sklearn.preprocessing import StandardScaler


FEATURE_COLUMNS = [
    "sma_20",
    "sma_50",
    "ema_20",
    "ema_50",
    "rsi_14",
    "relative_volume",
    "volume_spike",
]


def train_model(df: pd.DataFrame):

    df = df.copy()

    # ---------------------------------------------------------
    # Sort chronologically
    # ---------------------------------------------------------

    df = df.sort_values(
        ["timestamp", "symbol"]
    ).reset_index(drop=True)

    X = df[FEATURE_COLUMNS]
    y = df["target"]

    # ---------------------------------------------------------
    # Time-based split
    # ---------------------------------------------------------

    split_index = int(len(df) * 0.80)

    X_train = X.iloc[:split_index]
    X_test = X.iloc[split_index:]

    y_train = y.iloc[:split_index]
    y_test = y.iloc[split_index:]

    print("\nTraining samples:", len(X_train))
    print("Testing samples:", len(X_test))

    # ---------------------------------------------------------
    # Feature scaling for Logistic Regression
    # ---------------------------------------------------------

    scaler = StandardScaler()

    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # ---------------------------------------------------------
    # Models
    # ---------------------------------------------------------

    models = {

        "Baseline": DummyClassifier(
            strategy="most_frequent"
        ),

        "Logistic Regression": LogisticRegression(
            max_iter=1000,
            random_state=42,
        ),

        "Random Forest": RandomForestClassifier(
            n_estimators=200,
            max_depth=8,
            min_samples_leaf=5,
            random_state=42,
            n_jobs=-1,
        ),

        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=100,
            learning_rate=0.05,
            max_depth=3,
            random_state=42,
        ),
    }

    results = []

    trained_models = {}

    # ---------------------------------------------------------
    # Train and evaluate
    # ---------------------------------------------------------

    for name, model in models.items():

        print("\n" + "=" * 60)
        print(f"Training: {name}")
        print("=" * 60)

        # Logistic Regression needs scaled features
        if name == "Logistic Regression":

            model.fit(
                X_train_scaled,
                y_train,
            )

            predictions = model.predict(
                X_test_scaled
            )

        else:

            model.fit(
                X_train,
                y_train,
            )

            predictions = model.predict(
                X_test
            )

        # Metrics
        accuracy = accuracy_score(
            y_test,
            predictions,
        )

        precision = precision_score(
            y_test,
            predictions,
            zero_division=0,
        )

        recall = recall_score(
            y_test,
            predictions,
            zero_division=0,
        )

        f1 = f1_score(
            y_test,
            predictions,
            zero_division=0,
        )

        macro_f1 = f1_score(
            y_test,
            predictions,
            average="macro",
            zero_division=0,
        )
        print(
            f"Accuracy : {accuracy:.4f}"
        )

        print(
            f"Macro F1 : {macro_f1:.4f}"
        )

        print(
            f"Precision: {precision:.4f}"
        )

        print(
            f"Recall   : {recall:.4f}"
        )

        print(
            f"F1 Score : {f1:.4f}"
        )

        print("\nClassification Report:")

        print(
            classification_report(
                y_test,
                predictions,
                zero_division=0,
            )
        )

        print("Confusion Matrix:")

        print(
            confusion_matrix(
                y_test,
                predictions,
            )
        )

        results.append(
            {
                "model": name,
                "accuracy": accuracy,
                "precision": precision,
                "recall": recall,
                "f1_score": f1,
                "macro_f1": macro_f1,
            }
        )

        trained_models[name] = model

    # ---------------------------------------------------------
    # Results table
    # ---------------------------------------------------------

    results_df = pd.DataFrame(results)

    print("\n")
    print("=" * 70)
    print("MODEL COMPARISON")
    print("=" * 70)

    print(
        results_df.to_string(
            index=False
        )
    )

    # ---------------------------------------------------------
    # Select best model based on F1
    # ---------------------------------------------------------

    best_model_name = (
        results_df
        .sort_values(
            "macro_f1",
            ascending=False,
        )
        .iloc[0]["model"]
    )

    best_model = trained_models[
        best_model_name
    ]

    print("\nBest Model:")
    print(best_model_name)

    # ---------------------------------------------------------
    # Save best model
    # ---------------------------------------------------------

    joblib.dump(
        best_model,
        "ml/model.pkl",
    )

    joblib.dump(
        scaler,
        "ml/scaler.pkl",
    )

    joblib.dump(
        FEATURE_COLUMNS,
        "ml/features.pkl",
    )

    print("\nSaved:")

    print("ml/model.pkl")
    print("ml/scaler.pkl")
    print("ml/features.pkl")

    return (
        best_model,
        scaler,
        results_df,
    )