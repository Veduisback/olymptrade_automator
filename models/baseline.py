import csv
from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline


DATA_FILE = Path("data/features_v2.csv")

FEATURES = [
    "return_1",
    "return_2",
    "return_3",
    "return_5",
    "return_10",
    "return_20",
    "acceleration",
    "volatility_5",
    "volatility_10",
    "volatility_20",
    "range_5",
    "range_10",
    "range_20",
    "range_position",
    "up_ticks",
    "down_ticks",
    "tick_imbalance",
    "quote_rate",
    "interval",
]

TRAIN_RATIO = 0.80


def load_data():

    rows = []

    with open(DATA_FILE, "r", encoding="utf-8") as f:

        reader = csv.DictReader(f)

        for row in reader:
            rows.append(row)

    X = np.array([
        [
            float(row[feature])
            for feature in FEATURES
        ]
        for row in rows
    ])

    y = np.array([
        int(row["target"])
        for row in rows
    ])

    return X, y


def evaluate(name, model, X_train, y_train, X_test, y_test):

    model.fit(
        X_train,
        y_train
    )

    predictions = model.predict(
        X_test
    )

    accuracy = accuracy_score(
        y_test,
        predictions
    )

    print()
    print("=" * 60)
    print(name)
    print("=" * 60)

    print(
        f"Accuracy: {accuracy:.2%}"
    )

    print()
    print("Confusion matrix:")

    print(
        confusion_matrix(
            y_test,
            predictions
        )
    )

    print()
    print(
        classification_report(
            y_test,
            predictions,
            target_names=[
                "DOWN",
                "UP"
            ],
            zero_division=0
        )
    )

    return accuracy


def main():

    print("Loading feature dataset...")

    X, y = load_data()

    print(
        f"Rows: {len(X)}"
    )

    # ---------------------------------------------------------
    # TIME-BASED SPLIT
    # ---------------------------------------------------------
    #
    # IMPORTANT:
    # We deliberately DO NOT shuffle the data.
    #
    # Earlier observations -> training
    # Later observations  -> testing
    #
    # This better represents how the automator will actually
    # operate in the future.
    # ---------------------------------------------------------

    split = int(
        len(X) * TRAIN_RATIO
    )

    X_train = X[:split]
    y_train = y[:split]

    X_test = X[split:]
    y_test = y[split:]

    print()
    print(
        f"Training rows: {len(X_train)}"
    )

    print(
        f"Testing rows:  {len(X_test)}"
    )

    baseline = max(
        np.mean(y_test),
        1 - np.mean(y_test)
    )

    print()
    print(
        f"Majority baseline: {baseline:.2%}"
    )

    # ---------------------------------------------------------
    # MODELS
    # ---------------------------------------------------------

    models = [

        (
            "Logistic Regression",
            make_pipeline(
                StandardScaler(),
                LogisticRegression(
                    max_iter=1000
                )
            )
        ),

        (
            "Random Forest",
            RandomForestClassifier(
                n_estimators=300,
                max_depth=6,
                min_samples_leaf=10,
                random_state=42,
                n_jobs=-1
            )
        ),

        (
            "Gradient Boosting",
            GradientBoostingClassifier(
                n_estimators=150,
                max_depth=3,
                learning_rate=0.05,
                random_state=42
            )
        ),
    ]

    results = []

    for name, model in models:

        accuracy = evaluate(
            name,
            model,
            X_train,
            y_train,
            X_test,
            y_test
        )

        results.append(
            (name, accuracy)
        )

    # ---------------------------------------------------------
    # SUMMARY
    # ---------------------------------------------------------

    print()
    print("=" * 60)
    print("RESULT SUMMARY")
    print("=" * 60)

    print(
        f"Baseline: {baseline:.2%}"
    )

    for name, accuracy in results:

        difference = (
            accuracy - baseline
        )

        print(
            f"{name:25s} "
            f"{accuracy:.2%} "
            f"({difference:+.2%})"
        )

    print("=" * 60)


if __name__ == "__main__":
    main()