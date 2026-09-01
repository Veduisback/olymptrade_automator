import csv
from pathlib import Path

import numpy as np

from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)
from sklearn.model_selection import train_test_split


DATA_FILE = Path("data/features_v2.csv")

THRESHOLD = 0.05


def load_data():
    X = []
    y = []

    with open(DATA_FILE, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)

        rows = list(reader)

    # Only numeric feature columns.
    excluded = {
    "timestamp",
    "future_price",
    "future_change",
    "target",
    "label",
    "time",
    "date",
}

    feature_names = []

    for key in rows[0].keys():
        if key in excluded:
            continue

        try:
            float(rows[0][key])
            feature_names.append(key)
        except (ValueError, TypeError):
            pass

    for row in rows:
        features = []

        valid = True

        for name in feature_names:
            try:
                value = float(row[name])

                if not np.isfinite(value):
                    valid = False
                    break

                features.append(value)

            except (ValueError, TypeError):
                valid = False
                break

        if not valid:
            continue

        change = float(row["future_change"])

        if change >= THRESHOLD:
            label = 1       # BUY

        elif change <= -THRESHOLD:
            label = -1      # SELL

        else:
            label = 0       # WAIT

        X.append(features)
        y.append(label)

    return np.array(X), np.array(y), feature_names


def main():

    print()
    print("=" * 70)
    print("3-CLASS MARKET TARGET EXPERIMENT")
    print("=" * 70)

    X, y, feature_names = load_data()

    print(f"Observations: {len(X)}")
    print(f"Features:     {len(feature_names)}")

    print()
    print("Target distribution")
    print("-" * 70)

    for label, name in [
        (1, "BUY"),
        (0, "WAIT"),
        (-1, "SELL"),
    ]:

        count = np.sum(y == label)

        print(
            f"{name:5s}: "
            f"{count:5d} "
            f"({count / len(y):.2%})"
        )

    # Chronological split.
    split = int(len(X) * 0.8)

    X_train = X[:split]
    X_test = X[split:]

    y_train = y[:split]
    y_test = y[split:]

    print()
    print(f"Train samples: {len(X_train)}")
    print(f"Test samples:  {len(X_test)}")

    # ---------------------------------------------------------
    # Baseline
    # ---------------------------------------------------------

    majority = max(
        [-1, 0, 1],
        key=lambda label: np.sum(y_train == label)
    )

    baseline_predictions = np.full(
        len(y_test),
        majority
    )

    baseline_accuracy = accuracy_score(
        y_test,
        baseline_predictions
    )

    print()
    print("=" * 70)
    print("BASELINE")
    print("=" * 70)

    print(
        f"Majority class: {majority}"
    )

    print(
        f"Accuracy:       {baseline_accuracy:.4f}"
    )

    # ---------------------------------------------------------
    # Random Forest
    # ---------------------------------------------------------

    print()
    print("=" * 70)
    print("RANDOM FOREST")
    print("=" * 70)

    rf = RandomForestClassifier(
        n_estimators=300,
        random_state=42,
        n_jobs=-1,
        class_weight="balanced",
    )

    rf.fit(X_train, y_train)

    rf_predictions = rf.predict(X_test)

    rf_accuracy = accuracy_score(
        y_test,
        rf_predictions
    )

    print(
        f"Accuracy: {rf_accuracy:.4f}"
    )

    print()
    print("Classification report")

    print(
        classification_report(
            y_test,
            rf_predictions,
            labels=[1, 0, -1],
            target_names=[
                "BUY",
                "WAIT",
                "SELL",
                ],
            zero_division=0,
        )
    )

    print("Confusion matrix")
    print(
        confusion_matrix(
            y_test,
            rf_predictions,
            labels=[1, 0, -1],
        )
    )

    # ---------------------------------------------------------
    # Gradient Boosting
    # ---------------------------------------------------------

    print()
    print("=" * 70)
    print("GRADIENT BOOSTING")
    print("=" * 70)

    gb = GradientBoostingClassifier(
        n_estimators=200,
        learning_rate=0.05,
        max_depth=3,
        random_state=42,
    )

    gb.fit(X_train, y_train)

    gb_predictions = gb.predict(X_test)

    gb_accuracy = accuracy_score(
        y_test,
        gb_predictions
    )

    print(
        f"Accuracy: {gb_accuracy:.4f}"
    )

    print()
    print("Classification report")

    print(
        classification_report(
            y_test,
            gb_predictions,
            labels=[1, 0, -1],
            target_names=[
                "BUY",
                "WAIT",
                "SELL",
            ],
            zero_division=0,
        )
    )

    print("Confusion matrix")

    print(
        confusion_matrix(
            y_test,
            gb_predictions,
            labels=[1, 0, -1],
        )
    )

    print()
    print("=" * 70)
    print("SUMMARY")
    print("=" * 70)

    print(
        f"Baseline:          {baseline_accuracy:.4f}"
    )

    print(
        f"Random Forest:     {rf_accuracy:.4f}"
    )

    print(
        f"Gradient Boosting: {gb_accuracy:.4f}"
    )

    print("=" * 70)


if __name__ == "__main__":
    main()