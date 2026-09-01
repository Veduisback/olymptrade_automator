import csv
from pathlib import Path

import numpy as np

from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix


SESSION_1 = Path("data/ASIA_X_20260811_110512.csv")
SESSION_2 = Path("data/ASIA_X_20260811_145230.csv")

EARLY_WINDOW = 3.0
TRADE_DURATION = 15.0

# We only allow a trade when the first 3 seconds
# move strongly enough.
STRONG_THRESHOLD = 0.05


def load_quotes(path):
    quotes = []

    with open(path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)

        for row in reader:
            quotes.append({
                "timestamp": float(row["timestamp"]),
                "price": float(row["price"]),
            })

    return quotes


def find_index(quotes, start, target_time):

    for i in range(start, len(quotes)):

        if quotes[i]["timestamp"] >= target_time:
            return i

    return None


def historical_index(quotes, start, target_time):

    for i in range(start, -1, -1):

        if quotes[i]["timestamp"] <= target_time:
            return i

    return None


def price_return(current, old):

    if old == 0:
        return 0.0

    return (current - old) / old


def build_dataset(quotes):

    X = []
    y = []

    i = 0

    while i < len(quotes):

        start_time = quotes[i]["timestamp"]
        start_price = quotes[i]["price"]

        # --------------------------------------------------
        # 3 SECOND OBSERVATION
        # --------------------------------------------------

        signal_i = find_index(
            quotes,
            i + 1,
            start_time + EARLY_WINDOW
        )

        if signal_i is None:
            break

        signal_time = quotes[signal_i]["timestamp"]
        signal_price = quotes[signal_i]["price"]

        early_move = signal_price - start_price

        # Only construct examples where the early signal
        # is strong enough to be considered a trade setup.
        if abs(early_move) < STRONG_THRESHOLD:
            i += 1
            continue

        # --------------------------------------------------
        # FUTURE LABEL
        # --------------------------------------------------

        expiry_i = find_index(
            quotes,
            signal_i + 1,
            signal_time + TRADE_DURATION
        )

        if expiry_i is None:
            break

        expiry_price = quotes[expiry_i]["price"]

        future_move = expiry_price - signal_price

        if future_move > 0:
            label = 1       # BUY

        elif future_move < 0:
            label = -1      # SELL

        else:
            label = 0       # WAIT

        # --------------------------------------------------
        # HISTORICAL FEATURES
        # --------------------------------------------------

        features = []

        # Early movement itself.
        features.append(
            price_return(signal_price, start_price)
        )

        # Historical momentum.
        for seconds in [5, 10, 20, 30]:

            past_i = historical_index(
                quotes,
                signal_i - 1,
                signal_time - seconds
            )

            if past_i is None:
                features.append(0.0)
            else:
                features.append(
                    price_return(
                        signal_price,
                        quotes[past_i]["price"]
                    )
                )

        # Recent tick returns.
        for ticks in [1, 2, 3, 5, 10, 20]:

            past_i = signal_i - ticks

            if past_i >= 0:

                features.append(
                    price_return(
                        signal_price,
                        quotes[past_i]["price"]
                    )
                )

            else:
                features.append(0.0)

        # Recent volatility.
        for ticks in [5, 10, 20]:

            start = max(
                0,
                signal_i - ticks
            )

            prices = [
                quotes[j]["price"]
                for j in range(
                    start,
                    signal_i + 1
                )
            ]

            if len(prices) > 1:

                returns = [
                    price_return(
                        prices[j],
                        prices[j - 1]
                    )
                    for j in range(
                        1,
                        len(prices)
                    )
                ]

                features.append(
                    float(np.std(returns))
                )

            else:
                features.append(0.0)

        # Tick imbalance.
        start = max(
            0,
            signal_i - 20
        )

        window = [
            quotes[j]["price"]
            for j in range(
                start,
                signal_i + 1
            )
        ]

        up = 0
        down = 0

        for j in range(1, len(window)):

            if window[j] > window[j - 1]:
                up += 1

            elif window[j] < window[j - 1]:
                down += 1

        total = up + down

        if total:

            imbalance = (
                up - down
            ) / total

        else:
            imbalance = 0.0

        features.append(imbalance)

        # Quote rate.
        if signal_i >= 20:

            dt = (
                quotes[signal_i]["timestamp"]
                - quotes[signal_i - 20]["timestamp"]
            )

            if dt > 0:

                quote_rate = 20 / dt

            else:
                quote_rate = 0.0

        else:
            quote_rate = 0.0

        features.append(quote_rate)

        X.append(features)
        y.append(label)

        # No overlapping examples.
        i = expiry_i + 1

    return (
        np.asarray(X),
        np.asarray(y),
    )


def run_test(train_name, X_train, y_train,
             test_name, X_test, y_test):

    print()
    print("=" * 75)
    print(
        f"TRAIN: {train_name}"
    )
    print(
        f"TEST : {test_name}"
    )
    print("=" * 75)

    print(
        f"Train samples: {len(X_train)}"
    )

    print(
        f"Test samples:  {len(X_test)}"
    )

    print()
    print("Test target distribution")

    for label, name in [
        (1, "BUY"),
        (0, "WAIT"),
        (-1, "SELL"),
    ]:

        count = np.sum(
            y_test == label
        )

        print(
            f"{name:5s}: "
            f"{count:5d} "
            f"({count / len(y_test):.2%})"
        )

    # --------------------------------------------------
    # BASELINE
    # --------------------------------------------------

    majority = max(
        [-1, 0, 1],
        key=lambda x:
        np.sum(y_train == x)
    )

    baseline = np.full(
        len(y_test),
        majority
    )

    baseline_accuracy = accuracy_score(
        y_test,
        baseline
    )

    print()
    print(
        f"Baseline accuracy: "
        f"{baseline_accuracy:.4f}"
    )

    # --------------------------------------------------
    # RANDOM FOREST
    # --------------------------------------------------

    rf = RandomForestClassifier(
        n_estimators=300,
        max_depth=6,
        min_samples_leaf=8,
        random_state=42,
        n_jobs=-1,
        class_weight="balanced",
    )

    rf.fit(
        X_train,
        y_train
    )

    predictions = rf.predict(
        X_test
    )

    accuracy = accuracy_score(
        y_test,
        predictions
    )

    print()
    print("RANDOM FOREST")
    print(
        f"Accuracy: {accuracy:.4f}"
    )

    print(
        classification_report(
            y_test,
            predictions,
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
            predictions,
            labels=[1, 0, -1],
        )
    )

    # --------------------------------------------------
    # GRADIENT BOOSTING
    # --------------------------------------------------

    gb = GradientBoostingClassifier(
        n_estimators=150,
        learning_rate=0.05,
        max_depth=2,
        random_state=42,
    )

    gb.fit(
        X_train,
        y_train
    )

    predictions = gb.predict(
        X_test
    )

    accuracy = accuracy_score(
        y_test,
        predictions
    )

    print()
    print("GRADIENT BOOSTING")
    print(
        f"Accuracy: {accuracy:.4f}"
    )

    print(
        classification_report(
            y_test,
            predictions,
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
            predictions,
            labels=[1, 0, -1],
        )
    )


def main():

    print()
    print("=" * 75)
    print("CROSS-SESSION STRICT ML TEST")
    print("=" * 75)

    q1 = load_quotes(
        SESSION_1
    )

    q2 = load_quotes(
        SESSION_2
    )

    print(
        f"Session 1 quotes: {len(q1)}"
    )

    print(
        f"Session 2 quotes: {len(q2)}"
    )

    X1, y1 = build_dataset(q1)
    X2, y2 = build_dataset(q2)

    print(
        f"Session 1 examples: {len(X1)}"
    )

    print(
        f"Session 2 examples: {len(X2)}"
    )

    # Session 1 -> Session 2
    run_test(
        "SESSION 1",
        X1,
        y1,
        "SESSION 2",
        X2,
        y2,
    )

    # Session 2 -> Session 1
    run_test(
        "SESSION 2",
        X2,
        y2,
        "SESSION 1",
        X1,
        y1,
    )


if __name__ == "__main__":
    main()