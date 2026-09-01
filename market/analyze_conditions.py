import csv
from pathlib import Path

DATA_FILE = Path("data/features_v2.csv")


def load_data():
    rows = []

    with open(DATA_FILE, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)

        for row in reader:
            try:
                rows.append({
                    key: float(value)
                    for key, value in row.items()
                    if key not in {
                        "timestamp",
                    }
                })
            except ValueError:
                continue

    return rows


def analyze_condition(rows, feature, condition_name, condition):

    selected = [
        row
        for row in rows
        if condition(row[feature])
    ]

    if not selected:
        return

    changes = [
        row["future_change"]
        for row in selected
    ]

    up = sum(
        1
        for x in changes
        if x > 0
    )

    down = sum(
        1
        for x in changes
        if x < 0
    )

    strong_up = sum(
        1
        for x in changes
        if x >= 0.05
    )

    strong_down = sum(
        1
        for x in changes
        if x <= -0.05
    )

    n = len(changes)

    mean_change = sum(changes) / n

    print(
        f"{feature:18s} "
        f"{condition_name:25s} "
        f"N={n:5d} "
        f"UP={up/n:6.2%} "
        f"DOWN={down/n:6.2%} "
        f"STRONG_UP={strong_up/n:6.2%} "
        f"STRONG_DOWN={strong_down/n:6.2%} "
        f"MEAN={mean_change:+.5f}"
    )


def main():

    rows = load_data()

    print()
    print("=" * 130)
    print("CONDITIONAL MARKET ANALYSIS")
    print("=" * 130)

    print(
        f"{'Feature':18s} "
        f"{'Condition':25s} "
        f"{'Samples':>10s} "
        f"{'UP':>9s} "
        f"{'DOWN':>9s} "
        f"{'S.UP':>9s} "
        f"{'S.DOWN':>9s} "
        f"{'Mean':>10s}"
    )

    print("-" * 130)

    # ---------------------------------------------------------
    # Volatility
    # ---------------------------------------------------------

    analyze_condition(
        rows,
        "volatility_5",
        "top 10%",
        lambda x: x >= percentile(
            [r["volatility_5"] for r in rows],
            0.90
        ),
    )

    analyze_condition(
        rows,
        "volatility_5",
        "bottom 10%",
        lambda x: x <= percentile(
            [r["volatility_5"] for r in rows],
            0.10
        ),
    )

    # ---------------------------------------------------------
    # Tick imbalance
    # ---------------------------------------------------------

    analyze_condition(
        rows,
        "tick_imbalance",
        "strong positive",
        lambda x: x >= 0.5,
    )

    analyze_condition(
        rows,
        "tick_imbalance",
        "strong negative",
        lambda x: x <= -0.5,
    )

    # ---------------------------------------------------------
    # Range position
    # ---------------------------------------------------------

    analyze_condition(
        rows,
        "range_position",
        "near top",
        lambda x: x >= 0.8,
    )

    analyze_condition(
        rows,
        "range_position",
        "near bottom",
        lambda x: x <= 0.2,
    )

    # ---------------------------------------------------------
    # Acceleration
    # ---------------------------------------------------------

    analyze_condition(
        rows,
        "acceleration",
        "positive acceleration",
        lambda x: x > 0,
    )

    analyze_condition(
        rows,
        "acceleration",
        "negative acceleration",
        lambda x: x < 0,
    )

    # ---------------------------------------------------------
    # Recent return
    # ---------------------------------------------------------

    analyze_condition(
        rows,
        "return_5",
        "positive",
        lambda x: x > 0,
    )

    analyze_condition(
        rows,
        "return_5",
        "negative",
        lambda x: x < 0,
    )

    print("=" * 130)


def percentile(values, p):

    values = sorted(values)

    index = (len(values) - 1) * p

    lower = int(index)

    upper = min(
        lower + 1,
        len(values) - 1
    )

    fraction = index - lower

    return (
        values[lower]
        + (
            values[upper]
            - values[lower]
        ) * fraction
    )


if __name__ == "__main__":
    main()