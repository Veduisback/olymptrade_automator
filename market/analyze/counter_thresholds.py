import csv
from pathlib import Path

RAW_FILE = Path("data/ASIA_X_20260811_110512.csv")

EARLY_WINDOW = 3.0
STRONG_THRESHOLD = 0.05
TRADE_DURATION = 15.0
COUNTER_TIME = 4.0

TEST_START_RATIO = 0.70


def load_quotes():
    quotes = []

    with open(RAW_FILE, "r", encoding="utf-8") as f:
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


def main():

    quotes = load_quotes()

    test_start = int(
        len(quotes) * TEST_START_RATIO
    )

    trades = []

    i = test_start

    while i < len(quotes):

        start_time = quotes[i]["timestamp"]
        start_price = quotes[i]["price"]

        signal_index = find_index(
            quotes,
            i + 1,
            start_time + EARLY_WINDOW
        )

        if signal_index is None:
            break

        signal_price = quotes[
            signal_index
        ]["price"]

        movement = (
            signal_price - start_price
        )

        # Strong RED only.
        if movement > -STRONG_THRESHOLD:
            i += 1
            continue

        entry_time = quotes[
            signal_index
        ]["timestamp"]

        entry_price = quotes[
            signal_index
        ]["price"]

        counter_index = find_index(
            quotes,
            signal_index + 1,
            entry_time + COUNTER_TIME
        )

        expiry_index = find_index(
            quotes,
            signal_index + 1,
            entry_time + TRADE_DURATION
        )

        if (
            counter_index is None
            or expiry_index is None
        ):
            break

        counter_price = quotes[
            counter_index
        ]["price"]

        expiry_price = quotes[
            expiry_index
        ]["price"]

        adverse = (
            counter_price - entry_price
        )

        # Only record trades that actually
        # became adverse.
        if adverse > 0:

            # What would happen if we BUY
            # at the counter point?
            counter_win = (
                expiry_price > counter_price
            )

            trades.append({
                "adverse": adverse,
                "counter_win": counter_win,
            })

        # No overlapping trades.
        i = expiry_index + 1

    print()
    print("=" * 75)
    print("COUNTER ADVERSE-MOVEMENT ANALYSIS")
    print("=" * 75)

    print(
        f"Raw quotes:        {len(quotes)}"
    )

    print(
        f"Test region:       {test_start} -> {len(quotes)}"
    )

    print(
        f"Early signal:      {EARLY_WINDOW:.1f}s"
    )

    print(
        f"Strong threshold:  {STRONG_THRESHOLD:.2f}"
    )

    print(
        f"Counter time:      {COUNTER_TIME:.1f}s"
    )

    print()
    print(
        f"Adverse trades:    {len(trades)}"
    )

    if not trades:
        print("No adverse trades found.")
        return

    thresholds = [
        0.00,
        0.005,
        0.01,
        0.02,
        0.03,
        0.05,
        0.10,
    ]

    print()
    print(
        f"{'Threshold':>10} "
        f"{'Trades':>8} "
        f"{'Wins':>8} "
        f"{'Losses':>8} "
        f"{'Win %':>10}"
    )

    print("-" * 55)

    for threshold in thresholds:

        selected = [
            t for t in trades
            if t["adverse"] >= threshold
        ]

        wins = sum(
            t["counter_win"]
            for t in selected
        )

        losses = (
            len(selected) - wins
        )

        win_rate = (
            wins / len(selected)
            if selected
            else 0
        )

        print(
            f"{threshold:10.3f}"
            f"{len(selected):8d}"
            f"{wins:8d}"
            f"{losses:8d}"
            f"{win_rate:9.2%}"
        )

    # --------------------------------------------------
    # BUCKET ANALYSIS
    # --------------------------------------------------

    buckets = [
        (0.000, 0.005),
        (0.005, 0.010),
        (0.010, 0.020),
        (0.020, 0.030),
        (0.030, 0.050),
        (0.050, float("inf")),
    ]

    print()
    print("## ADVERSE-MOVEMENT BUCKETS")
    print()

    print(
        f"{'Range':>15}"
        f"{'Trades':>8}"
        f"{'Wins':>8}"
        f"{'Losses':>8}"
        f"{'Win %':>10}"
    )

    print("-" * 55)

    for low, high in buckets:

        selected = [
            t for t in trades
            if low <= t["adverse"] < high
        ]

        wins = sum(
            t["counter_win"]
            for t in selected
        )

        losses = (
            len(selected) - wins
        )

        win_rate = (
            wins / len(selected)
            if selected
            else 0
        )

        label = (
            f"{low:.3f}-{high:.3f}"
            if high != float("inf")
            else f"{low:.3f}+"
        )

        print(
            f"{label:>15}"
            f"{len(selected):8d}"
            f"{wins:8d}"
            f"{losses:8d}"
            f"{win_rate:9.2%}"
        )

    print()
    print("=" * 75)
    print("DONE")
    print("=" * 75)


if __name__ == "__main__":
    main()