import csv
from pathlib import Path

DATA_FILE = Path("data/ASIA_X_20260811_110512.csv")

EARLY_TIME = 3.0
FUTURE_TIME = 15.0
SPLIT = 0.70


def load_quotes():
    quotes = []

    with open(DATA_FILE, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)

        for row in reader:
            quotes.append({
                "timestamp": float(row["timestamp"]),
                "price": float(row["price"]),
            })

    return quotes


def find_quote_at_or_after(quotes, start, target_time):
    for i in range(start, len(quotes)):
        if quotes[i]["timestamp"] >= target_time:
            return i

    return None


def classify_early_move(change):
    if change >= 0.05:
        return "strong_green"

    if change > 0:
        return "weak_green"

    if change <= -0.05:
        return "strong_red"

    if change < 0:
        return "weak_red"

    return "neutral"


def process(quotes, start, end):
    results = []

    for i in range(start, min(end, len(quotes))):

        start_time = quotes[i]["timestamp"]
        start_price = quotes[i]["price"]

        early_index = find_quote_at_or_after(
            quotes,
            i + 1,
            start_time + EARLY_TIME,
        )

        future_index = find_quote_at_or_after(
            quotes,
            i + 1,
            start_time + FUTURE_TIME,
        )

        if early_index is None or future_index is None:
            continue

        # Reject observations crossing a large data gap.
        if (
            quotes[early_index]["timestamp"]
            - start_time
            > EARLY_TIME + 2.0
        ):
            continue

        if (
            quotes[future_index]["timestamp"]
            - start_time
            > FUTURE_TIME + 2.0
        ):
            continue

        early_change = (
            quotes[early_index]["price"]
            - start_price
        )

        future_change = (
            quotes[future_index]["price"]
            - start_price
        )

        bucket = classify_early_move(
            early_change
        )

        if bucket == "neutral":
            continue

        # Green predicts UP.
        if bucket in ("strong_green", "weak_green"):
            prediction_up = True

        # Red predicts DOWN.
        else:
            prediction_up = False

        actual_up = future_change > 0

        results.append({
            "bucket": bucket,
            "prediction_up": prediction_up,
            "actual_up": actual_up,
            "future_change": future_change,
        })

    return results


def report(name, results):

    print()
    print("=" * 75)
    print(name)
    print("=" * 75)

    buckets = [
        "strong_green",
        "weak_green",
        "weak_red",
        "strong_red",
    ]

    total_wins = 0
    total_losses = 0

    for bucket in buckets:

        rows = [
            r for r in results
            if r["bucket"] == bucket
        ]

        if not rows:
            continue

        wins = sum(
            r["prediction_up"] == r["actual_up"]
            for r in rows
        )

        losses = len(rows) - wins

        win_rate = wins / len(rows)

        print(
            f"{bucket:15s}"
            f"N={len(rows):5d} "
            f"W={wins:5d} "
            f"L={losses:5d} "
            f"accuracy={win_rate:.2%}"
        )

        total_wins += wins
        total_losses += losses

    total = total_wins + total_losses

    print("-" * 75)

    if total:
        accuracy = total_wins / total

        print(f"Trades:       {total}")
        print(f"Wins:         {total_wins}")
        print(f"Losses:       {total_losses}")
        print(f"Win rate:     {accuracy:.2%}")
        print(f"Break-even:   54.05%")

        # Hypothetical unit-stake payout.
        pnl = (
            total_wins * 0.85
            - total_losses
        )

        print(f"Hypothetical P/L: {pnl:+.2f}")


def main():

    quotes = load_quotes()

    print("=" * 75)
    print("CHRONOLOGICAL 3-SECOND SIGNAL VALIDATION")
    print("=" * 75)

    print(f"Raw quotes: {len(quotes)}")

    split = int(
        len(quotes) * SPLIT
    )

    print(
        f"Training region: "
        f"0 -> {split}"
    )

    print(
        f"Test region:     "
        f"{split} -> {len(quotes)}"
    )

    # --------------------------------------------------
    # Training
    # --------------------------------------------------

    train = process(
        quotes,
        0,
        split,
    )

    # --------------------------------------------------
    # Completely unseen future region
    # --------------------------------------------------

    test = process(
        quotes,
        split,
        len(quotes),
    )

    report(
        "TRAINING REGION",
        train,
    )

    report(
        "UNSEEN TEST REGION",
        test,
    )


if __name__ == "__main__":
    main()