import csv
from pathlib import Path

DATA_FILE = Path("data/ASIA_X_20260811_165644.csv")

EARLY_TIME = 3.0
FUTURE_TIME = 15.0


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


def find_price_at_or_after(quotes, start, target_time):

    for i in range(start, len(quotes)):

        if quotes[i]["timestamp"] >= target_time:
            return i

    return None


def main():

    quotes = load_quotes()

    print("=" * 70)
    print("3-SECOND EARLY MOVEMENT ANALYSIS")
    print("=" * 70)

    print(f"Raw quotes: {len(quotes)}")
    print()

    # --------------------------------------------------
    # Buckets
    # --------------------------------------------------

    buckets = {
        "strong_green": [],
        "weak_green": [],
        "neutral": [],
        "weak_red": [],
        "strong_red": [],
    }

    # --------------------------------------------------
    # Build observations
    # --------------------------------------------------

    for i in range(len(quotes)):

        start_time = quotes[i]["timestamp"]
        start_price = quotes[i]["price"]

        early_index = find_price_at_or_after(
            quotes,
            i + 1,
            start_time + EARLY_TIME,
        )

        future_index = find_price_at_or_after(
            quotes,
            i + 1,
            start_time + FUTURE_TIME,
        )

        if early_index is None or future_index is None:
            continue

        early_price = quotes[early_index]["price"]
        future_price = quotes[future_index]["price"]

        early_change = early_price - start_price
        future_change = future_price - start_price

        # ----------------------------------------------
        # Bucket early movement
        # ----------------------------------------------

        if early_change >= 0.05:
            bucket = "strong_green"

        elif early_change > 0:
            bucket = "weak_green"

        elif early_change <= -0.05:
            bucket = "strong_red"

        elif early_change < 0:
            bucket = "weak_red"

        else:
            bucket = "neutral"

        buckets[bucket].append(
            future_change
        )

    # --------------------------------------------------
    # Results
    # --------------------------------------------------

    print(
        f"{'Bucket':15s}"
        f"{'Samples':>10s}"
        f"{'UP':>12s}"
        f"{'DOWN':>12s}"
        f"{'Win rate':>12s}"
    )

    print("-" * 70)

    for bucket in [
        "strong_green",
        "weak_green",
        "neutral",
        "weak_red",
        "strong_red",
    ]:

        values = buckets[bucket]

        if not values:
            continue

        up = sum(
            1 for x in values
            if x > 0
        )

        down = sum(
            1 for x in values
            if x < 0
        )

        total = up + down

        win_rate = (
            up / total
            if total
            else 0
        )

        print(
            f"{bucket:15s}"
            f"{len(values):10d}"
            f"{up:12d}"
            f"{down:12d}"
            f"{win_rate:11.2%}"
        )

    # --------------------------------------------------
    # Strategy simulation
    # --------------------------------------------------

    print()
    print("=" * 70)
    print("EARLY-MOVEMENT STRATEGY")
    print("=" * 70)

    wins = 0
    losses = 0

    for bucket in [
        "strong_green",
        "weak_green",
        "neutral",
        "weak_red",
        "strong_red",
    ]:

        values = buckets[bucket]

        for future_change in values:

            if bucket in [
                "strong_green",
                "weak_green",
            ]:

                prediction_up = True

            elif bucket in [
                "strong_red",
                "weak_red",
            ]:

                prediction_up = False

            else:
                continue

            actual_up = future_change > 0

            if prediction_up == actual_up:
                wins += 1
            else:
                losses += 1

    total = wins + losses

    print(f"Trades:    {total}")
    print(f"Wins:      {wins}")
    print(f"Losses:    {losses}")

    if total:
        print(
            f"Win rate:  {wins / total:.2%}"
        )

        print(
            f"Break-even: 54.05%"
        )

    print("=" * 70)


if __name__ == "__main__":
    main()