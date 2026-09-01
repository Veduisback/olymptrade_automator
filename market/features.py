import csv
from pathlib import Path

INPUT_FILE = Path("data/ASIA_X_20260811_110512.csv")
OUTPUT_FILE = Path("data/features.csv")

HORIZON = 5.0
MAX_GAP = 2.0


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


def find_future_price(quotes, index, horizon):
    current_time = quotes[index]["timestamp"]

    for j in range(index + 1, len(quotes)):
        future_time = quotes[j]["timestamp"]

        # Don't cross a large missing-data gap.
        if future_time - quotes[j - 1]["timestamp"] > MAX_GAP:
            return None

        if future_time - current_time >= horizon:
            return quotes[j]["price"]

    return None


def calculate_return(current, previous):
    if previous == 0:
        return 0.0

    return (current - previous) / previous


def build_dataset(quotes):

    rows = []

    for i in range(1, len(quotes)):

        current = quotes[i]
        previous = quotes[i - 1]

        current_time = current["timestamp"]
        current_price = current["price"]

        interval = current_time - previous["timestamp"]

        # Ignore impossible / suspicious intervals.
        if interval <= 0 or interval > MAX_GAP:
            continue

        future_price = find_future_price(
            quotes,
            i,
            HORIZON
        )

        if future_price is None:
            continue

        # ---------------------------------------------
        # Basic momentum features
        # ---------------------------------------------

        return_1 = calculate_return(
            current_price,
            previous["price"]
        )

        return_5 = 0.0
        return_10 = 0.0

        if i >= 5:
            return_5 = calculate_return(
                current_price,
                quotes[i - 5]["price"]
            )

        if i >= 10:
            return_10 = calculate_return(
                current_price,
                quotes[i - 10]["price"]
            )

        # ---------------------------------------------
        # Recent volatility
        # ---------------------------------------------

        recent_prices = [
            quotes[k]["price"]
            for k in range(
                max(0, i - 10),
                i + 1
            )
        ]

        price_range = (
            max(recent_prices)
            - min(recent_prices)
        )

        # ---------------------------------------------
        # Future target
        # ---------------------------------------------

        future_change = (
            future_price - current_price
        )

        if future_change > 0:
            target = 1       # UP
        else:
            target = 0       # DOWN

        rows.append({
            "timestamp": current_time,
            "price": current_price,

            "return_1": return_1,
            "return_5": return_5,
            "return_10": return_10,

            "recent_range": price_range,
            "interval": interval,

            "future_price": future_price,
            "future_change": future_change,

            "target": target,
        })

    return rows


def save_dataset(rows, path):

    path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    if not rows:
        print("No rows generated.")
        return

    fieldnames = list(rows[0].keys())

    with open(
        path,
        "w",
        newline="",
        encoding="utf-8"
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=fieldnames
        )

        writer.writeheader()
        writer.writerows(rows)


def print_summary(rows):

    if not rows:
        return

    up = sum(
        1 for row in rows
        if row["target"] == 1
    )

    down = len(rows) - up

    print()
    print("=" * 60)
    print("FEATURE DATASET")
    print("=" * 60)

    print(f"Rows:        {len(rows)}")
    print(f"UP:          {up}")
    print(f"DOWN:        {down}")

    print(
        f"UP ratio:    "
        f"{up / len(rows):.2%}"
    )

    print(
        f"DOWN ratio:  "
        f"{down / len(rows):.2%}"
    )

    print()
    print("Example row:")
    print(rows[0])

    print("=" * 60)


def main():

    print("Loading raw quote data...")

    quotes = load_quotes(
        INPUT_FILE
    )

    print(
        f"Loaded {len(quotes)} quotes."
    )

    print("Building prediction dataset...")

    rows = build_dataset(
        quotes
    )

    save_dataset(
        rows,
        OUTPUT_FILE
    )

    print_summary(
        rows
    )

    print()
    print(
        f"Saved: {OUTPUT_FILE}"
    )


if __name__ == "__main__":
    main()