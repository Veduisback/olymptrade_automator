import csv
import math
from pathlib import Path

INPUT_FILE = Path("data/ASIA_X_20260811_110512.csv")
OUTPUT_FILE = Path("data/features_15s.csv")

HORIZON = 15.0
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


def mean(values):
    return sum(values) / len(values) if values else 0.0


def std(values):
    if len(values) < 2:
        return 0.0

    avg = mean(values)

    variance = sum(
        (x - avg) ** 2
        for x in values
    ) / len(values)

    return math.sqrt(variance)


def return_between(quotes, current_index, lookback):
    if current_index < lookback:
        return 0.0

    old_price = quotes[
        current_index - lookback
    ]["price"]

    current_price = quotes[
        current_index
    ]["price"]

    if old_price == 0:
        return 0.0

    return (
        current_price - old_price
    ) / old_price


def find_future_price(quotes, index):
    current_time = quotes[index]["timestamp"]

    for j in range(index + 1, len(quotes)):

        # Reject a label if we cross a large
        # missing-data gap.
        gap = (
            quotes[j]["timestamp"]
            - quotes[j - 1]["timestamp"]
        )

        if gap > MAX_GAP:
            return None

        if (
            quotes[j]["timestamp"]
            - current_time
            >= HORIZON
        ):
            return quotes[j]["price"]

    return None


def build_features(quotes):

    rows = []

    for i in range(1, len(quotes)):

        current = quotes[i]
        previous = quotes[i - 1]

        current_price = current["price"]

        interval = (
            current["timestamp"]
            - previous["timestamp"]
        )

        if interval <= 0 or interval > MAX_GAP:
            continue

        future_price = find_future_price(
            quotes,
            i
        )

        if future_price is None:
            continue

        # --------------------------------------------------
        # RETURNS
        # --------------------------------------------------

        r1 = return_between(
            quotes, i, 1
        )

        r2 = return_between(
            quotes, i, 2
        )

        r3 = return_between(
            quotes, i, 3
        )

        r5 = return_between(
            quotes, i, 5
        )

        r10 = return_between(
            quotes, i, 10
        )

        r20 = return_between(
            quotes, i, 20
        )

        # --------------------------------------------------
        # ACCELERATION
        # --------------------------------------------------

        acceleration = r1 - (
            return_between(
                quotes, i - 1, 1
            )
            if i >= 2
            else 0.0
        )

        # --------------------------------------------------
        # RECENT PRICE WINDOWS
        # --------------------------------------------------

        prices_5 = [
            quotes[k]["price"]
            for k in range(
                max(0, i - 5),
                i + 1
            )
        ]

        prices_10 = [
            quotes[k]["price"]
            for k in range(
                max(0, i - 10),
                i + 1
            )
        ]

        prices_20 = [
            quotes[k]["price"]
            for k in range(
                max(0, i - 20),
                i + 1
            )
        ]

        # --------------------------------------------------
        # VOLATILITY
        # --------------------------------------------------

        volatility_5 = std(
            prices_5
        )

        volatility_10 = std(
            prices_10
        )

        volatility_20 = std(
            prices_20
        )

        # --------------------------------------------------
        # RANGE
        # --------------------------------------------------

        range_5 = (
            max(prices_5)
            - min(prices_5)
        )

        range_10 = (
            max(prices_10)
            - min(prices_10)
        )

        range_20 = (
            max(prices_20)
            - min(prices_20)
        )

        # --------------------------------------------------
        # POSITION INSIDE RECENT RANGE
        # --------------------------------------------------

        if range_10 > 0:

            range_position = (
                current_price
                - min(prices_10)
            ) / range_10

        else:

            range_position = 0.5

        # --------------------------------------------------
        # TICK DIRECTIONS
        # --------------------------------------------------

        directions = []

        for k in range(
            max(1, i - 10),
            i + 1
        ):

            change = (
                quotes[k]["price"]
                - quotes[k - 1]["price"]
            )

            if change > 0:
                directions.append(1)

            elif change < 0:
                directions.append(-1)

            else:
                directions.append(0)

        up_ticks = sum(
            1
            for d in directions
            if d > 0
        )

        down_ticks = sum(
            1
            for d in directions
            if d < 0
        )

        total_directional_ticks = (
            up_ticks + down_ticks
        )

        if total_directional_ticks > 0:

            tick_imbalance = (
                up_ticks - down_ticks
            ) / total_directional_ticks

        else:

            tick_imbalance = 0.0

        # --------------------------------------------------
        # QUOTE RATE
        # --------------------------------------------------

        if len(prices_10) > 1:

            window_time = (
                quotes[i]["timestamp"]
                - quotes[
                    max(0, i - 10)
                ]["timestamp"]
            )

            if window_time > 0:

                quote_rate = (
                    len(prices_10)
                    / window_time
                )

            else:

                quote_rate = 0.0

        else:

            quote_rate = 0.0

        # --------------------------------------------------
        # FUTURE TARGET
        # --------------------------------------------------

        future_change = (
            future_price
            - current_price
        )

        if future_change > 0:
            target = 1
        else:
            target = 0

        rows.append({

            "timestamp": current["timestamp"],
            "price": current_price,

            "return_1": r1,
            "return_2": r2,
            "return_3": r3,
            "return_5": r5,
            "return_10": r10,
            "return_20": r20,

            "acceleration": acceleration,

            "volatility_5": volatility_5,
            "volatility_10": volatility_10,
            "volatility_20": volatility_20,

            "range_5": range_5,
            "range_10": range_10,
            "range_20": range_20,

            "range_position": range_position,

            "up_ticks": up_ticks,
            "down_ticks": down_ticks,
            "tick_imbalance": tick_imbalance,

            "quote_rate": quote_rate,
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

    fieldnames = list(
        rows[0].keys()
    )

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


def main():

    print("Loading raw quote data...")

    quotes = load_quotes(
        INPUT_FILE
    )

    print(
        f"Loaded {len(quotes)} quotes."
    )

    print(
        "Building v2 feature dataset..."
    )

    rows = build_features(
        quotes
    )

    save_dataset(
        rows,
        OUTPUT_FILE
    )

    print()
    print("=" * 60)
    print("V2 FEATURE DATASET")
    print("=" * 60)

    print(
        f"Rows: {len(rows)}"
    )

    if rows:

        up = sum(
            row["target"] == 1
            for row in rows
        )

        down = len(rows) - up

        print(
            f"UP:   {up}"
        )

        print(
            f"DOWN: {down}"
        )

        print(
            f"UP ratio: "
            f"{up / len(rows):.2%}"
        )

        print()
        print("Features:")

        for key in rows[0]:
            print(
                f"  {key}"
            )

    print("=" * 60)

    print(
        f"\nSaved: {OUTPUT_FILE}"
    )


if __name__ == "__main__":
    main()