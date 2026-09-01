import csv
import statistics
from pathlib import Path

FILES = {
    "SESSION_1": Path(
        "data/ASIA_X_20260811_110512.csv"
    ),
    "SESSION_2": Path(
        "data/ASIA_X_20260811_145230.csv"
    ),
}


def load(path):
    rows = []

    with open(path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)

        for row in reader:
            rows.append({
                "timestamp": float(row["timestamp"]),
                "price": float(row["price"]),
            })

    return rows


def analyze(name, quotes):

    prices = [
        q["price"]
        for q in quotes
    ]

    timestamps = [
        q["timestamp"]
        for q in quotes
    ]

    intervals = [
        timestamps[i] - timestamps[i - 1]
        for i in range(1, len(timestamps))
        if timestamps[i] > timestamps[i - 1]
    ]

    tick_moves = [
        prices[i] - prices[i - 1]
        for i in range(1, len(prices))
    ]

    abs_moves = [
        abs(x)
        for x in tick_moves
    ]

    # 3-second movement
    early_moves = []

    i = 0

    while i < len(quotes):

        target = quotes[i]["timestamp"] + 3.0

        j = i + 1

        while (
            j < len(quotes)
            and quotes[j]["timestamp"] < target
        ):
            j += 1

        if j < len(quotes):

            movement = (
                quotes[j]["price"]
                - quotes[i]["price"]
            )

            early_moves.append(movement)

        i += 1

    # 15-second future movement
    future_moves = []

    i = 0

    while i < len(quotes):

        target = quotes[i]["timestamp"] + 15.0

        j = i + 1

        while (
            j < len(quotes)
            and quotes[j]["timestamp"] < target
        ):
            j += 1

        if j < len(quotes):

            movement = (
                quotes[j]["price"]
                - quotes[i]["price"]
            )

            future_moves.append(movement)

        i += 1

    strong_red = [
        x for x in early_moves
        if x <= -0.05
    ]

    strong_green = [
        x for x in early_moves
        if x >= 0.05
    ]

    future_after_red = []

    i = 0

    while i < len(quotes):

        target = quotes[i]["timestamp"] + 3.0

        j = i + 1

        while (
            j < len(quotes)
            and quotes[j]["timestamp"] < target
        ):
            j += 1

        if j >= len(quotes):
            break

        early = (
            quotes[j]["price"]
            - quotes[i]["price"]
        )

        if early <= -0.05:

            expiry_target = (
                quotes[j]["timestamp"] + 15.0
            )

            k = j + 1

            while (
                k < len(quotes)
                and quotes[k]["timestamp"]
                < expiry_target
            ):
                k += 1

            if k < len(quotes):

                future = (
                    quotes[k]["price"]
                    - quotes[j]["price"]
                )

                future_after_red.append(future)

        i += 1

    print()
    print("=" * 75)
    print(name)
    print("=" * 75)

    duration = (
        timestamps[-1] - timestamps[0]
    )

    print(
        f"Quotes:              {len(quotes)}"
    )

    print(
        f"Duration:            {duration / 60:.2f} minutes"
    )

    print(
        f"Mean interval:       "
        f"{statistics.mean(intervals):.4f}s"
    )

    print(
        f"Median interval:     "
        f"{statistics.median(intervals):.4f}s"
    )

    print(
        f"Mean |tick move|:    "
        f"{statistics.mean(abs_moves):.5f}"
    )

    print(
        f"Median |tick move|:  "
        f"{statistics.median(abs_moves):.5f}"
    )

    print()
    print("3-SECOND MOVEMENT")

    print(
        f"Samples:             {len(early_moves)}"
    )

    print(
        f"Mean:                "
        f"{statistics.mean(early_moves):.5f}"
    )

    print(
        f"Median:              "
        f"{statistics.median(early_moves):.5f}"
    )

    print(
        f"Std:                 "
        f"{statistics.stdev(early_moves):.5f}"
    )

    print(
        f"Strong red:          "
        f"{len(strong_red)}"
    )

    print(
        f"Strong green:        "
        f"{len(strong_green)}"
    )

    print()
    print("15-SECOND MOVEMENT")

    print(
        f"Mean:                "
        f"{statistics.mean(future_moves):.5f}"
    )

    print(
        f"Median:              "
        f"{statistics.median(future_moves):.5f}"
    )

    print(
        f"Std:                 "
        f"{statistics.stdev(future_moves):.5f}"
    )

    print()
    print("STRONG RED → NEXT 15s")

    print(
        f"Signals:             "
        f"{len(future_after_red)}"
    )

    if future_after_red:

        wins = sum(
            x < 0
            for x in future_after_red
        )

        print(
            f"SELL wins:           "
            f"{wins}"
        )

        print(
            f"SELL win rate:       "
            f"{wins / len(future_after_red):.2%}"
        )

        print(
            f"Mean future move:    "
            f"{statistics.mean(future_after_red):.5f}"
        )

        print(
            f"Median future move:  "
            f"{statistics.median(future_after_red):.5f}"
        )


def main():

    for name, path in FILES.items():

        quotes = load(path)

        analyze(
            name,
            quotes
        )


if __name__ == "__main__":
    main()