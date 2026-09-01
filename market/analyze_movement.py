import csv
import statistics
from pathlib import Path

DATA_FILE = Path("data/features_v2.csv")


def load_changes():
    changes = []

    with open(DATA_FILE, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)

        for row in reader:
            changes.append(
                float(row["future_change"])
            )

    return changes


def percentile(values, p):
    values = sorted(values)

    if not values:
        return 0.0

    index = (len(values) - 1) * p
    lower = int(index)
    upper = min(lower + 1, len(values) - 1)

    fraction = index - lower

    return (
        values[lower]
        + (values[upper] - values[lower])
        * fraction
    )


def main():

    changes = load_changes()

    print()
    print("=" * 60)
    print("5-SECOND MOVEMENT ANALYSIS")
    print("=" * 60)

    print(f"Observations: {len(changes)}")

    print()
    print("Basic statistics")
    print("-" * 60)

    print(
        f"Mean:      {statistics.mean(changes):.6f}"
    )

    print(
        f"Median:    {statistics.median(changes):.6f}"
    )

    print(
        f"Std dev:   {statistics.stdev(changes):.6f}"
    )

    print(
        f"Minimum:   {min(changes):.6f}"
    )

    print(
        f"Maximum:   {max(changes):.6f}"
    )

    print()
    print("Percentiles")
    print("-" * 60)

    for p in [
        0.01,
        0.05,
        0.10,
        0.25,
        0.50,
        0.75,
        0.90,
        0.95,
        0.99,
    ]:

        print(
            f"{p * 100:5.0f}%: "
            f"{percentile(changes, p): .6f}"
        )

    print()
    print("Direction")
    print("-" * 60)

    up = sum(
        1 for x in changes
        if x > 0
    )

    down = sum(
        1 for x in changes
        if x < 0
    )

    flat = sum(
        1 for x in changes
        if x == 0
    )

    total = len(changes)

    print(
        f"UP:   {up:5d} "
        f"({up / total:.2%})"
    )

    print(
        f"DOWN: {down:5d} "
        f"({down / total:.2%})"
    )

    print(
        f"FLAT: {flat:5d} "
        f"({flat / total:.2%})"
    )

    print()
    print("Movement magnitude")
    print("-" * 60)

    magnitudes = [
        abs(x)
        for x in changes
    ]

    for threshold in [
        0.001,
        0.005,
        0.01,
        0.02,
        0.05,
        0.10,
    ]:

        count = sum(
            1
            for x in magnitudes
            if x >= threshold
        )

        print(
            f"|change| >= {threshold:.3f}: "
            f"{count:5d} "
            f"({count / total:.2%})"
        )

    print("=" * 60)


if __name__ == "__main__":
    main()