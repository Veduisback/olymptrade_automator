import csv
from pathlib import Path
import statistics

DATA_FILE = Path("data/features_v2.csv")


def percentile(values, p):
    values = sorted(values)

    index = (len(values) - 1) * p

    lower = int(index)
    upper = min(lower + 1, len(values) - 1)

    fraction = index - lower

    return (
        values[lower]
        + (values[upper] - values[lower]) * fraction
    )


def main():

    rows = []

    with open(DATA_FILE, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)

        for row in reader:
            rows.append({
                key: float(value)
                for key, value in row.items()
                if key != "timestamp"
            })

    print()
    print("=" * 90)
    print("FUTURE MOVEMENT MAGNITUDE ANALYSIS")
    print("=" * 90)

    features = [
        "volatility_5",
        "volatility_10",
        "volatility_20",
        "range_5",
        "range_10",
        "range_20",
        "quote_rate",
        "tick_imbalance",
        "acceleration",
        "return_5",
    ]

    for feature in features:

        values = [
            row[feature]
            for row in rows
        ]

        q25 = percentile(values, 0.25)
        q50 = percentile(values, 0.50)
        q75 = percentile(values, 0.75)

        print()
        print(f"## {feature}")
        print("-" * 90)

        groups = [
            ("bottom 25%", lambda x: x <= q25),
            ("middle 50%", lambda x: q25 < x < q75),
            ("top 25%", lambda x: x >= q75),
        ]

        for name, condition in groups:

            selected = [
                row
                for row in rows
                if condition(row[feature])
            ]

            magnitudes = [
                abs(row["future_change"])
                for row in selected
            ]

            if not magnitudes:
                continue

            mean_magnitude = statistics.mean(
                magnitudes
            )

            median_magnitude = statistics.median(
                magnitudes
            )

            strong_move = sum(
                1
                for x in magnitudes
                if x >= 0.05
            )

            very_strong_move = sum(
                1
                for x in magnitudes
                if x >= 0.10
            )

            n = len(magnitudes)

            print(
                f"{name:12s} "
                f"N={n:5d} "
                f"mean={mean_magnitude:.5f} "
                f"median={median_magnitude:.5f} "
                f"|move|>=0.05={strong_move/n:.2%} "
                f"|move|>=0.10={very_strong_move/n:.2%}"
            )

    print()
    print("=" * 90)


if __name__ == "__main__":
    main()