import csv
from pathlib import Path

DATA_FILE = Path("data/features_v2.csv")


def load_changes():
    changes = []

    with open(DATA_FILE, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)

        for row in reader:
            changes.append(float(row["future_change"]))

    return changes


def main():
    changes = load_changes()
    total = len(changes)

    print()
    print("=" * 70)
    print("5-SECOND TARGET THRESHOLD ANALYSIS")
    print("=" * 70)

    print(f"Observations: {total}")

    thresholds = [
        0.02,
        0.03,
        0.05,
        0.07,
        0.10,
    ]

    print()
    print(
        f"{'Threshold':>12} "
        f"{'STRONG UP':>15} "
        f"{'WAIT':>15} "
        f"{'STRONG DOWN':>15}"
    )

    print("-" * 70)

    for threshold in thresholds:

        strong_up = sum(
            1 for x in changes
            if x >= threshold
        )

        strong_down = sum(
            1 for x in changes
            if x <= -threshold
        )

        wait = total - strong_up - strong_down

        print(
            f"±{threshold:<10.2f}"
            f"{strong_up:>8} ({strong_up / total:>6.2%})"
            f"{wait:>8} ({wait / total:>6.2%})"
            f"{strong_down:>8} ({strong_down / total:>6.2%})"
        )

    print()
    print("Directional balance")
    print("-" * 70)

    for threshold in thresholds:

        up = sum(
            1 for x in changes
            if x >= threshold
        )

        down = sum(
            1 for x in changes
            if x <= -threshold
        )

        trade_count = up + down

        if trade_count == 0:
            continue

        up_pct = up / trade_count
        down_pct = down / trade_count

        print(
            f"±{threshold:.2f}: "
            f"UP {up_pct:.2%} | "
            f"DOWN {down_pct:.2%} | "
            f"trade opportunities {trade_count / total:.2%}"
        )

    print()
    print("=" * 70)


if __name__ == "__main__":
    main()