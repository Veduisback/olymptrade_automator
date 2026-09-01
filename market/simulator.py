import csv
from pathlib import Path

PAYOUT = 0.85
DATA_FILE = Path("data/features_15s.csv")


def load_data():
    rows = []

    with open(DATA_FILE, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)

        for row in reader:
            rows.append({
                "timestamp": float(row["timestamp"]),
                "change": float(row["future_change"]),
            })

    return rows


def simulate_always_buy(rows):
    balance = 0.0
    curve = []

    for row in rows:
        if row["change"] > 0:
            balance += PAYOUT
        else:
            balance -= 1.0

        curve.append(balance)

    return balance, curve


def simulate_always_sell(rows):
    balance = 0.0
    curve = []

    for row in rows:
        if row["change"] < 0:
            balance += PAYOUT
        else:
            balance -= 1.0

        curve.append(balance)

    return balance, curve


def simulate_direction(rows):
    """
    Simple directional strategy.

    Positive future movement -> BUY
    Negative future movement -> SELL

    This is NOT a predictive strategy.
    It is only a reference for the simulator.
    """

    balance = 0.0
    curve = []

    for row in rows:

        change = row["change"]

        if change > 0:
            balance += PAYOUT
        else:
            balance -= 1.0

        curve.append(balance)

    return balance, curve


def max_drawdown(curve):

    if not curve:
        return 0.0

    peak = curve[0]
    max_dd = 0.0

    for value in curve:

        if value > peak:
            peak = value

        drawdown = peak - value

        if drawdown > max_dd:
            max_dd = drawdown

    return max_dd


def main():

    rows = load_data()

    print()
    print("=" * 70)
    print("TRADE SIMULATOR V1")
    print("=" * 70)

    print(f"Observations: {len(rows)}")
    print(f"Payout:       {PAYOUT:.0%}")

    # --------------------------------------------------
    # ALWAYS BUY
    # --------------------------------------------------

    buy_balance, buy_curve = simulate_always_buy(rows)

    print()
    print("-" * 70)
    print("ALWAYS BUY")
    print("-" * 70)

    print(f"Final P/L:     {buy_balance:+.2f}")
    print(f"Max drawdown:  {max_drawdown(buy_curve):.2f}")

    # --------------------------------------------------
    # ALWAYS SELL
    # --------------------------------------------------

    sell_balance, sell_curve = simulate_always_sell(rows)

    print()
    print("-" * 70)
    print("ALWAYS SELL")
    print("-" * 70)

    print(f"Final P/L:     {sell_balance:+.2f}")
    print(f"Max drawdown:  {max_drawdown(sell_curve):.2f}")

    # --------------------------------------------------
    # REFERENCE DIRECTION
    # --------------------------------------------------

    direction_balance, direction_curve = simulate_direction(rows)

    print()
    print("-" * 70)
    print("DIRECTION REFERENCE")
    print("-" * 70)

    print(f"Final P/L:     {direction_balance:+.2f}")
    print(f"Max drawdown:  {max_drawdown(direction_curve):.2f}")

    print()
    print("=" * 70)


if __name__ == "__main__":
    main()