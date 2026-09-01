import csv
from pathlib import Path

RAW_FILE = Path("data/ASIA_X_20260811_110512.csv")

EARLY_WINDOW = 3.0
STRONG_THRESHOLD = 0.05
TRADE_DURATION = 15.0

PAYOUT = 0.85

START_RATIO = 0.70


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


def get_signal(quotes, index):

    start_time = quotes[index]["timestamp"]
    start_price = quotes[index]["price"]

    signal_index = find_index(
        quotes,
        index + 1,
        start_time + EARLY_WINDOW
    )

    if signal_index is None:
        return None

    movement = (
        quotes[signal_index]["price"]
        - start_price
    )

    if movement <= -STRONG_THRESHOLD:
        return signal_index

    return None


def main():

    quotes = load_quotes()

    total = len(quotes)

    test_start = int(
        total * START_RATIO
    )

    trades = []
    i = test_start

    while i < total:

        signal_index = get_signal(
            quotes,
            i
        )

        if signal_index is None:
            i += 1
            continue

        entry_price = quotes[
            signal_index
        ]["price"]

        entry_time = quotes[
            signal_index
        ]["timestamp"]

        expiry_index = find_index(
            quotes,
            signal_index + 1,
            entry_time + TRADE_DURATION
        )

        if expiry_index is None:
            break

        # No overlapping trades.
        if expiry_index >= total:
            break

        expiry_price = quotes[
            expiry_index
        ]["price"]

        won = (
            expiry_price < entry_price
        )

        trades.append(won)

        i = expiry_index + 1

    wins = sum(trades)
    losses = len(trades) - wins

    balance = (
        wins * PAYOUT
        - losses
    )

    peak = 0.0
    current = 0.0
    max_dd = 0.0

    for won in trades:

        if won:
            current += PAYOUT
        else:
            current -= 1.0

        peak = max(
            peak,
            current
        )

        max_dd = max(
            max_dd,
            peak - current
        )

    win_rate = (
        wins / len(trades)
        if trades else 0
    )

    print()
    print("=" * 70)
    print("SELL-ONLY STRICT WALK-FORWARD TEST")
    print("=" * 70)

    print(
        f"Raw quotes:       {total}"
    )

    print(
        f"Test region:      {test_start} -> {total}"
    )

    print(
        f"Early signal:     {EARLY_WINDOW:.1f}s"
    )

    print(
        f"Threshold:        {STRONG_THRESHOLD:.2f}"
    )

    print(
        f"Duration:         {TRADE_DURATION:.1f}s"
    )

    print()
    print(
        f"Trades:            {len(trades)}"
    )

    print(
        f"Wins:              {wins}"
    )

    print(
        f"Losses:            {losses}"
    )

    print(
        f"Win rate:          {win_rate:.2%}"
    )

    print(
        f"Break-even:        {1 / (1 + PAYOUT):.2%}"
    )

    print(
        f"Final P/L:         {balance:+.2f}"
    )

    print(
        f"Max drawdown:      {max_dd:.2f}"
    )

    print("=" * 70)


if __name__ == "__main__":
    main()