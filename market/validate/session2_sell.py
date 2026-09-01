import csv
from pathlib import Path

RAW_FILE = Path("data/ASIA_X_20260811_145230.csv")

EARLY_WINDOW = 3.0
STRONG_THRESHOLD = 0.05
TRADE_DURATION = 15.0
PAYOUT = 0.85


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


def main():

    quotes = load_quotes()

    # Use the first 70% only as historical context.
    # The final 30% is the unseen test region.
    test_start = int(len(quotes) * 0.70)

    trades = []

    i = test_start

    while i < len(quotes):

        start_time = quotes[i]["timestamp"]
        start_price = quotes[i]["price"]

        # --------------------------------------------------
        # 3 SECOND EARLY SIGNAL
        # --------------------------------------------------

        signal_index = find_index(
            quotes,
            i + 1,
            start_time + EARLY_WINDOW
        )

        if signal_index is None:
            break

        signal_price = quotes[signal_index]["price"]

        movement = signal_price - start_price

        # --------------------------------------------------
        # STRONG RED -> SELL
        # --------------------------------------------------

        if movement > -STRONG_THRESHOLD:
            i += 1
            continue

        entry_time = quotes[signal_index]["timestamp"]
        entry_price = quotes[signal_index]["price"]

        # --------------------------------------------------
        # 15 SECOND EXPIRY
        # --------------------------------------------------

        expiry_index = find_index(
            quotes,
            signal_index + 1,
            entry_time + TRADE_DURATION
        )

        if expiry_index is None:
            break

        expiry_price = quotes[expiry_index]["price"]

        # SELL wins if price is lower at expiry.
        won = expiry_price < entry_price

        trades.append(won)

        # Prevent overlapping trades.
        i = expiry_index + 1

    # --------------------------------------------------
    # RESULTS
    # --------------------------------------------------

    wins = sum(trades)
    losses = len(trades) - wins

    pnl = (
        wins * PAYOUT
        - losses
    )

    balance = 0.0
    peak = 0.0
    max_drawdown = 0.0

    for won in trades:

        if won:
            balance += PAYOUT
        else:
            balance -= 1.0

        peak = max(peak, balance)

        drawdown = peak - balance

        max_drawdown = max(
            max_drawdown,
            drawdown
        )

    win_rate = (
        wins / len(trades)
        if trades
        else 0.0
    )

    breakeven = 1 / (1 + PAYOUT)

    print()
    print("=" * 70)
    print("SESSION 2 — SELL-ONLY STRICT VALIDATION")
    print("=" * 70)

    print(
        f"Raw quotes:        {len(quotes)}"
    )

    print(
        f"Test region:       {test_start} -> {len(quotes)}"
    )

    print(
        f"Early signal:      {EARLY_WINDOW:.1f}s"
    )

    print(
        f"Strong threshold:  {STRONG_THRESHOLD:.2f}"
    )

    print(
        f"Trade duration:    {TRADE_DURATION:.1f}s"
    )

    print(
        f"Payout:            {PAYOUT:.0%}"
    )

    print()
    print("## RESULTS")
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
        f"Break-even:        {breakeven:.2%}"
    )

    print(
        f"Final P/L:         {pnl:+.2f}"
    )

    print(
        f"Max drawdown:      {max_drawdown:.2f}"
    )

    print()
    print("=" * 70)


if __name__ == "__main__":
    main()