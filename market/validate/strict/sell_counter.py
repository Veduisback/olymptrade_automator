import csv
from pathlib import Path

RAW_FILE = Path("data/ASIA_X_20260811_110512.csv")

EARLY_WINDOW = 3.0
STRONG_THRESHOLD = 0.05
COUNTER_TIME = 4.0
COUNTER_THRESHOLD = 0.01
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


def main():

    quotes = load_quotes()

    total = len(quotes)

    test_start = int(total * START_RATIO)

    trades = []

    i = test_start

    while i < total:

        # --------------------------------------------------
        # 3-SECOND EARLY SIGNAL
        # --------------------------------------------------

        start_time = quotes[i]["timestamp"]
        start_price = quotes[i]["price"]

        signal_index = find_index(
            quotes,
            i + 1,
            start_time + EARLY_WINDOW
        )

        if signal_index is None:
            break

        signal_price = quotes[
            signal_index
        ]["price"]

        movement = signal_price - start_price

        # SELL ONLY
        if movement > -STRONG_THRESHOLD:
            i += 1
            continue

        entry_index = signal_index

        entry_time = quotes[
            entry_index
        ]["timestamp"]

        entry_price = quotes[
            entry_index
        ]["price"]

        # --------------------------------------------------
        # COUNTER CHECK
        # --------------------------------------------------

        counter_index = find_index(
            quotes,
            entry_index + 1,
            entry_time + COUNTER_TIME
        )

        # --------------------------------------------------
        # EXPIRY
        # --------------------------------------------------

        expiry_index = find_index(
            quotes,
            entry_index + 1,
            entry_time + TRADE_DURATION
        )

        if (
            counter_index is None
            or expiry_index is None
        ):
            break

        counter_price = quotes[
            counter_index
        ]["price"]

        expiry_price = quotes[
            expiry_index
        ]["price"]

        # --------------------------------------------------
        # DETERMINE WHETHER TO COUNTER
        # --------------------------------------------------

        # For SELL:
        #
        # price rising against us
        # = adverse movement
        #
        adverse_move = (
            counter_price - entry_price
        )

        use_counter = (
            adverse_move >= COUNTER_THRESHOLD
        )

        if use_counter:

            # Counter means BUY.
            won = (
                expiry_price > counter_price
            )

        else:

            # Original SELL.
            won = (
                expiry_price < entry_price
            )

        trades.append({
            "won": won,
            "counter": use_counter,
            "adverse": adverse_move,
        })

        # No overlapping trades.
        i = expiry_index + 1

    # --------------------------------------------------
    # RESULTS
    # --------------------------------------------------

    wins = sum(
        1 for t in trades
        if t["won"]
    )

    losses = len(trades) - wins

    counters = sum(
        1 for t in trades
        if t["counter"]
    )

    balance = 0.0
    peak = 0.0
    max_drawdown = 0.0

    for trade in trades:

        if trade["won"]:
            balance += PAYOUT
        else:
            balance -= 1.0

        peak = max(
            peak,
            balance
        )

        max_drawdown = max(
            max_drawdown,
            peak - balance
        )

    win_rate = (
        wins / len(trades)
        if trades else 0
    )

    counter_rate = (
        counters / len(trades)
        if trades else 0
    )

    print()
    print("=" * 75)
    print("SELL-ONLY COUNTER STRICT WALK-FORWARD TEST")
    print("=" * 75)

    print(
        f"Raw quotes:        {total}"
    )

    print(
        f"Test region:       {test_start} -> {total}"
    )

    print(
        f"Early signal:      {EARLY_WINDOW:.1f}s"
    )

    print(
        f"Strong threshold:  {STRONG_THRESHOLD:.2f}"
    )

    print(
        f"Counter time:      {COUNTER_TIME:.1f}s"
    )

    print(
        f"Counter threshold: {COUNTER_THRESHOLD:.2f}"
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
        f"Break-even:        {1 / (1 + PAYOUT):.2%}"
    )

    print(
        f"Counters:          {counters}"
    )

    print(
        f"Counter rate:      {counter_rate:.2%}"
    )

    print(
        f"Final P/L:         {balance:+.2f}"
    )

    print(
        f"Max drawdown:      {max_drawdown:.2f}"
    )

    # --------------------------------------------------
    # INITIAL VS COUNTER RESULTS
    # --------------------------------------------------

    initial_trades = [
        t for t in trades
        if not t["counter"]
    ]

    counter_trades = [
        t for t in trades
        if t["counter"]
    ]

    print()
    print("## INITIAL SELL TRADES")

    if initial_trades:

        iw = sum(
            t["won"]
            for t in initial_trades
        )

        print(
            f"Trades:   {len(initial_trades)}"
        )

        print(
            f"Wins:     {iw}"
        )

        print(
            f"Losses:   {len(initial_trades) - iw}"
        )

        print(
            f"Win rate: {iw / len(initial_trades):.2%}"
        )

    print()
    print("## COUNTER BUY TRADES")

    if counter_trades:

        cw = sum(
            t["won"]
            for t in counter_trades
        )

        print(
            f"Trades:   {len(counter_trades)}"
        )

        print(
            f"Wins:     {cw}"
        )

        print(
            f"Losses:   {len(counter_trades) - cw}"
        )

        print(
            f"Win rate: {cw / len(counter_trades):.2%}"
        )

    print()
    print("=" * 75)
    print("DONE")
    print("=" * 75)


if __name__ == "__main__":
    main()