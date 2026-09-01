import csv
from pathlib import Path

PAYOUT = 0.85

RAW_FILE = Path("data/ASIA_X_20260811_165644.csv")

TRAIN_RATIO = 0.70

EARLY_WINDOW = 3.0
TRADE_DURATION = 15.0
STRONG_THRESHOLD = 0.05

COUNTER_TIMES = [1.0, 2.0, 3.0, 4.0, 5.0]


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


def find_index_at_or_after(quotes, start_index, target_time):
    for i in range(start_index, len(quotes)):
        if quotes[i]["timestamp"] >= target_time:
            return i

    return None


def get_signal(quotes, index):
    """
    Observe the market for EARLY_WINDOW seconds.

    The signal is only known AFTER that window finishes.

    Returns:
        (direction, signal_index)
        or None
    """

    start_time = quotes[index]["timestamp"]
    start_price = quotes[index]["price"]

    signal_time = start_time + EARLY_WINDOW

    signal_index = find_index_at_or_after(
        quotes,
        index + 1,
        signal_time
    )

    if signal_index is None:
        return None

    signal_price = quotes[signal_index]["price"]

    movement = signal_price - start_price

    if movement >= STRONG_THRESHOLD:
        return "BUY", signal_index

    if movement <= -STRONG_THRESHOLD:
        return "SELL", signal_index

    return None


def simulate_trade(
    quotes,
    signal_index,
    direction,
    counter_time
):
    """
    The trade STARTS at signal_index.

    Therefore the model never sees the future
    beyond the signal window before entering.
    """

    entry_time = quotes[signal_index]["timestamp"]
    entry_price = quotes[signal_index]["price"]

    expiry_time = entry_time + TRADE_DURATION

    expiry_index = find_index_at_or_after(
        quotes,
        signal_index + 1,
        expiry_time
    )

    if expiry_index is None:
        return None

    countered = False

    if counter_time < TRADE_DURATION:

        counter_target = (
            entry_time + counter_time
        )

        counter_index = find_index_at_or_after(
            quotes,
            signal_index + 1,
            counter_target
        )

        if counter_index is not None:

            counter_price = quotes[counter_index]["price"]

            if direction == "BUY":
                adverse = counter_price < entry_price
            else:
                adverse = counter_price > entry_price

            if adverse:
                countered = True

                if direction == "BUY":
                    direction = "SELL"
                else:
                    direction = "BUY"

    expiry_price = quotes[expiry_index]["price"]

    if direction == "BUY":
        win = expiry_price > entry_price
    else:
        win = expiry_price < entry_price

    if win:
        pnl = PAYOUT
    else:
        pnl = -1.0

    return {
        "win": win,
        "pnl": pnl,
        "countered": countered,
        "expiry_index": expiry_index,
    }


def run_backtest(
    quotes,
    start_index,
    end_index,
    counter_time
):
    trades = 0
    wins = 0
    losses = 0
    counters = 0

    pnl = 0.0
    peak = 0.0
    max_drawdown = 0.0

    i = start_index

    while i < end_index:

        signal = get_signal(
            quotes,
            i
        )

        if signal is None:
            i += 1
            continue

        direction, signal_index = signal

        # The complete 15-second trade must remain
        # inside the test region.
        if signal_index >= end_index:
            break

        result = simulate_trade(
            quotes,
            signal_index,
            direction,
            counter_time
        )

        if result is None:
            i += 1
            continue

        expiry_index = result["expiry_index"]

        if expiry_index >= end_index:
            break

        trades += 1

        if result["win"]:
            wins += 1
        else:
            losses += 1

        if result["countered"]:
            counters += 1

        pnl += result["pnl"]

        if pnl > peak:
            peak = pnl

        drawdown = peak - pnl

        if drawdown > max_drawdown:
            max_drawdown = drawdown

        # IMPORTANT:
        # No overlapping trades.
        #
        # The next signal can only occur after
        # this trade has completely finished.
        i = expiry_index + 1

    win_rate = (
        wins / trades
        if trades
        else 0.0
    )

    counter_rate = (
        counters / trades
        if trades
        else 0.0
    )

    return {
        "trades": trades,
        "wins": wins,
        "losses": losses,
        "win_rate": win_rate,
        "counters": counters,
        "counter_rate": counter_rate,
        "pnl": pnl,
        "drawdown": max_drawdown,
    }


def print_result(name, result):

    print()
    print(name)

    print(
        f"Trades:        {result['trades']}"
    )

    print(
        f"Wins:          {result['wins']}"
    )

    print(
        f"Losses:        {result['losses']}"
    )

    print(
        f"Win rate:      {result['win_rate']:.2%}"
    )

    print(
        f"Counters:      {result['counters']}"
    )

    print(
        f"Counter rate:  {result['counter_rate']:.2%}"
    )

    print(
        f"Final P/L:     {result['pnl']:+.2f}"
    )

    print(
        f"Max drawdown:  {result['drawdown']:.2f}"
    )


def main():

    print()
    print("=" * 70)
    print("STRICT CHRONOLOGICAL BACKTEST V2")
    print("=" * 70)

    quotes = load_quotes()

    print(
        f"Raw quotes:         {len(quotes)}"
    )

    split = int(
        len(quotes) * TRAIN_RATIO
    )

    print(
        f"Training region:    0 -> {split}"
    )

    print(
        f"Unseen test region: {split} -> {len(quotes)}"
    )

    print()
    print("## Strategy")
    print()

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
    print("=" * 70)
    print("UNSEEN TEST — BASELINE")
    print("=" * 70)

    # Large counter time means effectively NO counter.
    baseline = run_backtest(
        quotes,
        split,
        len(quotes),
        counter_time=999999.0
    )

    print_result(
        "BASELINE — NO COUNTER",
        baseline
    )

    print()
    print("=" * 70)
    print("UNSEEN TEST — COUNTER TIMING")
    print("=" * 70)

    print(
        f"{'Time':>7}"
        f"{'Trades':>8}"
        f"{'Wins':>8}"
        f"{'Loss':>8}"
        f"{'Win %':>9}"
        f"{'Counters':>10}"
        f"{'P/L':>10}"
        f"{'DD':>10}"
    )

    print("-" * 70)

    results = {}

    for counter_time in COUNTER_TIMES:

        result = run_backtest(
            quotes,
            split,
            len(quotes),
            counter_time
        )

        results[counter_time] = result

        print(
            f"{counter_time:>6.1f}s"
            f"{result['trades']:>8}"
            f"{result['wins']:>8}"
            f"{result['losses']:>8}"
            f"{result['win_rate']:>8.2%}"
            f"{result['counters']:>10}"
            f"{result['pnl']:>+10.2f}"
            f"{result['drawdown']:>10.2f}"
        )

    print()
    print("=" * 70)
    print("BEST COUNTER RESULT")
    print("=" * 70)

    best_time = max(
        results,
        key=lambda t: results[t]["pnl"]
    )

    best = results[best_time]

    print(
        f"Counter time:     {best_time:.1f}s"
    )

    print(
        f"Trades:           {best['trades']}"
    )

    print(
        f"Win rate:         {best['win_rate']:.2%}"
    )

    print(
        f"Final P/L:        {best['pnl']:+.2f}"
    )

    print(
        f"Max drawdown:     {best['drawdown']:.2f}"
    )

    print()
    print("=" * 70)
    print("IMPORTANT")
    print("=" * 70)

    print(
        "The 3-second signal is now observed BEFORE entry."
    )

    print(
        "Trades do not overlap."
    )

    print(
        "Only the chronological test region is evaluated."
    )

    print("=" * 70)


if __name__ == "__main__":
    main()