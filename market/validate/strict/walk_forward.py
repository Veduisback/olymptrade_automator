import csv
from pathlib import Path

RAW_FILE = Path("data/ASIA_X_20260811_110512.csv")

EARLY_WINDOW = 3.0
STRONG_THRESHOLD = 0.05
TRADE_DURATION = 15.0
COUNTER_TIME = 4.0
COUNTER_THRESHOLD = 0.01
PAYOUT = 0.85

# Start evaluating after the first 70%.
START_RATIO = 0.70

# Divide the unseen region into 5 chronological blocks.
BLOCKS = 5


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


def find_index_at_or_after(quotes, start, target_time):
    for i in range(start, len(quotes)):
        if quotes[i]["timestamp"] >= target_time:
            return i

    return None


def get_signal(quotes, index):
    start_time = quotes[index]["timestamp"]
    start_price = quotes[index]["price"]

    signal_index = find_index_at_or_after(
        quotes,
        index + 1,
        start_time + EARLY_WINDOW
    )

    if signal_index is None:
        return None

    signal_price = quotes[signal_index]["price"]

    movement = signal_price - start_price

    if movement >= STRONG_THRESHOLD:
        return signal_index, "BUY"

    if movement <= -STRONG_THRESHOLD:
        return signal_index, "SELL"

    return None


def build_trade(quotes, signal_index, direction):
    entry_time = quotes[signal_index]["timestamp"]
    entry_price = quotes[signal_index]["price"]

    counter_index = find_index_at_or_after(
        quotes,
        signal_index + 1,
        entry_time + COUNTER_TIME
    )

    expiry_index = find_index_at_or_after(
        quotes,
        signal_index + 1,
        entry_time + TRADE_DURATION
    )

    if counter_index is None or expiry_index is None:
        return None

    counter_price = quotes[counter_index]["price"]
    expiry_price = quotes[expiry_index]["price"]

    if direction == "BUY":
        adverse_move = entry_price - counter_price

        initial_win = expiry_price > entry_price
        counter_win = expiry_price < counter_price

    else:
        adverse_move = counter_price - entry_price

        initial_win = expiry_price < entry_price
        counter_win = expiry_price > counter_price

    return {
        "direction": direction,
        "adverse_move": adverse_move,
        "initial_win": initial_win,
        "counter_win": counter_win,
        "expiry_index": expiry_index,
    }


def simulate(trades):
    balance = 0.0
    peak = 0.0
    max_drawdown = 0.0

    wins = 0
    losses = 0
    counters = 0

    for trade in trades:

        use_counter = (
            trade["adverse_move"]
            >= COUNTER_THRESHOLD
        )

        if use_counter:
            counters += 1
            won = trade["counter_win"]
        else:
            won = trade["initial_win"]

        if won:
            wins += 1
            balance += PAYOUT
        else:
            losses += 1
            balance -= 1.0

        peak = max(peak, balance)

        drawdown = peak - balance

        max_drawdown = max(
            max_drawdown,
            drawdown
        )

    total = wins + losses

    return {
        "trades": total,
        "wins": wins,
        "losses": losses,
        "win_rate": wins / total if total else 0,
        "counters": counters,
        "counter_rate": counters / total if total else 0,
        "pl": balance,
        "drawdown": max_drawdown,
    }


def collect_block(
    quotes,
    start,
    end
):
    trades = []

    i = start

    while i < end:

        signal = get_signal(
            quotes,
            i
        )

        if signal is None:
            i += 1
            continue

        signal_index, direction = signal

        trade = build_trade(
            quotes,
            signal_index,
            direction
        )

        if trade is None:
            i += 1
            continue

        # Make sure the entire trade remains
        # inside this chronological block.
        if trade["expiry_index"] >= end:
            break

        trades.append(trade)

        # No overlapping trades.
        i = trade["expiry_index"] + 1

    return trades


def print_result(name, result):
    print(
        f"{name:<10}"
        f"{result['trades']:>7}"
        f"{result['wins']:>7}"
        f"{result['losses']:>8}"
        f"{result['win_rate']:>9.2%}"
        f"{result['counters']:>10}"
        f"{result['counter_rate']:>11.2%}"
        f"{result['pl']:>10.2f}"
        f"{result['drawdown']:>9.2f}"
    )


def main():

    print()
    print("=" * 90)
    print("WALK-FORWARD 3-SECOND SIGNAL VALIDATION")
    print("=" * 90)

    quotes = load_quotes()

    total = len(quotes)

    training_end = int(
        total * START_RATIO
    )

    test_size = total - training_end
    block_size = test_size // BLOCKS

    print(f"Raw quotes:          {total}")
    print(f"Training/history:    0 -> {training_end}")
    print(f"Unseen test region:  {training_end} -> {total}")
    print(f"Blocks:              {BLOCKS}")

    print()
    print("Strategy:")
    print(f"Early signal:        {EARLY_WINDOW:.1f}s")
    print(f"Strong threshold:    {STRONG_THRESHOLD:.2f}")
    print(f"Counter time:        {COUNTER_TIME:.1f}s")
    print(f"Counter threshold:   {COUNTER_THRESHOLD:.2f}")
    print(f"Trade duration:      {TRADE_DURATION:.1f}s")
    print(f"Payout:              {PAYOUT:.0%}")

    print()
    print("=" * 90)
    print("CHRONOLOGICAL BLOCK RESULTS")
    print("=" * 90)

    print(
        f"{'Block':<10}"
        f"{'Trades':>7}"
        f"{'Wins':>7}"
        f"{'Losses':>8}"
        f"{'Win %':>9}"
        f"{'Counters':>10}"
        f"{'Counter %':>11}"
        f"{'P/L':>10}"
        f"{'DD':>9}"
    )

    print("-" * 90)

    all_trades = []

    for block in range(BLOCKS):

        start = (
            training_end
            + block * block_size
        )

        if block == BLOCKS - 1:
            end = total
        else:
            end = (
                training_end
                + (block + 1) * block_size
            )

        trades = collect_block(
            quotes,
            start,
            end
        )

        result = simulate(trades)

        print_result(
            f"Block {block + 1}",
            result
        )

        all_trades.extend(trades)

    # --------------------------------------------------
    # COMBINED
    # --------------------------------------------------

    combined = simulate(all_trades)

    print("-" * 90)

    print_result(
        "TOTAL",
        combined
    )

    # --------------------------------------------------
    # DIRECTION ANALYSIS
    # --------------------------------------------------

    print()
    print("=" * 90)
    print("DIRECTIONAL BREAKDOWN")
    print("=" * 90)

    for direction in ["BUY", "SELL"]:

        subset = [
            t for t in all_trades
            if t["direction"] == direction
        ]

        result = simulate(subset)

        print_result(
            direction,
            result
        )

    # --------------------------------------------------
    # CONSISTENCY
    # --------------------------------------------------

    print()
    print("=" * 90)
    print("INTERPRETATION")
    print("=" * 90)

    block_results = []

    for block in range(BLOCKS):

        start = (
            training_end
            + block * block_size
        )

        if block == BLOCKS - 1:
            end = total
        else:
            end = (
                training_end
                + (block + 1) * block_size
            )

        trades = collect_block(
            quotes,
            start,
            end
        )

        block_results.append(
            simulate(trades)
        )

    profitable = sum(
        r["pl"] > 0
        for r in block_results
    )

    positive_rate = (
        profitable / len(block_results)
    )

    print(
        f"Profitable blocks: "
        f"{profitable}/{BLOCKS} "
        f"({positive_rate:.0%})"
    )

    print(
        f"Combined P/L:      "
        f"{combined['pl']:+.2f}"
    )

    print(
        f"Combined win rate:  "
        f"{combined['win_rate']:.2%}"
    )

    print(
        f"Combined drawdown:  "
        f"{combined['drawdown']:.2f}"
    )

    print()
    print("=" * 90)
    print("DONE")
    print("=" * 90)


if __name__ == "__main__":
    main()