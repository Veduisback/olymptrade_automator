import csv
from pathlib import Path

RAW_FILE = Path("data/ASIA_X_20260811_110512.csv")

EARLY_WINDOW = 3.0
STRONG_THRESHOLD = 0.05
TRADE_DURATION = 15.0
COUNTER_TIME = 4.0
COUNTER_THRESHOLD = 0.01
PAYOUT = 0.85

START_RATIO = 0.70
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

    if movement >= STRONG_THRESHOLD:
        return signal_index, "BUY"

    if movement <= -STRONG_THRESHOLD:
        return signal_index, "SELL"

    return None


def build_trade(quotes, signal_index, direction):

    entry_time = quotes[signal_index]["timestamp"]
    entry_price = quotes[signal_index]["price"]

    counter_index = find_index(
        quotes,
        signal_index + 1,
        entry_time + COUNTER_TIME
    )

    expiry_index = find_index(
        quotes,
        signal_index + 1,
        entry_time + TRADE_DURATION
    )

    if counter_index is None or expiry_index is None:
        return None

    counter_price = quotes[counter_index]["price"]
    expiry_price = quotes[expiry_index]["price"]

    if direction == "BUY":

        adverse_move = (
            entry_price - counter_price
        )

        initial_win = (
            expiry_price > entry_price
        )

        counter_win = (
            expiry_price < counter_price
        )

    else:

        adverse_move = (
            counter_price - entry_price
        )

        initial_win = (
            expiry_price < entry_price
        )

        counter_win = (
            expiry_price > counter_price
        )

    return {
        "direction": direction,
        "adverse_move": adverse_move,
        "initial_win": initial_win,
        "counter_win": counter_win,
        "expiry_index": expiry_index,
    }


def collect_trades(quotes, start, end):

    trades = []
    i = start

    while i < end:

        signal = get_signal(quotes, i)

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

        if trade["expiry_index"] >= end:
            break

        trades.append(trade)

        # No overlapping trades.
        i = trade["expiry_index"] + 1

    return trades


def simulate(trades):

    balance = 0.0
    peak = 0.0
    drawdown = 0.0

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

        drawdown = max(
            drawdown,
            peak - balance
        )

    total = wins + losses

    return {
        "trades": total,
        "wins": wins,
        "losses": losses,
        "win_rate": (
            wins / total
            if total else 0
        ),
        "counters": counters,
        "pl": balance,
        "dd": drawdown,
    }


def main():

    quotes = load_quotes()

    total = len(quotes)

    training_end = int(
        total * START_RATIO
    )

    test_size = total - training_end
    block_size = test_size // BLOCKS

    print()
    print("=" * 90)
    print("WALK-FORWARD BUY vs SELL VALIDATION")
    print("=" * 90)

    print(f"Raw quotes:       {total}")
    print(f"Training/history: 0 -> {training_end}")
    print(f"Test region:      {training_end} -> {total}")

    print()
    print(
        f"{'BLOCK':<8}"
        f"{'DIR':<8}"
        f"{'TRADES':>8}"
        f"{'WINS':>8}"
        f"{'LOSS':>8}"
        f"{'WIN %':>9}"
        f"{'COUNTER':>10}"
        f"{'P/L':>10}"
        f"{'DD':>9}"
    )

    print("-" * 90)

    all_buy = []
    all_sell = []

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

        trades = collect_trades(
            quotes,
            start,
            end
        )

        buy = [
            t for t in trades
            if t["direction"] == "BUY"
        ]

        sell = [
            t for t in trades
            if t["direction"] == "SELL"
        ]

        all_buy.extend(buy)
        all_sell.extend(sell)

        for direction, subset in [
            ("BUY", buy),
            ("SELL", sell),
        ]:

            result = simulate(subset)

            print(
                f"{block + 1:<8}"
                f"{direction:<8}"
                f"{result['trades']:>8}"
                f"{result['wins']:>8}"
                f"{result['losses']:>8}"
                f"{result['win_rate']:>8.2%}"
                f"{result['counters']:>10}"
                f"{result['pl']:>10.2f}"
                f"{result['dd']:>9.2f}"
            )

    print("-" * 90)

    print()
    print("TOTAL BUY")

    result = simulate(all_buy)

    print(
        f"Trades:   {result['trades']}"
    )
    print(
        f"Wins:     {result['wins']}"
    )
    print(
        f"Losses:   {result['losses']}"
    )
    print(
        f"Win rate: {result['win_rate']:.2%}"
    )
    print(
        f"P/L:      {result['pl']:+.2f}"
    )
    print(
        f"DD:       {result['dd']:.2f}"
    )

    print()
    print("TOTAL SELL")

    result = simulate(all_sell)

    print(
        f"Trades:   {result['trades']}"
    )
    print(
        f"Wins:     {result['wins']}"
    )
    print(
        f"Losses:   {result['losses']}"
    )
    print(
        f"Win rate: {result['win_rate']:.2%}"
    )
    print(
        f"P/L:      {result['pl']:+.2f}"
    )
    print(
        f"DD:       {result['dd']:.2f}"
    )

    print()
    print("=" * 90)
    print("DONE")
    print("=" * 90)


if __name__ == "__main__":
    main()