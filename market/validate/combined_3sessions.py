import csv
from pathlib import Path

PAYOUT = 0.85

SESSION_FILES = [
    Path("data/ASIA_X_20260811_110512.csv"),
    Path("data/ASIA_X_20260811_145230.csv"),
    Path("data/ASIA_X_20260811_165644.csv"),
]

TRAIN_RATIO = 0.70

EARLY_WINDOW = 3.0
TRADE_DURATION = 15.0
STRONG_THRESHOLD = 0.05
COUNTER_TIME = 5.0


def load_quotes(path):
    quotes = []

    with open(path, "r", encoding="utf-8") as f:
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


def simulate_trade(quotes, signal_index, direction):
    entry_time = quotes[signal_index]["timestamp"]
    entry_price = quotes[signal_index]["price"]

    # --------------------------------------------------
    # Counter check
    # --------------------------------------------------

    counter_target = entry_time + COUNTER_TIME

    counter_index = find_index_at_or_after(
        quotes,
        signal_index + 1,
        counter_target
    )

    countered = False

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

    # --------------------------------------------------
    # Expiry
    # --------------------------------------------------

    expiry_time = entry_time + TRADE_DURATION

    expiry_index = find_index_at_or_after(
        quotes,
        signal_index + 1,
        expiry_time
    )

    if expiry_index is None:
        return None

    expiry_price = quotes[expiry_index]["price"]

    if direction == "BUY":
        win = expiry_price > entry_price
    else:
        win = expiry_price < entry_price

    pnl = PAYOUT if win else -1.0

    return {
        "win": win,
        "pnl": pnl,
        "countered": countered,
        "expiry_index": expiry_index,
        "direction": direction,
    }


def run_test(quotes, start_index, end_index):
    trades = 0
    wins = 0
    losses = 0
    counters = 0

    buy_trades = 0
    buy_wins = 0

    sell_trades = 0
    sell_wins = 0

    pnl = 0.0
    peak = 0.0
    max_drawdown = 0.0

    i = start_index

    while i < end_index:

        signal = get_signal(quotes, i)

        if signal is None:
            i += 1
            continue

        direction, signal_index = signal

        if signal_index >= end_index:
            break

        result = simulate_trade(
            quotes,
            signal_index,
            direction
        )

        if result is None:
            i += 1
            continue

        expiry_index = result["expiry_index"]

        if expiry_index >= end_index:
            break

        trades += 1

        if direction == "BUY":
            buy_trades += 1

            if result["win"]:
                buy_wins += 1

        else:
            sell_trades += 1

            if result["win"]:
                sell_wins += 1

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

        # No overlapping trades.
        i = expiry_index + 1

    win_rate = wins / trades if trades else 0.0
    counter_rate = counters / trades if trades else 0.0

    return {
        "trades": trades,
        "wins": wins,
        "losses": losses,
        "win_rate": win_rate,
        "counters": counters,
        "counter_rate": counter_rate,
        "pnl": pnl,
        "drawdown": max_drawdown,
        "buy_trades": buy_trades,
        "buy_wins": buy_wins,
        "sell_trades": sell_trades,
        "sell_wins": sell_wins,
    }


def print_result(result):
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

    print()

    buy_rate = (
        result["buy_wins"] / result["buy_trades"]
        if result["buy_trades"]
        else 0.0
    )

    sell_rate = (
        result["sell_wins"] / result["sell_trades"]
        if result["sell_trades"]
        else 0.0
    )

    print(
        f"BUY:           "
        f"{result['buy_trades']} trades, "
        f"{result['buy_wins']} wins, "
        f"{buy_rate:.2%}"
    )

    print(
        f"SELL:          "
        f"{result['sell_trades']} trades, "
        f"{result['sell_wins']} wins, "
        f"{sell_rate:.2%}"
    )


def main():

    print()
    print("=" * 78)
    print("3-SESSION STRICT CHRONOLOGICAL VALIDATION")
    print("=" * 78)

    print()
    print(f"Early signal:       {EARLY_WINDOW:.1f}s")
    print(f"Strong threshold:   {STRONG_THRESHOLD:.2f}")
    print(f"Counter time:       {COUNTER_TIME:.1f}s")
    print(f"Trade duration:     {TRADE_DURATION:.1f}s")
    print(f"Payout:             {PAYOUT:.0%}")
    print(f"Training ratio:     {TRAIN_RATIO:.0%}")

    print()
    print("=" * 78)

    total_trades = 0
    total_wins = 0
    total_losses = 0
    total_counters = 0
    total_pnl = 0.0

    total_buy_trades = 0
    total_buy_wins = 0
    total_sell_trades = 0
    total_sell_wins = 0

    combined_peak = 0.0
    combined_pnl = 0.0
    combined_drawdown = 0.0

    for session_number, path in enumerate(SESSION_FILES, 1):

        print()
        print("=" * 78)
        print(f"SESSION {session_number}")
        print("=" * 78)

        print(f"File: {path}")

        if not path.exists():
            print("ERROR: File does not exist.")
            continue

        quotes = load_quotes(path)

        split = int(len(quotes) * TRAIN_RATIO)

        print(f"Raw quotes:         {len(quotes)}")
        print(f"Training/history:   0 -> {split}")
        print(f"Unseen test:        {split} -> {len(quotes)}")

        result = run_test(
            quotes,
            split,
            len(quotes)
        )

        print()
        print("--- UNSEEN TEST ---")
        print()

        print_result(result)

        total_trades += result["trades"]
        total_wins += result["wins"]
        total_losses += result["losses"]
        total_counters += result["counters"]
        total_pnl += result["pnl"]

        total_buy_trades += result["buy_trades"]
        total_buy_wins += result["buy_wins"]

        total_sell_trades += result["sell_trades"]
        total_sell_wins += result["sell_wins"]

        # Combined equity curve approximation:
        # preserve each session's sequential P/L.
        combined_pnl += result["pnl"]

        if combined_pnl > combined_peak:
            combined_peak = combined_pnl

        dd = combined_peak - combined_pnl

        if dd > combined_drawdown:
            combined_drawdown = dd

    # --------------------------------------------------
    # Combined result
    # --------------------------------------------------

    print()
    print("=" * 78)
    print("COMBINED RESULT — ALL 3 SESSIONS")
    print("=" * 78)

    combined_win_rate = (
        total_wins / total_trades
        if total_trades
        else 0.0
    )

    combined_counter_rate = (
        total_counters / total_trades
        if total_trades
        else 0.0
    )

    print()
    print(f"Trades:            {total_trades}")
    print(f"Wins:              {total_wins}")
    print(f"Losses:            {total_losses}")
    print(f"Win rate:          {combined_win_rate:.2%}")
    print(f"Counters:          {total_counters}")
    print(f"Counter rate:      {combined_counter_rate:.2%}")
    print(f"Final P/L:         {total_pnl:+.2f}")
    print(f"Combined DD:       {combined_drawdown:.2f}")

    print()

    buy_rate = (
        total_buy_wins / total_buy_trades
        if total_buy_trades
        else 0.0
    )

    sell_rate = (
        total_sell_wins / total_sell_trades
        if total_sell_trades
        else 0.0
    )

    print(
        f"BUY:               "
        f"{total_buy_trades} trades, "
        f"{total_buy_wins} wins, "
        f"{buy_rate:.2%}"
    )

    print(
        f"SELL:              "
        f"{total_sell_trades} trades, "
        f"{total_sell_wins} wins, "
        f"{sell_rate:.2%}"
    )

    print()
    print("=" * 78)
    print("BREAK-EVEN")
    print("=" * 78)

    break_even = 1.0 / (1.0 + PAYOUT)

    print(
        f"Break-even win rate: {break_even:.2%}"
    )

    print()

    if combined_win_rate > break_even:
        print("RESULT: Above mathematical break-even.")
    else:
        print("RESULT: Below mathematical break-even.")

    print()
    print("=" * 78)
    print("IMPORTANT")
    print("=" * 78)
    print("Same parameters used for all sessions.")
    print("Each session has its own chronological 70/30 split.")
    print("Only unseen test regions are counted.")
    print("Trades do not overlap.")
    print("No live execution.")
    print("=" * 78)


if __name__ == "__main__":
    main()