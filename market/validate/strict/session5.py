import csv
from pathlib import Path

# ============================================================
# FROZEN STRATEGY
# DO NOT CHANGE THESE PARAMETERS FOR SESSION 5
# ============================================================

PAYOUT = 0.85

TRAIN_RATIO = 0.70

EARLY_WINDOW = 3.0
STRONG_THRESHOLD = 0.05

COUNTER_TIME = 5.0
TRADE_DURATION = 15.0

# ============================================================
# CHANGE ONLY THIS FILE NAME
# ============================================================

RAW_FILE = Path("data/ASIA_X_20260811_203743.csv")


# ============================================================
# LOAD QUOTES
# ============================================================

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


# ============================================================
# FIND QUOTE AT OR AFTER TIME
# ============================================================

def find_index_at_or_after(
    quotes,
    start_index,
    target_time
):

    for i in range(start_index, len(quotes)):

        if quotes[i]["timestamp"] >= target_time:
            return i

    return None


# ============================================================
# 3 SECOND SIGNAL
# ============================================================

def get_signal(quotes, index):

    start_time = quotes[index]["timestamp"]
    start_price = quotes[index]["price"]

    target_time = start_time + EARLY_WINDOW

    signal_index = find_index_at_or_after(
        quotes,
        index + 1,
        target_time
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


# ============================================================
# SIMULATE TRADE
# ============================================================

def simulate_trade(
    quotes,
    signal_index,
    direction
):

    entry_time = quotes[signal_index]["timestamp"]
    entry_price = quotes[signal_index]["price"]

    # --------------------------------------------------------
    # 5 SECOND COUNTER CHECK
    # --------------------------------------------------------

    counter_time = entry_time + COUNTER_TIME

    counter_index = find_index_at_or_after(
        quotes,
        signal_index + 1,
        counter_time
    )

    if counter_index is None:
        return None

    counter_price = quotes[counter_index]["price"]

    countered = False

    if direction == "BUY":

        if counter_price < entry_price:

            direction = "SELL"
            countered = True

    else:

        if counter_price > entry_price:

            direction = "BUY"
            countered = True

    # --------------------------------------------------------
    # 15 SECOND EXPIRY
    # --------------------------------------------------------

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
        "final_direction": direction,
    }


# ============================================================
# BACKTEST
# ============================================================

def run_backtest(quotes):

    split = int(len(quotes) * TRAIN_RATIO)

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

    i = split

    while i < len(quotes):

        signal = get_signal(
            quotes,
            i
        )

        if signal is None:

            i += 1
            continue

        initial_direction, signal_index = signal

        result = simulate_trade(
            quotes,
            signal_index,
            initial_direction
        )

        if result is None:
            break

        expiry_index = result["expiry_index"]

        if expiry_index >= len(quotes):
            break

        trades += 1

        if result["win"]:
            wins += 1
        else:
            losses += 1

        if result["countered"]:
            counters += 1

        # Count ORIGINAL direction
        if initial_direction == "BUY":

            buy_trades += 1

            if result["win"]:
                buy_wins += 1

        else:

            sell_trades += 1

            if result["win"]:
                sell_wins += 1

        pnl += result["pnl"]

        if pnl > peak:
            peak = pnl

        drawdown = peak - pnl

        if drawdown > max_drawdown:
            max_drawdown = drawdown

        # No overlapping trades.
        i = expiry_index + 1

    return {
        "split": split,
        "trades": trades,
        "wins": wins,
        "losses": losses,
        "counters": counters,
        "pnl": pnl,
        "drawdown": max_drawdown,
        "buy_trades": buy_trades,
        "buy_wins": buy_wins,
        "sell_trades": sell_trades,
        "sell_wins": sell_wins,
    }


# ============================================================
# MAIN
# ============================================================

def main():

    print()
    print("=" * 78)
    print("SESSION 5 — FROZEN STRICT VALIDATION")
    print("=" * 78)

    print()
    print(f"File:               {RAW_FILE}")
    print(f"Early signal:       {EARLY_WINDOW:.1f}s")
    print(f"Strong threshold:   {STRONG_THRESHOLD:.2f}")
    print(f"Counter time:       {COUNTER_TIME:.1f}s")
    print(f"Trade duration:     {TRADE_DURATION:.1f}s")
    print(f"Payout:             {PAYOUT:.0%}")
    print(f"Training ratio:     {TRAIN_RATIO:.0%}")

    if not RAW_FILE.exists():

        print()
        print("ERROR: CSV FILE NOT FOUND")
        print()
        print("Put the actual Session 5 filename into RAW_FILE.")
        return

    quotes = load_quotes()

    result = run_backtest(quotes)

    split = result["split"]

    print()
    print("=" * 78)
    print("DATA")
    print("=" * 78)

    print(
        f"Raw quotes:         {len(quotes)}"
    )

    print(
        f"Training/history:   0 -> {split}"
    )

    print(
        f"Unseen test:        {split} -> {len(quotes)}"
    )

    print()
    print("=" * 78)
    print("SESSION 5 — UNSEEN TEST")
    print("=" * 78)

    print()
    print(
        f"Trades:        {result['trades']}"
    )

    print(
        f"Wins:          {result['wins']}"
    )

    print(
        f"Losses:        {result['losses']}"
    )

    win_rate = (
        result["wins"] / result["trades"]
        if result["trades"]
        else 0
    )

    counter_rate = (
        result["counters"] / result["trades"]
        if result["trades"]
        else 0
    )

    buy_rate = (
        result["buy_wins"] / result["buy_trades"]
        if result["buy_trades"]
        else 0
    )

    sell_rate = (
        result["sell_wins"] / result["sell_trades"]
        if result["sell_trades"]
        else 0
    )

    print(
        f"Win rate:      {win_rate:.2%}"
    )

    print(
        f"Counters:      {result['counters']}"
    )

    print(
        f"Counter rate:  {counter_rate:.2%}"
    )

    print(
        f"Final P/L:     {result['pnl']:+.2f}"
    )

    print(
        f"Max drawdown:  {result['drawdown']:.2f}"
    )

    print()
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

    # --------------------------------------------------------
    # BREAK EVEN
    # --------------------------------------------------------

    break_even = 1 / (1 + PAYOUT)

    print()
    print("=" * 78)
    print("BREAK-EVEN")
    print("=" * 78)

    print(
        f"Break-even:     {break_even:.2%}"
    )

    print(
        f"Session 5:      {win_rate:.2%}"
    )

    if win_rate > break_even:

        print()
        print("RESULT: ABOVE mathematical break-even.")

    else:

        print()
        print("RESULT: BELOW mathematical break-even.")

    print()
    print("=" * 78)
    print("IMPORTANT")
    print("=" * 78)

    print(
        "Session 5 was not used to tune the strategy."
    )

    print(
        "Parameters remain frozen."
    )

    print(
        "Only the chronological unseen test region is evaluated."
    )

    print(
        "Trades do not overlap."
    )

    print(
        "No live execution."
    )

    print("=" * 78)


if __name__ == "__main__":
    main()