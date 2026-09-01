import csv
from pathlib import Path

RAW_FILE = Path("data/ASIA_X_20260811_110512.csv")

PAYOUT = 0.85
EARLY_WINDOW = 3.0
TRADE_DURATION = 15.0
STRONG_THRESHOLD = 0.05

TRAIN_RATIO = 0.70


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


def find_price_at_or_after(quotes, start_index, target_time):

    for j in range(start_index + 1, len(quotes)):

        if quotes[j]["timestamp"] >= target_time:
            return j

    return None


def build_strong_trades(quotes):

    trades = []

    for i in range(len(quotes)):

        start_time = quotes[i]["timestamp"]
        start_price = quotes[i]["price"]

        early_index = find_price_at_or_after(
            quotes,
            i,
            start_time + EARLY_WINDOW,
        )

        if early_index is None:
            continue

        expiry_index = find_price_at_or_after(
            quotes,
            i,
            start_time + TRADE_DURATION,
        )

        if expiry_index is None:
            continue

        early_price = quotes[early_index]["price"]

        early_change = (
            early_price - start_price
        )

        # Only strong signals.
        if early_change >= STRONG_THRESHOLD:
            direction = "BUY"

        elif early_change <= -STRONG_THRESHOLD:
            direction = "SELL"

        else:
            continue

        trades.append({
            "index": i,
            "start_time": start_time,
            "start_price": start_price,
            "early_change": early_change,
            "direction": direction,
            "expiry_index": expiry_index,
            "expiry_price": quotes[expiry_index]["price"],
        })

    return trades


def evaluate_trade(
    quotes,
    trade,
    counter_seconds=None,
):

    direction = trade["direction"]

    start_index = trade["index"]
    start_price = trade["start_price"]

    expiry_price = trade["expiry_price"]

    # ---------------------------------------------------------
    # NO COUNTER
    # ---------------------------------------------------------

    if counter_seconds is None:

        if direction == "BUY":
            won = expiry_price > start_price
        else:
            won = expiry_price < start_price

        return {
            "won": won,
            "countered": False,
        }

    # ---------------------------------------------------------
    # FIND COUNTER CHECK
    # ---------------------------------------------------------

    counter_time = (
        trade["start_time"]
        + EARLY_WINDOW
        + counter_seconds
    )

    counter_index = find_price_at_or_after(
        quotes,
        start_index,
        counter_time,
    )

    if counter_index is None:
        return None

    counter_price = quotes[counter_index]["price"]

    # ---------------------------------------------------------
    # CHECK WHETHER ORIGINAL TRADE IS LOSING
    # ---------------------------------------------------------

    if direction == "BUY":

        original_losing = (
            counter_price < start_price
        )

    else:

        original_losing = (
            counter_price > start_price
        )

    # Original trade is still going correctly.
    if not original_losing:

        if direction == "BUY":
            won = expiry_price > start_price
        else:
            won = expiry_price < start_price

        return {
            "won": won,
            "countered": False,
        }

    # ---------------------------------------------------------
    # COUNTER TRADE
    # ---------------------------------------------------------

    counter_direction = (
        "SELL"
        if direction == "BUY"
        else "BUY"
    )

    if counter_direction == "BUY":

        won = expiry_price > counter_price

    else:

        won = expiry_price < counter_price

    return {
        "won": won,
        "countered": True,
    }


def simulate(
    quotes,
    trades,
    counter_seconds=None,
):

    wins = 0
    losses = 0
    counters = 0

    balance = 0.0
    peak = 0.0
    max_drawdown = 0.0

    for trade in trades:

        result = evaluate_trade(
            quotes,
            trade,
            counter_seconds,
        )

        if result is None:
            continue

        if result["countered"]:
            counters += 1

        if result["won"]:
            wins += 1
            balance += PAYOUT
        else:
            losses += 1
            balance -= 1.0

        peak = max(
            peak,
            balance,
        )

        drawdown = peak - balance

        max_drawdown = max(
            max_drawdown,
            drawdown,
        )

    total = wins + losses

    if total == 0:
        return {
            "trades": 0,
            "wins": 0,
            "losses": 0,
            "win_rate": 0,
            "counters": 0,
            "counter_rate": 0,
            "pnl": 0,
            "drawdown": 0,
        }

    return {
        "trades": total,
        "wins": wins,
        "losses": losses,
        "win_rate": wins / total,
        "counters": counters,
        "counter_rate": counters / total,
        "pnl": balance,
        "drawdown": max_drawdown,
    }


def main():

    print()
    print("=" * 78)
    print("STRONG SIGNAL + COUNTER-TRADE VALIDATION")
    print("=" * 78)

    print(f"Payout:            {PAYOUT:.0%}")
    print(f"Early signal:      {EARLY_WINDOW:.1f}s")
    print(f"Trade duration:    {TRADE_DURATION:.1f}s")
    print(f"Strong threshold:  {STRONG_THRESHOLD:.2f}")

    quotes = load_quotes()

    print(f"Raw quotes:        {len(quotes)}")

    trades = build_strong_trades(quotes)

    # ---------------------------------------------------------
    # Chronological test split
    # ---------------------------------------------------------

    split_time = quotes[
        int(len(quotes) * TRAIN_RATIO)
    ]["timestamp"]

    test_trades = [
        trade
        for trade in trades
        if trade["start_time"] >= split_time
    ]

    print(f"Strong signals:    {len(trades)}")
    print(f"Test signals:      {len(test_trades)}")

    print()
    print("=" * 78)
    print("UNSEEN TEST REGION")
    print("=" * 78)

    # ---------------------------------------------------------
    # Baseline
    # ---------------------------------------------------------

    baseline = simulate(
        quotes,
        test_trades,
        None,
    )

    print()
    print("BASELINE — NO COUNTER")
    print("-" * 78)

    print(
        f"Trades:        {baseline['trades']}"
    )

    print(
        f"Wins:          {baseline['wins']}"
    )

    print(
        f"Losses:        {baseline['losses']}"
    )

    print(
        f"Win rate:      {baseline['win_rate']:.2%}"
    )

    print(
        f"Final P/L:     {baseline['pnl']:+.2f}"
    )

    print(
        f"Max drawdown:  {baseline['drawdown']:.2f}"
    )

    # ---------------------------------------------------------
    # Counter timing sweep
    # ---------------------------------------------------------

    print()
    print("=" * 78)
    print("COUNTER TIMING SWEEP")
    print("=" * 78)

    print(
        f"{'Counter':>10s}"
        f"{'Trades':>9s}"
        f"{'Wins':>8s}"
        f"{'Losses':>9s}"
        f"{'Win %':>10s}"
        f"{'Counters':>10s}"
        f"{'P/L':>12s}"
        f"{'DD':>10s}"
    )

    print("-" * 78)

    results = []

    for seconds in [
        1.0,
        2.0,
        3.0,
        4.0,
        5.0,
    ]:

        result = simulate(
            quotes,
            test_trades,
            seconds,
        )

        results.append(
            (seconds, result)
        )

        print(
            f"{seconds:>7.1f}s"
            f"{result['trades']:9d}"
            f"{result['wins']:8d}"
            f"{result['losses']:9d}"
            f"{result['win_rate']:9.2%}"
            f"{result['counters']:10d}"
            f"{result['pnl']:12.2f}"
            f"{result['drawdown']:10.2f}"
        )

    # ---------------------------------------------------------
    # Best result
    # ---------------------------------------------------------

    best = max(
        results,
        key=lambda x: x[1]["pnl"],
    )

    print()
    print("=" * 78)
    print("BEST COUNTER TIMING")
    print("=" * 78)

    seconds, result = best

    print(
        f"Counter time:  {seconds:.1f}s"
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

    print("=" * 78)


if __name__ == "__main__":
    main()