import csv
from pathlib import Path

RAW_FILE = Path("data/ASIA_X_20260811_110512.csv")

EARLY_WINDOW = 3.0
STRONG_THRESHOLD = 0.05
TRADE_DURATION = 15.0

# Counter is evaluated at 4 seconds because
# the previous experiment showed the strongest
# overall result around 4 seconds.
COUNTER_TIME = 4.0

# Test different adverse price movements.
COUNTER_THRESHOLDS = [
    0.00,
    0.01,
    0.02,
    0.03,
    0.05,
    0.07,
    0.10,
]

PAYOUT = 0.85


def load_quotes():

    quotes = []

    with open(
        RAW_FILE,
        "r",
        encoding="utf-8"
    ) as f:

        reader = csv.DictReader(f)

        for row in reader:

            quotes.append({
                "timestamp": float(row["timestamp"]),
                "price": float(row["price"]),
            })

    return quotes


def find_index_at_or_after(
    quotes,
    start_index,
    target_time
):

    for i in range(
        start_index,
        len(quotes)
    ):

        if quotes[i]["timestamp"] >= target_time:
            return i

    return None


def get_strong_signal(
    quotes,
    index
):

    start_time = quotes[index]["timestamp"]
    start_price = quotes[index]["price"]

    target_time = (
        start_time + EARLY_WINDOW
    )

    signal_index = find_index_at_or_after(
        quotes,
        index + 1,
        target_time
    )

    if signal_index is None:
        return None

    signal_price = quotes[
        signal_index
    ]["price"]

    movement = (
        signal_price - start_price
    )

    if movement >= STRONG_THRESHOLD:

        return (
            signal_index,
            "BUY"
        )

    if movement <= -STRONG_THRESHOLD:

        return (
            signal_index,
            "SELL"
        )

    return None


def build_trade(
    quotes,
    signal_index,
    direction
):

    entry_time = quotes[
        signal_index
    ]["timestamp"]

    entry_price = quotes[
        signal_index
    ]["price"]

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

    if (
        counter_index is None
        or expiry_index is None
    ):
        return None

    counter_price = quotes[
        counter_index
    ]["price"]

    expiry_price = quotes[
        expiry_index
    ]["price"]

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
        "entry_price": entry_price,
        "counter_price": counter_price,
        "expiry_price": expiry_price,
        "adverse_move": adverse_move,
        "initial_win": initial_win,
        "counter_win": counter_win,
        "expiry_index": expiry_index,
    }


def calculate_trade_result(
    trade,
    threshold
):

    # Counter only when adverse movement
    # reaches the selected threshold.

    if trade["adverse_move"] >= threshold:

        return {
            "win": trade["counter_win"],
            "counter": True,
        }

    return {
        "win": trade["initial_win"],
        "counter": False,
    }


def simulate(
    trades,
    threshold
):

    balance = 0.0
    peak = 0.0
    max_drawdown = 0.0

    wins = 0
    losses = 0
    counters = 0

    for trade in trades:

        result = calculate_trade_result(
            trade,
            threshold
        )

        if result["counter"]:

            counters += 1

        if result["win"]:

            wins += 1
            balance += PAYOUT

        else:

            losses += 1
            balance -= 1.0

        peak = max(
            peak,
            balance
        )

        drawdown = (
            peak - balance
        )

        max_drawdown = max(
            max_drawdown,
            drawdown
        )

    total = (
        wins + losses
    )

    win_rate = (
        wins / total
        if total
        else 0.0
    )

    return {
        "trades": total,
        "wins": wins,
        "losses": losses,
        "counters": counters,
        "win_rate": win_rate,
        "pl": balance,
        "drawdown": max_drawdown,
    }


def main():

    print()
    print("=" * 78)
    print("COUNTER ADVERSE-MOVEMENT THRESHOLD SWEEP")
    print("=" * 78)

    quotes = load_quotes()

    print(
        f"Raw quotes:        {len(quotes)}"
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
        f"Trade duration:    {TRADE_DURATION:.1f}s"
    )

    print(
        f"Payout:            {PAYOUT:.0%}"
    )

    # --------------------------------------------------
    # CHRONOLOGICAL TEST REGION
    # --------------------------------------------------

    split = int(
        len(quotes) * 0.70
    )

    print(
        f"Test region:       "
        f"{split} -> {len(quotes)}"
    )

    # --------------------------------------------------
    # BUILD NON-OVERLAPPING TRADES
    # --------------------------------------------------

    trades = []

    i = split

    while i < len(quotes):

        signal = get_strong_signal(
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

        trades.append(trade)

        # No overlapping trades.
        i = trade["expiry_index"] + 1

    print()
    print(
        f"Strong signals/trades: {len(trades)}"
    )

    # --------------------------------------------------
    # BASELINE
    # --------------------------------------------------

    print()
    print("=" * 78)
    print("RESULTS")
    print("=" * 78)

    print(
        f"{'Threshold':>10}"
        f"{'Trades':>8}"
        f"{'Wins':>7}"
        f"{'Losses':>8}"
        f"{'Win %':>9}"
        f"{'Counters':>10}"
        f"{'Counter %':>11}"
        f"{'P/L':>10}"
        f"{'DD':>9}"
    )

    print("-" * 78)

    results = []

    for threshold in COUNTER_THRESHOLDS:

        result = simulate(
            trades,
            threshold
        )

        counter_rate = (
            result["counters"]
            / result["trades"]
            if result["trades"]
            else 0.0
        )

        results.append(
            (
                threshold,
                result
            )
        )

        print(
            f"{threshold:>10.2f}"
            f"{result['trades']:>8}"
            f"{result['wins']:>7}"
            f"{result['losses']:>8}"
            f"{result['win_rate']:>8.2%}"
            f"{result['counters']:>10}"
            f"{counter_rate:>10.2%}"
            f"{result['pl']:>10.2f}"
            f"{result['drawdown']:>9.2f}"
        )

    # --------------------------------------------------
    # BEST RESULT
    # --------------------------------------------------

    best = max(
        results,
        key=lambda x: x[1]["pl"]
    )

    threshold, result = best

    print()
    print("=" * 78)
    print("BEST P/L")
    print("=" * 78)

    print(
        f"Threshold:   {threshold:.2f}"
    )

    print(
        f"Trades:      {result['trades']}"
    )

    print(
        f"Wins:        {result['wins']}"
    )

    print(
        f"Losses:      {result['losses']}"
    )

    print(
        f"Win rate:    {result['win_rate']:.2%}"
    )

    print(
        f"Counters:    {result['counters']}"
    )

    print(
        f"Final P/L:   {result['pl']:+.2f}"
    )

    print(
        f"Drawdown:    {result['drawdown']:.2f}"
    )

    # --------------------------------------------------
    # DIRECTION BREAKDOWN
    # --------------------------------------------------

    print()
    print("=" * 78)
    print("BEST THRESHOLD — DIRECTION BREAKDOWN")
    print("=" * 78)

    for direction in [
        "BUY",
        "SELL",
    ]:

        subset = [
            t
            for t in trades
            if t["direction"] == direction
        ]

        wins = 0
        counters = 0

        for trade in subset:

            result = calculate_trade_result(
                trade,
                threshold
            )

            if result["counter"]:

                counters += 1

            if result["win"]:

                wins += 1

        print()
        print(
            f"{direction}"
        )

        print(
            f"Trades:      {len(subset)}"
        )

        print(
            f"Wins:        {wins}"
        )

        print(
            f"Losses:      {len(subset) - wins}"
        )

        if subset:

            print(
                f"Win rate:    "
                f"{wins / len(subset):.2%}"
            )

            print(
                f"Counters:    {counters}"
            )

    print()
    print("=" * 78)
    print("DONE")
    print("=" * 78)


if __name__ == "__main__":
    main()