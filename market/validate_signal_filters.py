import csv
from pathlib import Path

RAW_FILE = Path("data/ASIA_X_20260811_110512.csv")

PAYOUT = 0.85
HORIZON = 15.0
EARLY_WINDOW = 3.0

TRAIN_RATIO = 0.70

# Strong movement threshold.
STRONG_THRESHOLD = 0.05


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


def get_signal(early_change):
    """
    Signal based on the first 3 seconds.

    +0.05 or more  -> STRONG_GREEN
    0 to +0.05     -> WEAK_GREEN
    -0.05 to 0     -> WEAK_RED
    -0.05 or less  -> STRONG_RED
    """

    if early_change >= STRONG_THRESHOLD:
        return "STRONG_GREEN"

    elif early_change > 0:
        return "WEAK_GREEN"

    elif early_change <= -STRONG_THRESHOLD:
        return "STRONG_RED"

    else:
        return "WEAK_RED"


def get_direction(signal):
    if signal in ("STRONG_GREEN", "WEAK_GREEN"):
        return "BUY"

    return "SELL"


def evaluate(trades, strategy_name):

    wins = 0
    losses = 0

    for trade in trades:

        signal = trade["signal"]

        if strategy_name == "ALL":
            take_trade = True

        elif strategy_name == "STRONG_ONLY":
            take_trade = signal in (
                "STRONG_GREEN",
                "STRONG_RED",
            )

        elif strategy_name == "STRONG_GREEN_PLUS_RED":
            take_trade = signal in (
                "STRONG_GREEN",
                "WEAK_RED",
                "STRONG_RED",
            )

        elif strategy_name == "STRONG_BOTH":
            take_trade = signal in (
                "STRONG_GREEN",
                "STRONG_RED",
            )

        else:
            take_trade = False

        if not take_trade:
            continue

        direction = get_direction(signal)

        if direction == "BUY":
            won = trade["future_change"] > 0
        else:
            won = trade["future_change"] < 0

        if won:
            wins += 1
        else:
            losses += 1

    total = wins + losses

    if total == 0:
        return 0, 0, 0.0, 0.0, 0.0

    win_rate = wins / total

    pnl = (
        wins * PAYOUT
        - losses
    )

    # Calculate sequential drawdown.
    balance = 0.0
    peak = 0.0
    max_drawdown = 0.0

    for trade in trades:

        signal = trade["signal"]

        if strategy_name == "ALL":
            take_trade = True

        elif strategy_name == "STRONG_ONLY":
            take_trade = signal in (
                "STRONG_GREEN",
                "STRONG_RED",
            )

        elif strategy_name == "STRONG_GREEN_PLUS_RED":
            take_trade = signal in (
                "STRONG_GREEN",
                "WEAK_RED",
                "STRONG_RED",
            )

        elif strategy_name == "STRONG_BOTH":
            take_trade = signal in (
                "STRONG_GREEN",
                "STRONG_RED",
            )

        else:
            take_trade = False

        if not take_trade:
            continue

        direction = get_direction(signal)

        if direction == "BUY":
            won = trade["future_change"] > 0
        else:
            won = trade["future_change"] < 0

        if won:
            balance += PAYOUT
        else:
            balance -= 1.0

        peak = max(peak, balance)

        drawdown = peak - balance

        max_drawdown = max(
            max_drawdown,
            drawdown,
        )

    return (
        total,
        wins,
        win_rate,
        pnl,
        max_drawdown,
    )


def main():

    quotes = load_quotes()

    print()
    print("=" * 78)
    print("CHRONOLOGICAL EARLY-SIGNAL FILTER VALIDATION")
    print("=" * 78)

    print(f"Raw quotes:       {len(quotes)}")
    print(f"Early window:     {EARLY_WINDOW}s")
    print(f"Trade duration:   {HORIZON}s")
    print(f"Strong threshold: {STRONG_THRESHOLD}")
    print()

    # ---------------------------------------------------------
    # Build every possible signal
    # ---------------------------------------------------------

    trades = []

    for i in range(len(quotes)):

        current_time = quotes[i]["timestamp"]
        current_price = quotes[i]["price"]

        early_index = find_price_at_or_after(
            quotes,
            i,
            current_time + EARLY_WINDOW,
        )

        if early_index is None:
            continue

        future_index = find_price_at_or_after(
            quotes,
            i,
            current_time + HORIZON,
        )

        if future_index is None:
            continue

        early_price = quotes[early_index]["price"]
        future_price = quotes[future_index]["price"]

        early_change = (
            early_price
            - current_price
        )

        future_change = (
            future_price
            - current_price
        )

        signal = get_signal(early_change)

        trades.append({
            "index": i,
            "timestamp": current_time,
            "early_change": early_change,
            "future_change": future_change,
            "signal": signal,
        })

    # ---------------------------------------------------------
    # Chronological test split
    # ---------------------------------------------------------

    split_time = quotes[
        int(len(quotes) * TRAIN_RATIO)
    ]["timestamp"]

    test_trades = [
        trade
        for trade in trades
        if trade["timestamp"] >= split_time
    ]

    print(f"Total signals:    {len(trades)}")
    print(f"Test signals:     {len(test_trades)}")

    print()
    print("=" * 78)
    print("SIGNAL DISTRIBUTION — TEST REGION")
    print("=" * 78)

    for signal in [
        "STRONG_GREEN",
        "WEAK_GREEN",
        "WEAK_RED",
        "STRONG_RED",
    ]:

        count = sum(
            1
            for trade in test_trades
            if trade["signal"] == signal
        )

        print(
            f"{signal:15s}: "
            f"{count:5d} "
            f"({count / len(test_trades):.2%})"
        )

    # ---------------------------------------------------------
    # Evaluate strategies
    # ---------------------------------------------------------

    strategies = [
        "ALL",
        "STRONG_ONLY",
        "STRONG_GREEN_PLUS_RED",
        "STRONG_BOTH",
    ]

    print()
    print("=" * 78)
    print("FILTER COMPARISON — UNSEEN TEST REGION")
    print("=" * 78)

    print(
        f"{'Strategy':25s}"
        f"{'Trades':>8s}"
        f"{'Wins':>8s}"
        f"{'Loss':>8s}"
        f"{'Win %':>10s}"
        f"{'P/L':>12s}"
        f"{'DD':>10s}"
    )

    print("-" * 78)

    results = []

    for strategy in strategies:

        total, wins, win_rate, pnl, drawdown = evaluate(
            test_trades,
            strategy,
        )

        losses = total - wins

        results.append({
            "strategy": strategy,
            "trades": total,
            "wins": wins,
            "losses": losses,
            "win_rate": win_rate,
            "pnl": pnl,
            "drawdown": drawdown,
        })

        print(
            f"{strategy:25s}"
            f"{total:8d}"
            f"{wins:8d}"
            f"{losses:8d}"
            f"{win_rate:9.2%}"
            f"{pnl:12.2f}"
            f"{drawdown:10.2f}"
        )

    # ---------------------------------------------------------
    # Individual signal performance
    # ---------------------------------------------------------

    print()
    print("=" * 78)
    print("INDIVIDUAL SIGNAL PERFORMANCE")
    print("=" * 78)

    for signal in [
        "STRONG_GREEN",
        "WEAK_GREEN",
        "WEAK_RED",
        "STRONG_RED",
    ]:

        selected = [
            trade
            for trade in test_trades
            if trade["signal"] == signal
        ]

        if not selected:
            continue

        direction = get_direction(signal)

        wins = 0

        for trade in selected:

            if direction == "BUY":
                won = trade["future_change"] > 0
            else:
                won = trade["future_change"] < 0

            if won:
                wins += 1

        total = len(selected)
        losses = total - wins
        win_rate = wins / total

        pnl = (
            wins * PAYOUT
            - losses
        )

        print()
        print(signal)
        print("-" * 40)
        print(f"Direction:  {direction}")
        print(f"Trades:     {total}")
        print(f"Wins:       {wins}")
        print(f"Losses:     {losses}")
        print(f"Win rate:   {win_rate:.2%}")
        print(f"P/L:        {pnl:+.2f}")

    print()
    print("=" * 78)
    print("DONE")
    print("=" * 78)


if __name__ == "__main__":
    main()