import csv
from pathlib import Path

PAYOUT = 0.85
TRADE_DURATION = 15.0
COUNTER_TIMES = [1.0, 2.0, 3.0, 4.0, 5.0]

DATA_FILE = Path("data/ASIA_X_20260811_110512.csv")


def load_quotes():
    quotes = []

    with open(DATA_FILE, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)

        for row in reader:
            quotes.append({
                "timestamp": float(row["timestamp"]),
                "price": float(row["price"]),
            })

    return quotes


def find_quote_at_or_after(quotes, start_index, target_time):

    for i in range(start_index, len(quotes)):

        if quotes[i]["timestamp"] >= target_time:
            return i

    return None


def run_strategy(quotes, initial_direction, counter_after):

    balance = 0.0

    wins = 0
    losses = 0
    counters = 0

    equity_curve = []

    i = 0

    while i < len(quotes):

        entry_time = quotes[i]["timestamp"]
        entry_price = quotes[i]["price"]

        counter_index = find_quote_at_or_after(
            quotes,
            i + 1,
            entry_time + counter_after,
        )

        exit_index = find_quote_at_or_after(
            quotes,
            i + 1,
            entry_time + TRADE_DURATION,
        )

        if counter_index is None or exit_index is None:
            break

        counter_price = quotes[counter_index]["price"]
        exit_price = quotes[exit_index]["price"]

        direction = initial_direction

        # Determine whether the trade is losing
        # at the counter-check time.
        if initial_direction == 1:

            adverse = counter_price < entry_price

        else:

            adverse = counter_price > entry_price

        if adverse:

            direction *= -1
            counters += 1

        # Evaluate final position.
        if direction == 1:

            won = exit_price > entry_price

        else:

            won = exit_price < entry_price

        if won:

            balance += PAYOUT
            wins += 1

        else:

            balance -= 1.0
            losses += 1

        equity_curve.append(balance)

        i = exit_index + 1

    trades = wins + losses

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
        "balance": balance,
        "curve": equity_curve,
    }


def max_drawdown(curve):

    if not curve:
        return 0.0

    peak = curve[0]
    maximum = 0.0

    for value in curve:

        if value > peak:
            peak = value

        drawdown = peak - value

        if drawdown > maximum:
            maximum = drawdown

    return maximum


def print_result(direction_name, direction, counter_time, result):

    print(
        f"{direction_name:5s} "
        f"{counter_time:>4.1f}s "
        f"{result['trades']:>5d} "
        f"{result['win_rate']:>8.2%} "
        f"{result['counters']:>7d} "
        f"{result['balance']:>9.2f} "
        f"{max_drawdown(result['curve']):>9.2f}"
    )


def main():

    print()
    print("=" * 90)
    print("COUNTER-TRADE TIMING SWEEP")
    print("=" * 90)

    print(f"Payout:         {PAYOUT:.0%}")
    print(f"Trade duration: {TRADE_DURATION:.1f}s")
    print(f"Raw data:       {DATA_FILE}")

    quotes = load_quotes()

    print(f"Raw quotes:     {len(quotes)}")

    print()
    print(
        f"{'Direction':5s} "
        f"{'Time':>4s} "
        f"{'Trades':>5s} "
        f"{'Win %':>8s} "
        f"{'Counter':>7s} "
        f"{'P/L':>9s} "
        f"{'Drawdown':>9s}"
    )

    print("-" * 90)

    results = []

    for direction_name, direction in [
        ("BUY", 1),
        ("SELL", -1),
    ]:

        for counter_time in COUNTER_TIMES:

            result = run_strategy(
                quotes,
                direction,
                counter_time,
            )

            results.append(
                (
                    direction_name,
                    counter_time,
                    result,
                )
            )

            print_result(
                direction_name,
                direction,
                counter_time,
                result,
            )

    print()
    print("=" * 90)
    print("BEST RESULTS")
    print("=" * 90)

    best = sorted(
        results,
        key=lambda x: x[2]["balance"],
        reverse=True,
    )

    for direction_name, counter_time, result in best[:5]:

        print(
            f"{direction_name:5s} "
            f"{counter_time:.1f}s "
            f"P/L={result['balance']:+.2f} "
            f"Win={result['win_rate']:.2%} "
            f"DD={max_drawdown(result['curve']):.2f}"
        )

    print("=" * 90)


if __name__ == "__main__":
    main()