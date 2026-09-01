import csv
from pathlib import Path

PAYOUT = 0.85

DATA_FILE = Path("data/ASIA_X_20260811_110512.csv")

TRADE_DURATION = 15.0
COUNTER_AFTER = 3.0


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


def price_at_or_after(quotes, start_index, target_time):
    """
    Return the first quote at or after target_time.
    """

    for i in range(start_index, len(quotes)):

        if quotes[i]["timestamp"] >= target_time:
            return i

    return None


def trade_result(direction, entry_price, exit_price):
    """
    direction:
        1  = BUY
       -1  = SELL

    Returns True for winning trade.
    """

    if direction == 1:
        return exit_price > entry_price

    return exit_price < entry_price


def simulate_no_counter(quotes):
    """
    Reference strategy:
    BUY every valid opportunity.

    This is intentionally simple.
    """

    balance = 0.0
    curve = []

    wins = 0
    losses = 0

    i = 0

    while i < len(quotes):

        entry = quotes[i]

        exit_index = price_at_or_after(
            quotes,
            i + 1,
            entry["timestamp"] + TRADE_DURATION,
        )

        if exit_index is None:
            break

        exit_price = quotes[exit_index]["price"]

        direction = 1

        if trade_result(
            direction,
            entry["price"],
            exit_price,
        ):
            balance += PAYOUT
            wins += 1
        else:
            balance -= 1.0
            losses += 1

        curve.append(balance)

        i = exit_index + 1

    return {
        "balance": balance,
        "curve": curve,
        "wins": wins,
        "losses": losses,
    }


def simulate_counter(quotes):
    """
    BUY initially.

    After 3 seconds:

        if price is still favorable:
            keep original direction

        if price is adverse:
            reverse direction

    The final result is evaluated at the
    original 15-second expiration.

    IMPORTANT:
    This is a research simulation, not a live
    trading implementation.
    """

    balance = 0.0
    curve = []

    wins = 0
    losses = 0
    counters = 0

    i = 0

    while i < len(quotes):

        entry = quotes[i]

        entry_price = entry["price"]
        entry_time = entry["timestamp"]

        counter_index = price_at_or_after(
            quotes,
            i + 1,
            entry_time + COUNTER_AFTER,
        )

        exit_index = price_at_or_after(
            quotes,
            i + 1,
            entry_time + TRADE_DURATION,
        )

        if counter_index is None or exit_index is None:
            break

        counter_price = quotes[counter_index]["price"]
        exit_price = quotes[exit_index]["price"]

        # Initial direction = BUY
        direction = 1

        # --------------------------------------------------
        # COUNTER DECISION
        # --------------------------------------------------

        if counter_price < entry_price:

            direction = -1
            counters += 1

        # --------------------------------------------------
        # FINAL RESULT
        # --------------------------------------------------

        if trade_result(
            direction,
            entry_price,
            exit_price,
        ):

            balance += PAYOUT
            wins += 1

        else:

            balance -= 1.0
            losses += 1

        curve.append(balance)

        i = exit_index + 1

    return {
        "balance": balance,
        "curve": curve,
        "wins": wins,
        "losses": losses,
        "counters": counters,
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


def print_result(name, result):

    total = (
        result["wins"]
        + result["losses"]
    )

    win_rate = (
        result["wins"] / total
        if total
        else 0.0
    )

    print()
    print("=" * 70)
    print(name)
    print("=" * 70)

    print(f"Trades:        {total}")
    print(f"Wins:          {result['wins']}")
    print(f"Losses:        {result['losses']}")
    print(f"Win rate:      {win_rate:.2%}")

    if "counters" in result:

        print(
            f"Counters:      {result['counters']}"
        )

        print(
            f"Counter rate:  "
            f"{result['counters'] / total:.2%}"
        )

    print(
        f"Final P/L:     {result['balance']:+.2f}"
    )

    print(
        f"Max drawdown:  "
        f"{max_drawdown(result['curve']):.2f}"
    )


def main():

    print()
    print("=" * 70)
    print("COUNTER-TRADE SIMULATOR V2")
    print("=" * 70)

    print(f"Payout:          {PAYOUT:.0%}")
    print(f"Trade duration:  {TRADE_DURATION:.1f}s")
    print(f"Counter check:   {COUNTER_AFTER:.1f}s")

    quotes = load_quotes()

    print(f"Raw quotes:      {len(quotes)}")

    # --------------------------------------------------
    # BASELINE
    # --------------------------------------------------

    baseline = simulate_no_counter(quotes)

    print_result(
        "BASELINE — NO COUNTER",
        baseline,
    )

    # --------------------------------------------------
    # COUNTER STRATEGY
    # --------------------------------------------------

    counter = simulate_counter(quotes)

    print_result(
        "COUNTER STRATEGY",
        counter,
    )

    # --------------------------------------------------
    # COMPARISON
    # --------------------------------------------------

    print()
    print("=" * 70)
    print("COMPARISON")
    print("=" * 70)

    print(
        f"Baseline P/L:  "
        f"{baseline['balance']:+.2f}"
    )

    print(
        f"Counter P/L:   "
        f"{counter['balance']:+.2f}"
    )

    improvement = (
        counter["balance"]
        - baseline["balance"]
    )

    print(
        f"Improvement:   "
        f"{improvement:+.2f}"
    )

    print("=" * 70)


if __name__ == "__main__":
    main()