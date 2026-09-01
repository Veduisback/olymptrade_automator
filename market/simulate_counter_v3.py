import csv
from pathlib import Path

PAYOUT = 0.85

DATA_FILE = Path(
    "data/ASIA_X_20260811_110512.csv"
)

TRADE_DURATION = 15.0

COUNTER_TIMES = [
    1.0,
    2.0,
    3.0,
    4.0,
    5.0,
]


def load_quotes():

    quotes = []

    with open(
        DATA_FILE,
        "r",
        encoding="utf-8",
    ) as f:

        reader = csv.DictReader(f)

        for row in reader:

            quotes.append({
                "timestamp": float(
                    row["timestamp"]
                ),
                "price": float(
                    row["price"]
                ),
            })

    return quotes


def find_quote_at_or_after(
    quotes,
    start_index,
    target_time,
):

    for i in range(
        start_index,
        len(quotes),
    ):

        if (
            quotes[i]["timestamp"]
            >= target_time
        ):

            return i

    return None


def trade_wins(
    direction,
    entry_price,
    exit_price,
):

    if direction == 1:
        return exit_price > entry_price

    return exit_price < entry_price


def simulate(
    quotes,
    initial_direction,
    counter_after,
):

    balance = 0.0

    wins = 0
    losses = 0

    initial_wins = 0
    initial_losses = 0

    counter_wins = 0
    counter_losses = 0

    counter_trades = 0

    equity_curve = []

    i = 0

    while i < len(quotes):

        entry_time = quotes[i]["timestamp"]
        entry_price = quotes[i]["price"]

        # --------------------------------------------------
        # INITIAL TRADE EXPIRY
        # --------------------------------------------------

        initial_exit_index = find_quote_at_or_after(
            quotes,
            i + 1,
            entry_time + TRADE_DURATION,
        )

        if initial_exit_index is None:
            break

        initial_exit_price = quotes[
            initial_exit_index
        ]["price"]

        # --------------------------------------------------
        # INITIAL TRADE RESULT
        # --------------------------------------------------

        initial_win = trade_wins(
            initial_direction,
            entry_price,
            initial_exit_price,
        )

        if initial_win:

            balance += PAYOUT

            wins += 1
            initial_wins += 1

        else:

            balance -= 1.0

            losses += 1
            initial_losses += 1

        # --------------------------------------------------
        # COUNTER CHECK
        # --------------------------------------------------

        counter_index = find_quote_at_or_after(
            quotes,
            i + 1,
            entry_time + counter_after,
        )

        if counter_index is None:
            break

        counter_price = quotes[
            counter_index
        ]["price"]

        # Determine whether initial trade
        # is losing at counter time.

        if initial_direction == 1:

            adverse = (
                counter_price
                < entry_price
            )

        else:

            adverse = (
                counter_price
                > entry_price
            )

        # --------------------------------------------------
        # OPEN INDEPENDENT COUNTER TRADE
        # --------------------------------------------------

        if adverse:

            counter_trades += 1

            counter_direction = (
                -initial_direction
            )

            counter_entry_time = quotes[
                counter_index
            ]["timestamp"]

            counter_exit_index = find_quote_at_or_after(
                quotes,
                counter_index + 1,
                counter_entry_time
                + TRADE_DURATION,
            )

            if counter_exit_index is not None:

                counter_exit_price = quotes[
                    counter_exit_index
                ]["price"]

                counter_win = trade_wins(
                    counter_direction,
                    counter_price,
                    counter_exit_price,
                )

                if counter_win:

                    balance += PAYOUT

                    wins += 1
                    counter_wins += 1

                else:

                    balance -= 1.0

                    losses += 1
                    counter_losses += 1

        equity_curve.append(balance)

        # Don't open another initial trade
        # until the original trade has expired.

        i = initial_exit_index + 1

    total_trades = (
        wins + losses
    )

    win_rate = (
        wins / total_trades
        if total_trades
        else 0.0
    )

    return {
        "balance": balance,
        "wins": wins,
        "losses": losses,
        "win_rate": win_rate,

        "initial_wins": initial_wins,
        "initial_losses": initial_losses,

        "counter_trades": counter_trades,
        "counter_wins": counter_wins,
        "counter_losses": counter_losses,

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


def print_result(
    direction_name,
    counter_time,
    result,
):

    total = (
        result["wins"]
        + result["losses"]
    )

    counter_rate = (
        result["counter_trades"]
        / result["initial_wins"]
        + result["initial_losses"]
        if False
        else result["counter_trades"]
        / (
            result["initial_wins"]
            + result["initial_losses"]
        )
    )

    print(
        f"{direction_name:5s} "
        f"{counter_time:>4.1f}s "
        f"{total:>6d} "
        f"{result['win_rate']:>8.2%} "
        f"{result['counter_trades']:>8d} "
        f"{counter_rate:>9.2%} "
        f"{result['balance']:>10.2f} "
        f"{max_drawdown(result['curve']):>9.2f}"
    )

    print(
        f"      Initial: "
        f"{result['initial_wins']}W / "
        f"{result['initial_losses']}L"
    )

    print(
        f"      Counter: "
        f"{result['counter_wins']}W / "
        f"{result['counter_losses']}L"
    )


def main():

    print()
    print("=" * 100)
    print("COUNTER-TRADE SIMULATOR V3")
    print("=" * 100)

    print(
        f"Payout:          {PAYOUT:.0%}"
    )

    print(
        f"Trade duration:  "
        f"{TRADE_DURATION:.1f}s"
    )

    print(
        f"Raw data:        {DATA_FILE}"
    )

    quotes = load_quotes()

    print(
        f"Raw quotes:      {len(quotes)}"
    )

    print()
    print(
        f"{'Dir':5s} "
        f"{'Time':>4s} "
        f"{'Trades':>6s} "
        f"{'Win%':>8s} "
        f"{'Counters':>8s} "
        f"{'Counter%':>9s} "
        f"{'P/L':>10s} "
        f"{'Drawdown':>9s}"
    )

    print("-" * 100)

    results = []

    for direction_name, direction in [
        ("BUY", 1),
        ("SELL", -1),
    ]:

        for counter_time in COUNTER_TIMES:

            result = simulate(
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
                counter_time,
                result,
            )

    print()
    print("=" * 100)
    print("BEST RESULTS")
    print("=" * 100)

    best = sorted(
        results,
        key=lambda x: x[2]["balance"],
        reverse=True,
    )

    for (
        direction_name,
        counter_time,
        result,
    ) in best[:5]:

        print(
            f"{direction_name:5s} "
            f"{counter_time:.1f}s "
            f"P/L={result['balance']:+.2f} "
            f"Win={result['win_rate']:.2%} "
            f"Counters={result['counter_trades']}"
        )

    print("=" * 100)


if __name__ == "__main__":
    main()