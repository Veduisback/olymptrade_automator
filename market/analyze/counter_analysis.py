import csv
from pathlib import Path

RAW_FILE = Path("data/ASIA_X_20260811_110512.csv")

EARLY_WINDOW = 3.0
STRONG_THRESHOLD = 0.05
TRADE_DURATION = 15.0

CHECK_TIMES = [1.0, 2.0, 3.0, 4.0, 5.0]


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


def get_signal(quotes, index):

    start_time = quotes[index]["timestamp"]
    start_price = quotes[index]["price"]

    signal_time = (
        start_time + EARLY_WINDOW
    )

    signal_index = find_index_at_or_after(
        quotes,
        index + 1,
        signal_time
    )

    if signal_index is None:
        return None

    signal_price = quotes[signal_index]["price"]

    movement = (
        signal_price - start_price
    )

    if movement >= STRONG_THRESHOLD:

        return {
            "direction": "BUY",
            "signal_index": signal_index,
            "signal_price": signal_price,
        }

    if movement <= -STRONG_THRESHOLD:

        return {
            "direction": "SELL",
            "signal_index": signal_index,
            "signal_price": signal_price,
        }

    return None


def analyze_trade(
    quotes,
    signal_index,
    direction
):

    entry_time = quotes[signal_index]["timestamp"]
    entry_price = quotes[signal_index]["price"]

    result = {
        "entry_time": entry_time,
        "entry_price": entry_price,
        "direction": direction,
    }

    # --------------------------------------------------
    # PRICE AT EACH COUNTER CHECKPOINT
    # --------------------------------------------------

    for seconds in CHECK_TIMES:

        target_time = (
            entry_time + seconds
        )

        index = find_index_at_or_after(
            quotes,
            signal_index + 1,
            target_time
        )

        if index is None:
            return None

        price = quotes[index]["price"]

        result[f"price_{seconds}"] = price

        change = (
            price - entry_price
        )

        result[f"change_{seconds}"] = change

        if direction == "BUY":

            result[f"adverse_{seconds}"] = (
                change < 0
            )

        else:

            result[f"adverse_{seconds}"] = (
                change > 0
            )

    # --------------------------------------------------
    # EXPIRY
    # --------------------------------------------------

    expiry_time = (
        entry_time + TRADE_DURATION
    )

    expiry_index = find_index_at_or_after(
        quotes,
        signal_index + 1,
        expiry_time
    )

    if expiry_index is None:
        return None

    expiry_price = quotes[expiry_index]["price"]

    result["expiry_price"] = expiry_price

    if direction == "BUY":

        result["initial_win"] = (
            expiry_price > entry_price
        )

    else:

        result["initial_win"] = (
            expiry_price < entry_price
        )

    # --------------------------------------------------
    # COUNTER OUTCOME AT EACH CHECKPOINT
    # --------------------------------------------------

    for seconds in CHECK_TIMES:

        adverse = result[
            f"adverse_{seconds}"
        ]

        if not adverse:

            result[
                f"counter_win_{seconds}"
            ] = None

            continue

        # Counter direction is opposite
        # to the original direction.

        if direction == "BUY":

            counter_win = (
                expiry_price < entry_price
            )

        else:

            counter_win = (
                expiry_price > entry_price
            )

        result[
            f"counter_win_{seconds}"
        ] = counter_win

    result["expiry_index"] = expiry_index

    return result


def main():

    print()
    print("=" * 70)
    print("COUNTER TRADE BEHAVIOR ANALYSIS")
    print("=" * 70)

    quotes = load_quotes()

    print(
        f"Raw quotes:       {len(quotes)}"
    )

    print(
        f"Early signal:     {EARLY_WINDOW:.1f}s"
    )

    print(
        f"Strong threshold: {STRONG_THRESHOLD:.2f}"
    )

    print(
        f"Trade duration:   {TRADE_DURATION:.1f}s"
    )

    # Use exactly the same chronological
    # 70/30 split as the strict backtest.

    split = int(
        len(quotes) * 0.70
    )

    print(
        f"Test region:      {split} -> {len(quotes)}"
    )

    print()
    print("=" * 70)
    print("COLLECTING TEST TRADES")
    print("=" * 70)

    trades = []

    i = split

    while i < len(quotes):

        signal = get_signal(
            quotes,
            i
        )

        if signal is None:

            i += 1
            continue

        signal_index = signal[
            "signal_index"
        ]

        direction = signal[
            "direction"
        ]

        trade = analyze_trade(
            quotes,
            signal_index,
            direction
        )

        if trade is None:

            i += 1
            continue

        trades.append(trade)

        # Prevent overlapping trades.

        i = trade[
            "expiry_index"
        ] + 1

    print(
        f"Trades analyzed:  {len(trades)}"
    )

    # --------------------------------------------------
    # INITIAL SIGNAL
    # --------------------------------------------------

    initial_wins = sum(
        1
        for t in trades
        if t["initial_win"]
    )

    initial_losses = (
        len(trades)
        - initial_wins
    )

    print()
    print("=" * 70)
    print("INITIAL SIGNAL")
    print("=" * 70)

    print(
        f"Wins:             {initial_wins}"
    )

    print(
        f"Losses:           {initial_losses}"
    )

    print(
        f"Win rate:         "
        f"{initial_wins / len(trades):.2%}"
    )

    # --------------------------------------------------
    # COUNTER ANALYSIS
    # --------------------------------------------------

    print()
    print("=" * 70)
    print("COUNTER TIMING ANALYSIS")
    print("=" * 70)

    print(
        f"{'Time':>7}"
        f"{'Adverse':>10}"
        f"{'Counter Wins':>15}"
        f"{'Counter Loss':>15}"
        f"{'Success %':>12}"
    )

    print("-" * 70)

    for seconds in CHECK_TIMES:

        adverse_trades = [

            t
            for t in trades

            if t[
                f"adverse_{seconds}"
            ]
        ]

        counter_wins = sum(

            1
            for t in adverse_trades

            if t[
                f"counter_win_{seconds}"
            ]
        )

        counter_losses = (
            len(adverse_trades)
            - counter_wins
        )

        if adverse_trades:

            success_rate = (
                counter_wins
                / len(adverse_trades)
            )

        else:

            success_rate = 0.0

        print(
            f"{seconds:>6.1f}s"
            f"{len(adverse_trades):>10}"
            f"{counter_wins:>15}"
            f"{counter_losses:>15}"
            f"{success_rate:>11.2%}"
        )

    # --------------------------------------------------
    # DIRECTION BREAKDOWN
    # --------------------------------------------------

    print()
    print("=" * 70)
    print("DIRECTION BREAKDOWN")
    print("=" * 70)

    for direction in [
        "BUY",
        "SELL",
    ]:

        subset = [
            t
            for t in trades
            if t["direction"] == direction
        ]

        wins = sum(
            1
            for t in subset
            if t["initial_win"]
        )

        print()
        print(direction)

        print(
            f"Trades:     {len(subset)}"
        )

        print(
            f"Wins:       {wins}"
        )

        print(
            f"Losses:     "
            f"{len(subset) - wins}"
        )

        if subset:

            print(
                f"Win rate:   "
                f"{wins / len(subset):.2%}"
            )

        for seconds in CHECK_TIMES:

            adverse = [
                t
                for t in subset
                if t[
                    f"adverse_{seconds}"
                ]
            ]

            counter_wins = sum(
                1
                for t in adverse
                if t[
                    f"counter_win_{seconds}"
                ]
            )

            if adverse:

                rate = (
                    counter_wins
                    / len(adverse)
                )

            else:

                rate = 0.0

            print(
                f"  {seconds:.0f}s counter: "
                f"{len(adverse):4d} adverse, "
                f"{counter_wins:4d} wins, "
                f"{rate:.2%}"
            )

    # --------------------------------------------------
    # SAVE RAW ANALYSIS
    # --------------------------------------------------

    output = Path(
        "data/counter_analysis.csv"
    )

    output.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    if trades:

        fields = list(
            trades[0].keys()
        )

        with open(
            output,
            "w",
            newline="",
            encoding="utf-8"
        ) as f:

            writer = csv.DictWriter(
                f,
                fieldnames=fields
            )

            writer.writeheader()

            writer.writerows(
                trades
            )

    print()
    print("=" * 70)

    print(
        f"Saved detailed analysis: {output}"
    )

    print("=" * 70)


if __name__ == "__main__":
    main()