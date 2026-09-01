import csv
from pathlib import Path

FILES = [
    Path("data/ASIA_X_20260811_110512.csv"),
    Path("data/ASIA_X_20260811_145230.csv"),
]

EARLY_WINDOW = 3.0
STRONG_THRESHOLD = 0.05
TRADE_DURATION = 15.0

# Historical momentum windows, in seconds.
REGIMES = [5.0, 10.0, 20.0, 30.0]

PAYOUT = 0.85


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


def future_index(quotes, start, target_time):

    for i in range(start, len(quotes)):
        if quotes[i]["timestamp"] >= target_time:
            return i

    return None


def historical_index(quotes, start, target_time):

    i = start

    while i >= 0:
        if quotes[i]["timestamp"] <= target_time:
            return i

        i -= 1

    return None


def test_session(quotes, test_start):

    results = {
        window: {
            "all": [],
            "bearish": [],
            "bullish": [],
            "neutral": [],
        }
        for window in REGIMES
    }

    i = test_start

    while i < len(quotes):

        entry_start = quotes[i]["timestamp"]

        # --------------------------------------------------
        # 3 SECOND EARLY SIGNAL
        # --------------------------------------------------

        signal_i = future_index(
            quotes,
            i + 1,
            entry_start + EARLY_WINDOW
        )

        if signal_i is None:
            break

        signal_price = quotes[signal_i]["price"]

        early_move = signal_price - quotes[i]["price"]

        # Only investigate STRONG RED signals.
        if early_move > -STRONG_THRESHOLD:
            i += 1
            continue

        signal_time = quotes[signal_i]["timestamp"]

        # --------------------------------------------------
        # 15 SECOND EXPIRY
        # --------------------------------------------------

        expiry_i = future_index(
            quotes,
            signal_i + 1,
            signal_time + TRADE_DURATION
        )

        if expiry_i is None:
            break

        expiry_price = quotes[expiry_i]["price"]

        # SELL wins if price is lower.
        won = expiry_price < signal_price

        # --------------------------------------------------
        # HISTORICAL REGIME
        # --------------------------------------------------

        for window in REGIMES:

            past_i = historical_index(
                quotes,
                signal_i - 1,
                signal_time - window
            )

            if past_i is None:
                continue

            past_price = quotes[past_i]["price"]

            momentum = signal_price - past_price

            if momentum < -0.01:
                regime = "bearish"

            elif momentum > 0.01:
                regime = "bullish"

            else:
                regime = "neutral"

            results[window]["all"].append(won)
            results[window][regime].append(won)

        # No overlapping trades.
        i = expiry_i + 1

    return results


def stats(trades):

    if not trades:
        return 0, 0, 0, 0.0, 0.0

    wins = sum(trades)
    losses = len(trades) - wins

    win_rate = wins / len(trades)

    pnl = (
        wins * PAYOUT
        - losses
    )

    return (
        len(trades),
        wins,
        losses,
        win_rate,
        pnl,
    )


def main():

    print()
    print("=" * 75)
    print("STRICT HISTORICAL REGIME FILTER TEST")
    print("=" * 75)

    print(
        f"Early signal:       {EARLY_WINDOW:.1f}s"
    )

    print(
        f"Strong threshold:   {STRONG_THRESHOLD:.2f}"
    )

    print(
        f"Trade duration:     {TRADE_DURATION:.1f}s"
    )

    print(
        f"Sessions:            {len(FILES)}"
    )

    for path in FILES:

        quotes = load_quotes(path)

        test_start = int(len(quotes) * 0.70)

        print()
        print("=" * 75)
        print(path.name)
        print("=" * 75)

        print(
            f"Quotes:              {len(quotes)}"
        )

        print(
            f"Test region:         "
            f"{test_start} -> {len(quotes)}"
        )

        results = test_session(
            quotes,
            test_start
        )

        for window in REGIMES:

            print()
            print(
                f"--- HISTORICAL MOMENTUM: "
                f"{window:.0f}s ---"
            )

            for regime in [
                "all",
                "bearish",
                "bullish",
                "neutral",
            ]:

                (
                    trades,
                    wins,
                    losses,
                    win_rate,
                    pnl,
                ) = stats(
                    results[window][regime]
                )

                print(
                    f"{regime:8s} "
                    f"{trades:4d} trades "
                    f"{wins:4d}W "
                    f"{losses:4d}L "
                    f"{win_rate:7.2%} "
                    f"P/L {pnl:+8.2f}"
                )


if __name__ == "__main__":
    main()