import csv
import json
import time
from datetime import datetime
from pathlib import Path
from collections import deque

from playwright.sync_api import sync_playwright


# ============================================================
# CONFIGURATION
# ============================================================

PLATFORM_URL = "https://olymptrade.com/platform"
PROFILE_DIR = "./browser_profile"

PAIR = "ASIA_X"

DATA_DIR = Path("data")
DATA_DIR.mkdir(exist_ok=True)

# ------------------------------------------------------------
# Trade
# ------------------------------------------------------------

TRADE_DURATION = 15.0
PAYOUT = 0.85

# ------------------------------------------------------------
# Momentum windows
# ------------------------------------------------------------

WINDOW_1S = 1.0
WINDOW_3S = 3.0
WINDOW_5S = 5.0
WINDOW_10S = 10.0

# ------------------------------------------------------------
# Signal thresholds
#
# IMPORTANT:
# These are experimental starting values.
# We should optimize them only using training data.
# ------------------------------------------------------------

MIN_MOMENTUM_3S = 0.03
MIN_MOMENTUM_5S = 0.04

# Maximum short-term movement considered "reasonable".
# Prevents blindly chasing huge spikes.

MAX_MOMENTUM_3S = 0.30

# ------------------------------------------------------------
# Volatility
# ------------------------------------------------------------

MIN_VOLATILITY = 0.005
MAX_VOLATILITY = 0.30

# ------------------------------------------------------------
# Direction consistency
# ------------------------------------------------------------

MIN_CONSISTENCY = 0.70

# ------------------------------------------------------------
# Cooldown
# ------------------------------------------------------------

COOLDOWN = 1.0


# ============================================================
# CSV
# ============================================================

SESSION_TIME = datetime.now().strftime(
    "%Y%m%d_%H%M%S"
)

CSV_PATH = (
    DATA_DIR
    / f"paper_trades_{PAIR}_{SESSION_TIME}.csv"
)


# ============================================================
# QUOTE PARSER
# ============================================================

def parse_quote(payload):

    try:

        if isinstance(payload, bytes):

            payload = payload.decode(
                "utf-8",
                errors="replace"
            )

        data = json.loads(payload)

        if not isinstance(data, list):

            data = [data]

        for event in data:

            if not isinstance(event, dict):
                continue

            if event.get("e") != 1:
                continue

            data_field = event.get("d")

            if not isinstance(data_field, list):
                continue

            for item in data_field:

                if not isinstance(item, dict):
                    continue

                if item.get("p") != PAIR:
                    continue

                timestamp = item.get("t")
                price = item.get("q")

                if timestamp is None:
                    continue

                if price is None:
                    continue

                return (
                    float(timestamp),
                    float(price)
                )

    except Exception:
        pass

    return None


# ============================================================
# PAPER TRADER
# ============================================================

class MomentumTrader:

    def __init__(self):

        self.quotes = deque()

        self.active_trade = None

        self.trade_id = 0

        # ----------------------------------------------------
        # Statistics
        # ----------------------------------------------------

        self.wins = 0
        self.losses = 0

        self.total_pnl = 0.0

        self.signal_count = 0

        # ----------------------------------------------------
        # CSV
        # ----------------------------------------------------

        self.file = open(
            CSV_PATH,
            "w",
            newline="",
            encoding="utf-8"
        )

        self.writer = csv.writer(
            self.file
        )

        self.writer.writerow([

            "trade_id",

            "direction",

            "entry_timestamp",
            "entry_price",

            "expiry_timestamp",
            "expiry_price",

            "result",
            "pnl",

            # Signal diagnostics
            "momentum_1s",
            "momentum_3s",
            "momentum_5s",
            "momentum_10s",

            "acceleration",

            "volatility",

            "direction_consistency",

        ])

        self.file.flush()

    # ========================================================
    # FIND PRICE AT / BEFORE TIME
    # ========================================================

    def price_before(
        self,
        target_timestamp
    ):

        for q in reversed(self.quotes):

            if q["timestamp"] <= target_timestamp:

                return q["price"]

        return None

    # ========================================================
    # MOMENTUM
    # ========================================================

    def momentum(
        self,
        now,
        window
    ):

        current_price = (
            self.quotes[-1]["price"]
        )

        old_price = self.price_before(
            now - window
        )

        if old_price is None:
            return None

        return (
            current_price
            - old_price
        )

    # ========================================================
    # DIRECTION CONSISTENCY
    # ========================================================

    def direction_consistency(
        self,
        direction,
        now
    ):

        current = (
            self.quotes[-1]["price"]
        )

        previous_quotes = [

            q for q in self.quotes

            if (
                now - 5.0
                <= q["timestamp"]
                <= now
            )
        ]

        if len(previous_quotes) < 3:

            return None

        positive = 0
        negative = 0

        previous_price = (
            previous_quotes[0]["price"]
        )

        for q in previous_quotes[1:]:

            change = (
                q["price"]
                - previous_price
            )

            if change > 0:

                positive += 1

            elif change < 0:

                negative += 1

            previous_price = q["price"]

        total = positive + negative

        if total == 0:

            return 0.0

        if direction == "BUY":

            return positive / total

        return negative / total

    # ========================================================
    # VOLATILITY
    # ========================================================

    def volatility(self):

        if len(self.quotes) < 5:

            return None

        recent = list(self.quotes)[-30:]

        changes = []

        for i in range(1, len(recent)):

            change = abs(
                recent[i]["price"]
                - recent[i - 1]["price"]
            )

            changes.append(change)

        if not changes:

            return None

        return (
            sum(changes)
            / len(changes)
        )

    # ========================================================
    # SIGNAL
    # ========================================================

    def generate_signal(self):

        if len(self.quotes) < 10:

            return None

        now = self.quotes[-1]["timestamp"]

        current_price = (
            self.quotes[-1]["price"]
        )

        # ----------------------------------------------------
        # Momentum
        # ----------------------------------------------------

        m1 = self.momentum(
            now,
            WINDOW_1S
        )

        m3 = self.momentum(
            now,
            WINDOW_3S
        )

        m5 = self.momentum(
            now,
            WINDOW_5S
        )

        m10 = self.momentum(
            now,
            WINDOW_10S
        )

        if None in (
            m1,
            m3,
            m5,
            m10
        ):

            return None

        # ----------------------------------------------------
        # Acceleration
        #
        # If 1-second movement is stronger than the
        # average short-term movement, momentum is increasing.
        # ----------------------------------------------------

        acceleration = (
            m1
            - (m3 / 3.0)
        )

        # ----------------------------------------------------
        # Volatility
        # ----------------------------------------------------

        volatility = self.volatility()

        if volatility is None:

            return None

        if volatility < MIN_VOLATILITY:

            return None

        if volatility > MAX_VOLATILITY:

            return None

        # ----------------------------------------------------
        # Determine direction
        # ----------------------------------------------------

        if (
            m3 >= MIN_MOMENTUM_3S
            and m5 >= MIN_MOMENTUM_5S
            and m1 > 0
            and m10 > 0
        ):

            direction = "BUY"

        elif (
            m3 <= -MIN_MOMENTUM_3S
            and m5 <= -MIN_MOMENTUM_5S
            and m1 < 0
            and m10 < 0
        ):

            direction = "SELL"

        else:

            return None

        # ----------------------------------------------------
        # Don't chase giant spikes
        # ----------------------------------------------------

        if abs(m3) > MAX_MOMENTUM_3S:

            return None

        # ----------------------------------------------------
        # Acceleration confirmation
        # ----------------------------------------------------

        if direction == "BUY":

            if acceleration <= 0:

                return None

        else:

            if acceleration >= 0:

                return None

        # ----------------------------------------------------
        # Direction consistency
        # ----------------------------------------------------

        consistency = (
            self.direction_consistency(
                direction,
                now
            )
        )

        if consistency is None:

            return None

        if consistency < MIN_CONSISTENCY:

            return None

        # ----------------------------------------------------
        # SIGNAL
        # ----------------------------------------------------

        return {

            "direction": direction,

            "timestamp": now,

            "price": current_price,

            "m1": m1,

            "m3": m3,

            "m5": m5,

            "m10": m10,

            "acceleration": acceleration,

            "volatility": volatility,

            "consistency": consistency,
        }

    # ========================================================
    # START PAPER TRADE
    # ========================================================

    def start_trade(
        self,
        signal
    ):

        self.trade_id += 1

        self.signal_count += 1

        self.active_trade = {

            "trade_id":
                self.trade_id,

            "direction":
                signal["direction"],

            "entry_timestamp":
                signal["timestamp"],

            "entry_price":
                signal["price"],

            "expiry_timestamp":
                signal["timestamp"]
                + TRADE_DURATION,

            "m1":
                signal["m1"],

            "m3":
                signal["m3"],

            "m5":
                signal["m5"],

            "m10":
                signal["m10"],

            "acceleration":
                signal["acceleration"],

            "volatility":
                signal["volatility"],

            "consistency":
                signal["consistency"],
        }

        print()
        print(
            f"[TRADE #{self.trade_id}] "
            f"{signal['direction']}"
        )

        print(
            f"Entry price: {signal['price']:.4f}"
        )

        print(
            f"M1:  {signal['m1']:+.4f}"
        )

        print(
            f"M3:  {signal['m3']:+.4f}"
        )

        print(
            f"M5:  {signal['m5']:+.4f}"
        )

        print(
            f"M10: {signal['m10']:+.4f}"
        )

        print(
            f"Acceleration: "
            f"{signal['acceleration']:+.4f}"
        )

        print(
            f"Volatility: "
            f"{signal['volatility']:.4f}"
        )

        print(
            f"Consistency: "
            f"{signal['consistency']:.2%}"
        )

        print(
            f"Expiry: "
            f"{signal['timestamp'] + TRADE_DURATION:.3f}"
        )

        print(
            "[PAPER ONLY] No button clicked."
        )

    # ========================================================
    # COMPLETE TRADE
    # ========================================================

    def complete_trade(
        self,
        expiry_price
    ):

        trade = self.active_trade

        if trade is None:

            return

        entry_price = (
            trade["entry_price"]
        )

        direction = (
            trade["direction"]
        )

        if direction == "BUY":

            won = (
                expiry_price
                > entry_price
            )

        else:

            won = (
                expiry_price
                < entry_price
            )

        if won:

            result = "WIN"

            pnl = PAYOUT

            self.wins += 1

        else:

            result = "LOSS"

            pnl = -1.0

            self.losses += 1

        self.total_pnl += pnl

        # ----------------------------------------------------
        # ONLY NOW write the result.
        # ----------------------------------------------------

        self.writer.writerow([

            trade["trade_id"],

            direction,

            f"{trade['entry_timestamp']:.3f}",

            f"{entry_price:.4f}",

            f"{trade['expiry_timestamp']:.3f}",

            f"{expiry_price:.4f}",

            result,

            f"{pnl:.2f}",

            f"{trade['m1']:.5f}",

            f"{trade['m3']:.5f}",

            f"{trade['m5']:.5f}",

            f"{trade['m10']:.5f}",

            f"{trade['acceleration']:.5f}",

            f"{trade['volatility']:.5f}",

            f"{trade['consistency']:.4f}",

        ])

        self.file.flush()

        print()
        print(
            f"[RESULT #{trade['trade_id']}] "
            f"{result} "
            f"{pnl:+.2f}"
        )

        print(
            f"Entry:  {entry_price:.4f}"
        )

        print(
            f"Exit:   {expiry_price:.4f}"
        )

        print(
            f"Total P/L: "
            f"{self.total_pnl:+.2f}"
        )

        print("-" * 70)

        self.active_trade = None

    # ========================================================
    # PROCESS QUOTE
    # ========================================================

    def process_quote(
        self,
        timestamp,
        price
    ):

        self.quotes.append({

            "timestamp": timestamp,

            "price": price,

        })

        # ----------------------------------------------------
        # Keep roughly last 20 seconds.
        # ----------------------------------------------------

        cutoff = (
            timestamp - 20.0
        )

        while (
            self.quotes
            and self.quotes[0]["timestamp"]
            < cutoff
        ):

            self.quotes.popleft()

        # ----------------------------------------------------
        # Existing trade?
        #
        # IMPORTANT:
        # We don't generate another trade until this one
        # has completed.
        # ----------------------------------------------------

        if self.active_trade:

            if (
                timestamp
                >= self.active_trade[
                    "expiry_timestamp"
                ]
            ):

                self.complete_trade(
                    price
                )

            return

        # ----------------------------------------------------
        # New signal
        # ----------------------------------------------------

        signal = (
            self.generate_signal()
        )

        if signal is None:

            return

        self.start_trade(
            signal
        )

    # ========================================================
    # SUMMARY
    # ========================================================

    def summary(self):

        total = (
            self.wins
            + self.losses
        )

        win_rate = (
            self.wins / total
            if total
            else 0
        )

        print()
        print("=" * 70)
        print("MOMENTUM STRATEGY SUMMARY")
        print("=" * 70)

        print(
            f"Signals:       {self.signal_count}"
        )

        print(
            f"Trades:        {total}"
        )

        print(
            f"Wins:          {self.wins}"
        )

        print(
            f"Losses:        {self.losses}"
        )

        print(
            f"Win rate:      {win_rate:.2%}"
        )

        print(
            f"Final P/L:     {self.total_pnl:+.2f}"
        )

        print()

        print(
            "Break-even:    54.05%"
        )

        if win_rate >= 0.5405:

            print(
                "Status:        ABOVE break-even"
            )

        else:

            print(
                "Status:        BELOW break-even"
            )

        print("=" * 70)


# ============================================================
# MAIN
# ============================================================

def main():

    trader = MomentumTrader()

    print()
    print("=" * 70)
    print("15-SECOND MOMENTUM PAPER TRADER")
    print("=" * 70)

    print()
    print(f"Pair:             {PAIR}")
    print(f"Trade duration:   {TRADE_DURATION}s")
    print(f"Payout:           {PAYOUT:.0%}")

    print()
    print("STRATEGY")
    print("------------------------------")

    print(
        f"1s momentum:      enabled"
    )

    print(
        f"3s momentum:      >= {MIN_MOMENTUM_3S}"
    )

    print(
        f"5s momentum:      >= {MIN_MOMENTUM_5S}"
    )

    print(
        f"10s confirmation:  enabled"
    )

    print(
        f"Acceleration:     enabled"
    )

    print(
        f"Volatility filter: enabled"
    )

    print(
        f"Consistency:      >= {MIN_CONSISTENCY:.0%}"
    )

    print(
        f"Spike filter:     <= {MAX_MOMENTUM_3S}"
    )

    print()
    print(
        "COUNTER TRADES: DISABLED"
    )

    print(
        "LIVE EXECUTION: DISABLED"
    )

    print()
    print(
        f"CSV: {CSV_PATH}"
    )

    print("=" * 70)

    with sync_playwright() as p:

        context = (
            p.chromium
            .launch_persistent_context(
                user_data_dir=PROFILE_DIR,
                headless=False,
            )
        )

        page = (
            context.pages[0]
            if context.pages
            else context.new_page()
        )

        # ----------------------------------------------------
        # WebSocket
        # ----------------------------------------------------

        def websocket_handler(ws):

            def frame_handler(payload):

                result = parse_quote(
                    payload
                )

                if result is None:

                    return

                timestamp, price = result

                trader.process_quote(
                    timestamp,
                    price
                )

            ws.on(
                "framereceived",
                frame_handler
            )

        page.on(
            "websocket",
            websocket_handler
        )

        print()
        print(
            "Opening platform..."
        )

        page.goto(
            PLATFORM_URL,
            wait_until="domcontentloaded"
        )

        print(
            f"TITLE: {page.title()}"
        )

        print()
        print(
            "Listening for live quotes..."
        )

        print(
            "Press Ctrl+C to stop."
        )

        try:

            while True:

                page.wait_for_timeout(
                    100
                )

        except KeyboardInterrupt:

            print()
            print(
                "Stopping paper trader..."
            )

        finally:

            trader.summary()

            trader.file.flush()
            trader.file.close()

            context.close()

    print()
    print("=" * 70)
    print("PAPER TRADING COMPLETE")
    print("=" * 70)

    print(
        f"Dataset: {CSV_PATH}"
    )

    print("=" * 70)


if __name__ == "__main__":

    main()