import csv
import json
import time
from datetime import datetime
from pathlib import Path

from playwright.sync_api import sync_playwright


# ============================================================
# FROZEN STRATEGY
# ============================================================

PLATFORM_URL = "https://olymptrade.com/platform"
PROFILE_DIR = "./browser_profile"

PAIR = "ASIA_X"

DATA_DIR = Path("data")
DATA_DIR.mkdir(exist_ok=True)

EARLY_SIGNAL = 3.0
STRONG_THRESHOLD = 0.05

COUNTER_TIME = 5.0
TRADE_DURATION = 15.0

PAYOUT = 0.85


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

                if timestamp is None or price is None:
                    continue

                return float(timestamp), float(price)

    except Exception:
        pass

    return None


# ============================================================
# PAPER TRADER
# ============================================================

class PaperTrader:

    def __init__(self, csv_path):

        self.csv_path = csv_path

        self.file = open(
            csv_path,
            "w",
            newline="",
            encoding="utf-8"
        )

        self.writer = csv.writer(self.file)

        # ----------------------------------------------------
        # One row = one completed LEG.
        #
        # Original and counter are separate rows.
        # ----------------------------------------------------

        self.writer.writerow([
            "sequence_id",
            "leg",
            "direction",

            "entry_timestamp",
            "entry_price",

            "expiry_timestamp",
            "expiry_price",

            "result",
            "pnl",

            "counter_triggered",
        ])

        self.file.flush()

        # ----------------------------------------------------
        # Runtime
        # ----------------------------------------------------

        self.quotes = []

        self.active_sequence = None

        self.sequence_id = 0

        # ----------------------------------------------------
        # Statistics
        # ----------------------------------------------------

        self.original_wins = 0
        self.original_losses = 0

        self.counter_wins = 0
        self.counter_losses = 0

        self.sequence_wins = 0
        self.sequence_losses = 0

        self.counter_count = 0

        self.total_pnl = 0.0

        self.completed_sequences = 0

    # ========================================================
    # DIRECTION RESULT
    # ========================================================

    @staticmethod
    def evaluate(
        direction,
        entry_price,
        expiry_price
    ):

        if direction == "BUY":

            return expiry_price > entry_price

        return expiry_price < entry_price

    # ========================================================
    # CREATE LEG
    # ========================================================

    def create_leg(
        self,
        sequence_id,
        leg_name,
        direction,
        entry_timestamp,
        entry_price
    ):

        return {

            "sequence_id": sequence_id,

            "leg": leg_name,

            "direction": direction,

            "entry_timestamp": entry_timestamp,

            "entry_price": entry_price,

            "expiry_timestamp":
                entry_timestamp + TRADE_DURATION,

            "expiry_price": None,

            "result": None,

            "pnl": None,
        }

    # ========================================================
    # DETECT SIGNAL
    # ========================================================

    def detect_signal(self):

        if self.active_sequence is not None:
            return None

        if len(self.quotes) < 2:
            return None

        latest = self.quotes[-1]

        target_time = (
            latest["timestamp"]
            - EARLY_SIGNAL
        )

        reference = None

        # Find quote approximately EARLY_SIGNAL
        # seconds before latest quote.

        for quote in reversed(self.quotes):

            if quote["timestamp"] <= target_time:

                reference = quote

                break

        if reference is None:
            return None

        movement = (
            latest["price"]
            - reference["price"]
        )

        if movement >= STRONG_THRESHOLD:

            return {
                "direction": "BUY",
                "timestamp": latest["timestamp"],
                "price": latest["price"],
            }

        if movement <= -STRONG_THRESHOLD:

            return {
                "direction": "SELL",
                "timestamp": latest["timestamp"],
                "price": latest["price"],
            }

        return None

    # ========================================================
    # START SEQUENCE
    # ========================================================

    def start_sequence(self, signal):

        self.sequence_id += 1

        sequence_id = self.sequence_id

        original = self.create_leg(
            sequence_id,
            "ORIGINAL",
            signal["direction"],
            signal["timestamp"],
            signal["price"]
        )

        self.active_sequence = {

            "id": sequence_id,

            "original": original,

            "counter": None,

            "counter_trigger_checked": False,

            "counter_triggered": False,

            "sequence_closed": False,
        }

        print()
        print("=" * 70)
        print(
            f"SEQUENCE #{sequence_id} STARTED"
        )
        print("=" * 70)

        print(
            f"Original:      "
            f"{original['direction']}"
        )

        print(
            f"Entry:         "
            f"{original['entry_price']:.4f}"
        )

        print(
            f"Entry time:    "
            f"{original['entry_timestamp']:.3f}"
        )

        print(
            f"Expiry:        "
            f"{original['expiry_timestamp']:.3f}"
        )

    # ========================================================
    # CHECK COUNTER
    # ========================================================

    def check_counter(
        self,
        timestamp,
        price
    ):

        seq = self.active_sequence

        if seq is None:
            return

        if seq["counter_trigger_checked"]:
            return

        original = seq["original"]

        counter_time = (
            original["entry_timestamp"]
            + COUNTER_TIME
        )

        if timestamp < counter_time:
            return

        seq["counter_trigger_checked"] = True

        # ----------------------------------------------------
        # Determine whether original position is adverse
        # at exactly the counter observation.
        # ----------------------------------------------------

        original_direction = (
            original["direction"]
        )

        if original_direction == "BUY":

            adverse = (
                price < original["entry_price"]
            )

        else:

            adverse = (
                price > original["entry_price"]
            )

        if not adverse:

            print(
                f"[COUNTER CHECK] "
                f"No counter | "
                f"price={price:.4f}"
            )

            return

        # ----------------------------------------------------
        # Counter triggered
        # ----------------------------------------------------

        if original_direction == "BUY":
            counter_direction = "SELL"
        else:
            counter_direction = "BUY"

        counter = self.create_leg(
            seq["id"],
            "COUNTER",
            counter_direction,
            timestamp,
            price
        )

        seq["counter"] = counter
        seq["counter_triggered"] = True

        self.counter_count += 1

        print()
        print(
            f"[COUNTER #{seq['id']}] "
            f"{original_direction} -> "
            f"{counter_direction}"
        )

        print(
            f"Counter entry: "
            f"{price:.4f}"
        )

        print(
            f"Counter expiry: "
            f"{counter['expiry_timestamp']:.3f}"
        )

    # ========================================================
    # FINALIZE LEG
    # ========================================================

    def finalize_leg(
        self,
        leg,
        expiry_price
    ):

        leg["expiry_price"] = expiry_price

        won = self.evaluate(
            leg["direction"],
            leg["entry_price"],
            expiry_price
        )

        if won:

            leg["result"] = "WIN"
            leg["pnl"] = PAYOUT

        else:

            leg["result"] = "LOSS"
            leg["pnl"] = -1.0

        # ----------------------------------------------------
        # IMPORTANT:
        #
        # The result is only determined HERE,
        # after the actual 15-second expiry.
        # ----------------------------------------------------

        self.writer.writerow([

            leg["sequence_id"],

            leg["leg"],

            leg["direction"],

            f"{leg['entry_timestamp']:.3f}",

            f"{leg['entry_price']:.4f}",

            f"{leg['expiry_timestamp']:.3f}",

            f"{leg['expiry_price']:.4f}",

            leg["result"],

            f"{leg['pnl']:.2f}",

            (
                self.active_sequence[
                    "counter_triggered"
                ]
            ),
        ])

        self.file.flush()

        return leg

    # ========================================================
    # UPDATE ACTIVE SEQUENCE
    # ========================================================

    def update_sequence(
        self,
        timestamp,
        price
    ):

        seq = self.active_sequence

        if seq is None:
            return

        original = seq["original"]
        counter = seq["counter"]

        # ----------------------------------------------------
        # Counter check
        # ----------------------------------------------------

        self.check_counter(
            timestamp,
            price
        )

        # Refresh counter after check.
        counter = seq["counter"]

        # ----------------------------------------------------
        # Original expiry
        #
        # EXACTLY 15 seconds after original entry.
        # ----------------------------------------------------

        if (
            original["result"] is None
            and timestamp >=
                original["expiry_timestamp"]
        ):

            self.finalize_leg(
                original,
                price
            )

            if original["result"] == "WIN":
                self.original_wins += 1
            else:
                self.original_losses += 1

            print()
            print(
                f"[ORIGINAL RESULT #{seq['id']}] "
                f"{original['result']} "
                f"{original['pnl']:+.2f}"
            )

        # ----------------------------------------------------
        # Counter expiry
        #
        # EXACTLY 15 seconds after counter entry.
        # ----------------------------------------------------

        if (
            counter is not None
            and counter["result"] is None
            and timestamp >=
                counter["expiry_timestamp"]
        ):

            self.finalize_leg(
                counter,
                price
            )

            if counter["result"] == "WIN":
                self.counter_wins += 1
            else:
                self.counter_losses += 1

            print()
            print(
                f"[COUNTER RESULT #{seq['id']}] "
                f"{counter['result']} "
                f"{counter['pnl']:+.2f}"
            )

        # ----------------------------------------------------
        # Sequence completion
        #
        # If no counter:
        #   original result is enough.
        #
        # If counter:
        #   wait for BOTH results.
        # ----------------------------------------------------

        if counter is None:

            if original["result"] is not None:

                self.close_sequence()

        else:

            if (
                original["result"] is not None
                and counter["result"] is not None
            ):

                self.close_sequence()

    # ========================================================
    # CLOSE SEQUENCE
    # ========================================================

    def close_sequence(self):

        seq = self.active_sequence

        if seq is None:
            return

        original = seq["original"]
        counter = seq["counter"]

        # ----------------------------------------------------
        # Combined P/L
        # ----------------------------------------------------

        sequence_pnl = original["pnl"]

        if counter is not None:
            sequence_pnl += counter["pnl"]

        # ----------------------------------------------------
        # Sequence result
        #
        # PROFITABLE only if combined P/L > 0.
        # ----------------------------------------------------

        if sequence_pnl > 0:

            sequence_result = "PROFIT"

            self.sequence_wins += 1

        else:

            sequence_result = "LOSS"

            self.sequence_losses += 1

        self.total_pnl += sequence_pnl

        self.completed_sequences += 1

        print()
        print("=" * 70)

        print(
            f"SEQUENCE #{seq['id']} COMPLETE"
        )

        print(
            f"Original: "
            f"{original['result']} "
            f"{original['pnl']:+.2f}"
        )

        if counter is not None:

            print(
                f"Counter:  "
                f"{counter['result']} "
                f"{counter['pnl']:+.2f}"
            )

        else:

            print(
                "Counter:  NONE"
            )

        print(
            f"Sequence: "
            f"{sequence_result}"
        )

        print(
            f"Sequence P/L: "
            f"{sequence_pnl:+.2f}"
        )

        print(
            f"Total P/L: "
            f"{self.total_pnl:+.2f}"
        )

        print("=" * 70)

        # ----------------------------------------------------
        # CRITICAL NON-OVERLAP RULE
        #
        # No new primary signal can occur until the entire
        # sequence is finished.
        # ----------------------------------------------------

        self.active_sequence = None

    # ========================================================
    # SUMMARY
    # ========================================================

    def summary(self):

        original_total = (
            self.original_wins
            + self.original_losses
        )

        counter_total = (
            self.counter_wins
            + self.counter_losses
        )

        sequence_total = (
            self.sequence_wins
            + self.sequence_losses
        )

        original_wr = (
            self.original_wins
            / original_total
            if original_total
            else 0
        )

        counter_wr = (
            self.counter_wins
            / counter_total
            if counter_total
            else 0
        )

        sequence_wr = (
            self.sequence_wins
            / sequence_total
            if sequence_total
            else 0
        )

        print()
        print("=" * 70)
        print("STRICT PAPER TRADING SUMMARY")
        print("=" * 70)

        print()
        print("ORIGINAL LEGS")
        print(
            f"Trades:        {original_total}"
        )
        print(
            f"Wins:          {self.original_wins}"
        )
        print(
            f"Losses:        {self.original_losses}"
        )
        print(
            f"Win rate:      {original_wr:.2%}"
        )

        print()
        print("COUNTER LEGS")
        print(
            f"Counter trades: {counter_total}"
        )
        print(
            f"Wins:           {self.counter_wins}"
        )
        print(
            f"Losses:         {self.counter_losses}"
        )
        print(
            f"Win rate:       {counter_wr:.2%}"
        )

        print()
        print("SEQUENCES")
        print(
            f"Completed:      {sequence_total}"
        )
        print(
            f"Profitable:     {self.sequence_wins}"
        )
        print(
            f"Losses:         {self.sequence_losses}"
        )
        print(
            f"Profit rate:    {sequence_wr:.2%}"
        )

        print()
        print(
            f"Counter rate:   "
            f"{self.counter_count / original_total:.2%}"
            if original_total
            else "Counter rate:   0.00%"
        )

        print(
            f"Final P/L:      "
            f"{self.total_pnl:+.2f}"
        )

        print()
        print(
            "Break-even win rate: 54.05%"
        )

        print("=" * 70)


# ============================================================
# MAIN
# ============================================================

def main():

    session_time = datetime.now().strftime(
        "%Y%m%d_%H%M%S"
    )

    csv_path = (
        DATA_DIR
        / f"paper_trades_{PAIR}_{session_time}.csv"
    )

    trader = PaperTrader(
        csv_path
    )

    print()
    print("=" * 70)
    print("STRICT PAPER TRADER")
    print("=" * 70)

    print(
        f"Pair:             {PAIR}"
    )

    print(
        f"Early signal:     {EARLY_SIGNAL}s"
    )

    print(
        f"Threshold:        {STRONG_THRESHOLD}"
    )

    print(
        f"Counter time:     {COUNTER_TIME}s"
    )

    print(
        f"Trade duration:   {TRADE_DURATION}s"
    )

    print(
        f"Payout:           {PAYOUT:.0%}"
    )

    print()
    print(
        "MODE: PAPER ONLY"
    )

    print(
        "LIVE BUTTONS: DISABLED"
    )

    print()
    print(
        f"CSV: {csv_path}"
    )

    print("=" * 70)

    with sync_playwright() as p:

        context = p.chromium.launch_persistent_context(
            user_data_dir=PROFILE_DIR,
            headless=False,
        )

        page = (
            context.pages[0]
            if context.pages
            else context.new_page()
        )

        # ----------------------------------------------------
        # WEBSOCKET LISTENER
        # ----------------------------------------------------

        def websocket_handler(ws):

            def frame_handler(payload):

                result = parse_quote(
                    payload
                )

                if result is None:
                    return

                timestamp, price = result

                # ------------------------------------------------
                # Add quote
                # ------------------------------------------------

                trader.quotes.append({

                    "timestamp": timestamp,

                    "price": price,

                })

                # ------------------------------------------------
                # ACTIVE SEQUENCE
                #
                # We ONLY update it.
                # No new signal.
                # ------------------------------------------------

                if trader.active_sequence:

                    trader.update_sequence(
                        timestamp,
                        price
                    )

                    return

                # ------------------------------------------------
                # NO ACTIVE SEQUENCE
                #
                # Keep recent history for 3-second signal.
                # ------------------------------------------------

                cutoff = (
                    timestamp
                    - EARLY_SIGNAL
                    - 2.0
                )

                trader.quotes = [
                    q
                    for q in trader.quotes
                    if q["timestamp"] >= cutoff
                ]

                # ------------------------------------------------
                # Detect new signal
                # ------------------------------------------------

                signal = (
                    trader.detect_signal()
                )

                if signal is None:
                    return

                trader.start_sequence(
                    signal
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

        print()
        print(
            f"TITLE: {page.title()}"
        )

        print()
        print(
            "Listening for quotes..."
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
                "Stopping..."
            )

        finally:

            trader.summary()

            trader.file.flush()
            trader.file.close()

            context.close()

    print()
    print("=" * 70)
    print("COLLECTION COMPLETE")
    print("=" * 70)

    print(
        f"Saved: {csv_path}"
    )

    print("=" * 70)


if __name__ == "__main__":
    main()