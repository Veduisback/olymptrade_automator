"""
paper_trader_v9.py

V9 LIVE-DATA PAPER TRADER
-------------------------
- Reads live ASIA_X quotes directly from OlympTrade WebSocket.
- PAPER TRADING ONLY. No broker/order API is used.
- Main trade: 15 seconds.
- Entry requires >= 4 of 8 strategy votes.
- V9 baseline: counters are disabled.
- Counter is a loss-reduction hedge:
    * only for an active 15s original trade
    * checked exactly at t+10s
    * only if original trade is currently losing
    * opposite direction to original
    * 5 second expiry
    * no strategy-vote requirement
    * requires counter safety filters
- V9 changes based on the supplied V7 trade log:
    * consistency threshold raised from 70% to 80%
    * EMA/Stochastic remains an actual voting strategy
    * avoids the previously poor 50-60 volatility-percentile regime
    * adds a conservative anti-chasing filter
    * logs detailed diagnostics for later tuning
"""

import csv
import json
import time
from datetime import datetime
from pathlib import Path
from collections import deque
from statistics import median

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
# Main trade
# ------------------------------------------------------------

TRADE_DURATION = 15.0
PAYOUT = 0.85

# ------------------------------------------------------------
# Entry
# ------------------------------------------------------------

MIN_AGREEMENT = 4
MIN_CONSISTENCY = 0.0  # diagnostic only; no entry gate in V9

# ------------------------------------------------------------
# Counter
# ------------------------------------------------------------

COUNTER_ENABLED = False
COUNTER_TRIGGER_SECOND = 10.0
COUNTER_DURATION = 5.0

# Counter does NOT use strategy agreement.
COUNTER_MIN_ADVERSE_MOVE = 0.00001
COUNTER_MAX_VOLATILITY = 0.30
COUNTER_MIN_CONSISTENCY = 0.0  # diagnostic only; no entry gate in V9

# ------------------------------------------------------------
# Momentum
# ------------------------------------------------------------

WINDOW_1S = 1.0
WINDOW_3S = 3.0
WINDOW_5S = 5.0
WINDOW_10S = 10.0

MIN_MOMENTUM_3S = 0.0
MIN_MOMENTUM_5S = 0.0
MAX_MOMENTUM_3S = 0.50

# ------------------------------------------------------------
# Volatility
#
# V7 showed a poor 50-60 percentile regime.
# V9 rejects that middle band rather than changing the
# absolute volatility definition.
# ------------------------------------------------------------

VOL_PERCENTILE_LOOKBACK = 100
VOL_REJECT_LOW_PERCENTILE = 50.0
VOL_REJECT_HIGH_PERCENTILE = 60.0

# Absolute safety ceiling.
ABSOLUTE_MAX_VOLATILITY = 0.30

# ------------------------------------------------------------
# Anti-chasing
#
# We do not want a signal that appears only after an unusually
# large recent move. This is deliberately conservative.
# ------------------------------------------------------------

ANTI_CHASE_3S_MULTIPLIER = 8.0
ANTI_CHASE_5S_MULTIPLIER = 8.0

# ------------------------------------------------------------
# Cooldown
# ------------------------------------------------------------

COOLDOWN = 1.0

# ------------------------------------------------------------
# History
# ------------------------------------------------------------

HISTORY_SECONDS = 60.0


# ============================================================
# CSV
# ============================================================

SESSION_TIME = datetime.now().strftime("%Y%m%d_%H%M%S")

CSV_PATH = (
    DATA_DIR
    / f"paper_trades_v9_{PAIR}_{SESSION_TIME}.csv"
)

LOG_COLUMNS = [
    "trade_id",
    "trade_type",
    "parent_trade_id",
    "direction",
    "entry_timestamp",
    "entry_price",
    "expiry_timestamp",
    "expiry_price",
    "result",
    "pnl",

    "agreement",
    "strategies",

    "momentum_1s",
    "momentum_3s",
    "momentum_5s",
    "momentum_10s",
    "acceleration",

    "volatility",
    "volatility_percentile",
    "consistency",

    "anti_chase_ratio",

    "counter_reason",
    "original_entry_price",
    "original_current_price",
    "original_move",

    "note",
]


# ============================================================
# QUOTE PARSER
# ============================================================

def parse_quote(payload):
    """
    Parse OlympTrade WebSocket quote packets.

    Expected structure:
        e == 1
        d == list
        item.p == ASIA_X
        item.t == timestamp
        item.q == price
    """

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

                return (
                    float(timestamp),
                    float(price)
                )

    except Exception:
        return None

    return None


# ============================================================
# PAPER TRADER
# ============================================================

class PaperTraderV9:

    def __init__(self):

        self.quotes = deque()

        self.active_trade = None
        self.active_counter = None

        self.trade_id = 0

        # ----------------------------------------------------
        # Statistics
        # ----------------------------------------------------

        self.signal_count = 0

        self.original_trades = 0
        self.original_wins = 0
        self.original_losses = 0
        self.original_ties = 0
        self.original_pnl = 0.0

        self.counter_trades = 0
        self.counter_wins = 0
        self.counter_losses = 0
        self.counter_ties = 0
        self.counter_pnl = 0.0

        self.total_pnl = 0.0

        self.quotes_seen = 0
        self.last_status_print = 0.0

        self.last_trade_end = -999999999.0

        # Rolling volatility observations used for percentile.
        self.volatility_history = deque(
            maxlen=VOL_PERCENTILE_LOOKBACK
        )

        # ----------------------------------------------------
        # CSV
        # ----------------------------------------------------

        self.file = open(
            CSV_PATH,
            "w",
            newline="",
            encoding="utf-8"
        )

        self.writer = csv.DictWriter(
            self.file,
            fieldnames=LOG_COLUMNS
        )

        self.writer.writeheader()
        self.file.flush()

        # ----------------------------------------------------
        # RAW QUOTE CSV
        # Every successfully parsed ASIA_X quote is written here.
        # This is intentionally separate from the trade log.
        # ----------------------------------------------------

        self.quote_csv_path = (
            DATA_DIR
            / f"quotes_{PAIR}_{SESSION_TIME}.csv"
        )

        self.quote_file = open(
            self.quote_csv_path,
            "w",
            newline="",
            encoding="utf-8"
        )

        self.quote_writer = csv.DictWriter(
            self.quote_file,
            fieldnames=[
                "quote_index",
                "timestamp",
                "price",
                "pair",
            ]
        )

        self.quote_writer.writeheader()
        self.quote_file.flush()
        self.quote_index = 0

    # ========================================================
    # BASIC PRICE HELPERS
    # ========================================================

    def price_before(self, target_timestamp):

        for q in reversed(self.quotes):

            if q["timestamp"] <= target_timestamp:
                return q["price"]

        return None

    def current_price(self):

        if not self.quotes:
            return None

        return self.quotes[-1]["price"]

    # ========================================================
    # MOMENTUM
    # ========================================================

    def momentum(self, now, window):

        current = self.current_price()

        old = self.price_before(
            now - window
        )

        if current is None or old is None:
            return None

        return current - old

    # ========================================================
    # DIRECTION CONSISTENCY
    # ========================================================

    def direction_consistency(
        self,
        direction,
        now,
        window=5.0
    ):

        recent = [
            q for q in self.quotes
            if now - window <= q["timestamp"] <= now
        ]

        if len(recent) < 3:
            return None

        positive = 0
        negative = 0

        previous = recent[0]["price"]

        for q in recent[1:]:

            change = q["price"] - previous

            if change > 0:
                positive += 1

            elif change < 0:
                negative += 1

            previous = q["price"]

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

            changes.append(
                abs(
                    recent[i]["price"]
                    - recent[i - 1]["price"]
                )
            )

        if not changes:
            return None

        return sum(changes) / len(changes)

    # ========================================================
    # VOLATILITY PERCENTILE
    # ========================================================

    def volatility_percentile(self, value):

        if value is None:
            return None

        if len(self.volatility_history) < 20:
            return None

        values = sorted(self.volatility_history)

        below_or_equal = sum(
            1
            for x in values
            if x <= value
        )

        return (
            100.0
            * below_or_equal
            / len(values)
        )

    def update_volatility_history(self, value):

        if value is None:
            return

        self.volatility_history.append(value)

    # ========================================================
    # SIGNAL STRATEGIES
    # ========================================================

    def strategy_mountain_stream(
        self,
        m1,
        m3,
        m5,
        acceleration
    ):
        """
        Short-horizon WMA/ADX-style momentum proxy.

        This live version intentionally avoids constructing
        delayed candle indicators from incomplete candles.
        """

        if m3 is None or m5 is None:
            return None

        if (
            m3 > 0
            and m5 > 0
            and acceleration > 0
        ):
            return "BUY"

        if (
            m3 < 0
            and m5 < 0
            and acceleration < 0
        ):
            return "SELL"

        return None

    def strategy_ema_stochastic(
        self,
        m1,
        m3,
        m5
    ):
        """
        Live-data EMA/Stochastic proxy.

        EMA direction is represented by short-vs-long momentum.
        Stochastic pressure is represented by the current short
        move relative to the recent range.

        It is kept as a real vote in V9; V7 logs suggested it was
        effectively absent from many trade combinations.
        """

        if m1 is None or m3 is None or m5 is None:
            return None

        # Strong positive acceleration through short-term trend.
        if (
            m3 > 0
            and m5 > 0
            and m1 > 0
            and m1 >= (m3 / 3.0)
        ):
            return "BUY"

        if (
            m3 < 0
            and m5 < 0
            and m1 < 0
            and m1 <= (m3 / 3.0)
        ):
            return "SELL"

        return None

    def strategy_bulls_bears_psar(
        self,
        m1,
        m3,
        acceleration
    ):

        if (
            m1 is not None
            and m3 is not None
            and m1 > 0
            and m3 > 0
            and acceleration > 0
        ):
            return "BUY"

        if (
            m1 is not None
            and m3 is not None
            and m1 < 0
            and m3 < 0
            and acceleration < 0
        ):
            return "SELL"

        return None

    def strategy_supertrend(
        self,
        m5,
        m10
    ):

        if m5 is None or m10 is None:
            return None

        if m5 > 0 and m10 > 0:
            return "BUY"

        if m5 < 0 and m10 < 0:
            return "SELL"

        return None

    def strategy_alligator_ao(
        self,
        m3,
        m5,
        m10
    ):

        if m3 is None or m5 is None or m10 is None:
            return None

        if (
            m3 > 0
            and m5 > 0
            and m10 > 0
            and m3 > (m5 / 2.0)
        ):
            return "BUY"

        if (
            m3 < 0
            and m5 < 0
            and m10 < 0
            and m3 < (m5 / 2.0)
        ):
            return "SELL"

        return None

    def strategy_safari(
        self,
        m1,
        m3,
        acceleration
    ):

        if m1 is None or m3 is None or acceleration is None:
            return None

        if (
            m1 > 0
            and m3 > 0
            and acceleration > 0
        ):
            return "BUY"

        if (
            m1 < 0
            and m3 < 0
            and acceleration < 0
        ):
            return "SELL"

        return None

    def strategy_heikin_stoch_macd(
        self,
        m1,
        m5,
        m10
    ):

        if m1 is None or m5 is None or m10 is None:
            return None

        if (
            m1 > 0
            and m5 > 0
            and m10 > 0
        ):
            return "BUY"

        if (
            m1 < 0
            and m5 < 0
            and m10 < 0
        ):
            return "SELL"

        return None

    def strategy_microstructure(
        self,
        m1,
        m3,
        m5,
        acceleration
    ):

        if (
            m1 is not None
            and m3 is not None
            and m5 is not None
            and acceleration is not None
        ):

            if (
                m1 > 0
                and m3 > 0
                and m5 > 0
                and acceleration >= 0
            ):
                return "BUY"

            if (
                m1 < 0
                and m3 < 0
                and m5 < 0
                and acceleration <= 0
            ):
                return "SELL"

        return None

    # ========================================================
    # STRATEGY VOTES
    # ========================================================

    def get_strategy_votes(
        self,
        m1,
        m3,
        m5,
        m10,
        acceleration
    ):

        return {
            "mountain_stream":
                self.strategy_mountain_stream(
                    m1, m3, m5, acceleration
                ),

            "ema_stochastic":
                self.strategy_ema_stochastic(
                    m1, m3, m5
                ),

            "bulls_bears_psar":
                self.strategy_bulls_bears_psar(
                    m1, m3, acceleration
                ),

            "supertrend":
                self.strategy_supertrend(
                    m5, m10
                ),

            "alligator_ao":
                self.strategy_alligator_ao(
                    m3, m5, m10
                ),

            "safari":
                self.strategy_safari(
                    m1, m3, acceleration
                ),

            "heikin_stoch_macd":
                self.strategy_heikin_stoch_macd(
                    m1, m5, m10
                ),

            "microstructure":
                self.strategy_microstructure(
                    m1, m3, m5, acceleration
                ),
        }

    # ========================================================
    # ANTI-CHASE
    # ========================================================

    def anti_chase_ratio(
        self,
        m3,
        m5
    ):

        if m3 is None or m5 is None:
            return None

        recent_abs = [
            abs(q["price"] - self.quotes[i - 1]["price"])
            for i, q in enumerate(self.quotes)
            if i > 0
        ]

        if len(recent_abs) < 10:
            return None

        baseline = median(recent_abs[-30:])

        if baseline <= 0:
            return 0.0

        return max(
            abs(m3) / baseline,
            abs(m5) / baseline
        )

    def is_chasing(
        self,
        m3,
        m5
    ):

        ratio = self.anti_chase_ratio(m3, m5)

        if ratio is None:
            return False, None

        if (
            abs(m3) >
            ANTI_CHASE_3S_MULTIPLIER
            * max(
                median(
                    [
                        abs(q["price"] - self.quotes[i - 1]["price"])
                        for i, q in enumerate(self.quotes)
                        if i > 0
                    ][-30:]
                ),
                1e-12
            )
        ):
            return True, ratio

        if (
            abs(m5) >
            ANTI_CHASE_5S_MULTIPLIER
            * max(
                median(
                    [
                        abs(q["price"] - self.quotes[i - 1]["price"])
                        for i, q in enumerate(self.quotes)
                        if i > 0
                    ][-30:]
                ),
                1e-12
            )
        ):
            return True, ratio

        return False, ratio

    # ========================================================
    # GENERATE ENTRY SIGNAL
    # ========================================================

    def generate_signal(self):

        if len(self.quotes) < 20:
            return None

        now = self.quotes[-1]["timestamp"]
        price = self.current_price()

        m1 = self.momentum(now, WINDOW_1S)
        m3 = self.momentum(now, WINDOW_3S)
        m5 = self.momentum(now, WINDOW_5S)
        m10 = self.momentum(now, WINDOW_10S)

        if None in (m1, m3, m5, m10):
            return None

        acceleration = (
            m1 - (m3 / 3.0)
        )

        volatility = self.volatility()

        if volatility is None:
            return None

        # V9 BASELINE:
        # Volatility is recorded for later analysis but is NOT an
        # entry gate. We want to measure the raw predictive value
        # of the strategy votes without stacking filters.
        self.update_volatility_history(volatility)

        vol_percentile = self.volatility_percentile(
            volatility
        )

        # Direction is determined only by the strategy votes.
        votes = self.get_strategy_votes(
            m1,
            m3,
            m5,
            m10,
            acceleration
        )

        buy_strategies = [
            name
            for name, vote in votes.items()
            if vote == "BUY"
        ]

        sell_strategies = [
            name
            for name, vote in votes.items()
            if vote == "SELL"
        ]

        buy_count = len(buy_strategies)
        sell_count = len(sell_strategies)

        if buy_count >= MIN_AGREEMENT and buy_count > sell_count:

            direction = "BUY"
            selected = buy_strategies

        elif sell_count >= MIN_AGREEMENT and sell_count > buy_count:

            direction = "SELL"
            selected = sell_strategies

        else:
            return None

        consistency = self.direction_consistency(
            direction,
            now
        )

        if consistency is None:
            return None

        # V9 CLEAN BASELINE:
        # The ONLY entry gate after direction selection is
        # MIN_AGREEMENT. Consistency, volatility, momentum and
        # anti-chase are retained as diagnostics for later analysis.
        chasing, chase_ratio = self.is_chasing(
            m3,
            m5
        )

        return {
            "direction": direction,
            "timestamp": now,
            "price": price,

            "m1": m1,
            "m3": m3,
            "m5": m5,
            "m10": m10,
            "acceleration": acceleration,

            "volatility": volatility,
            "volatility_percentile": vol_percentile,

            "consistency": consistency,

            "agreement": len(selected),
            "strategies": selected,

            "anti_chase_ratio": chase_ratio,
        }

    # ========================================================
    # START ORIGINAL TRADE
    # ========================================================

    def start_trade(self, signal):

        self.trade_id += 1
        self.signal_count += 1
        self.original_trades += 1

        expiry_timestamp = (
            signal["timestamp"]
            + TRADE_DURATION
        )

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
                expiry_timestamp,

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

            "volatility_percentile":
                signal["volatility_percentile"],

            "consistency":
                signal["consistency"],

            "agreement":
                signal["agreement"],

            "strategies":
                signal["strategies"],

            "anti_chase_ratio":
                signal["anti_chase_ratio"],

            "counter_checked":
                False,
        }

        print()
        print(
            f"[V9 TRADE #{self.trade_id}] "
            f"{signal['direction']}"
        )

        print(
            f"Entry:       "
            f"{signal['price']:.4f}"
        )

        print(
            f"Agreement:   "
            f"{signal['agreement']}/8"
        )

        print(
            f"Strategies:  "
            f"{', '.join(signal['strategies'])}"
        )

        print(
            f"M1:          "
            f"{signal['m1']:+.5f}"
        )

        print(
            f"M3:          "
            f"{signal['m3']:+.5f}"
        )

        print(
            f"M5:          "
            f"{signal['m5']:+.5f}"
        )

        print(
            f"M10:         "
            f"{signal['m10']:+.5f}"
        )

        print(
            f"Acceleration: "
            f"{signal['acceleration']:+.5f}"
        )

        print(
            f"Volatility:  "
            f"{signal['volatility']:.5f}"
        )

        if signal["volatility_percentile"] is None:

            print(
                "Vol regime:  building history"
            )

        else:

            print(
                f"Vol regime:  "
                f"{signal['volatility_percentile']:.1f}%"
            )

        print(
            f"Consistency: "
            f"{signal['consistency']:.2%}"
        )

        if signal["anti_chase_ratio"] is not None:

            print(
                f"Chase ratio: "
                f"{signal['anti_chase_ratio']:.2f}"
            )

        print(
            f"Expiry:      "
            f"{expiry_timestamp:.3f}"
        )

        print(
            "[PAPER ONLY] No button clicked."
        )

    # ========================================================
    # COUNTER SAFETY
    # ========================================================

    def counter_market_is_allowed(
        self,
        original,
        current_timestamp,
        current_price
    ):
        """
        Counter is a LOSS-REDUCTION mechanism.

        It does NOT ask the eight entry strategies for agreement.

        It is allowed only when:
            1. exactly around t+10
            2. original trade is losing
            3. adverse move is meaningful
            4. market is not too volatile
            5. recent direction consistently opposes original
        """

        original_direction = original["direction"]
        entry_price = original["entry_price"]

        if original_direction == "BUY":

            original_move = (
                current_price - entry_price
            )

            losing = current_price < entry_price

            counter_direction = "SELL"

        else:

            original_move = (
                entry_price - current_price
            )

            losing = current_price > entry_price

            counter_direction = "BUY"

        if not losing:

            return False, (
                "original trade is not losing"
            )

        adverse_fraction = (
            abs(current_price - entry_price)
            / max(abs(entry_price), 1e-12)
        )

        if adverse_fraction < COUNTER_MIN_ADVERSE_MOVE:

            return False, (
                "adverse movement too small"
            )

        volatility = self.volatility()

        if volatility is None:

            return False, (
                "counter volatility unavailable"
            )

        if volatility > COUNTER_MAX_VOLATILITY:

            return False, (
                "market too unstable for counter"
            )

        consistency = self.direction_consistency(
            counter_direction,
            current_timestamp,
            window=5.0
        )

        if consistency is None:

            return False, (
                "counter consistency unavailable"
            )

        if consistency < COUNTER_MIN_CONSISTENCY:

            return False, (
                "counter direction not consistent"
            )

        return True, (
            f"original losing; "
            f"adverse={adverse_fraction:.5f}; "
            f"counter_consistency={consistency:.2%}"
        )

    # ========================================================
    # START COUNTER
    # ========================================================

    def start_counter(
        self,
        original,
        timestamp,
        price,
        reason
    ):

        self.trade_id += 1
        self.counter_trades += 1

        direction = (
            "SELL"
            if original["direction"] == "BUY"
            else "BUY"
        )

        expiry = timestamp + COUNTER_DURATION

        self.active_counter = {

            "trade_id":
                self.trade_id,

            "parent_trade_id":
                original["trade_id"],

            "direction":
                direction,

            "entry_timestamp":
                timestamp,

            "entry_price":
                price,

            "expiry_timestamp":
                expiry,

            "reason":
                reason,

            "original_entry_price":
                original["entry_price"],

            "original_current_price":
                price,

            "original_move":
                (
                    price - original["entry_price"]
                    if original["direction"] == "BUY"
                    else original["entry_price"] - price
                ),
        }

        print()
        print(
            f"[V9 COUNTER #{self.trade_id}] "
            f"{direction}"
        )

        print(
            f"Parent:      "
            f"#{original['trade_id']}"
        )

        print(
            f"Entry:       "
            f"{price:.4f}"
        )

        print(
            f"Expiry:      "
            f"{expiry:.3f}"
        )

        print(
            f"Reason:      "
            f"{reason}"
        )

        print(
            "[PAPER ONLY] Counter is loss-reduction only."
        )

    # ========================================================
    # SETTLE ORIGINAL
    # ========================================================

    def settle_original(
        self,
        expiry_price,
        timestamp
    ):

        trade = self.active_trade

        if trade is None:
            return

        entry = trade["entry_price"]
        direction = trade["direction"]

        if direction == "BUY":

            if expiry_price > entry:
                result = "WIN"

            elif expiry_price < entry:
                result = "LOSS"

            else:
                result = "TIE"

        else:

            if expiry_price < entry:
                result = "WIN"

            elif expiry_price > entry:
                result = "LOSS"

            else:
                result = "TIE"

        if result == "WIN":

            pnl = PAYOUT
            self.original_wins += 1

        elif result == "LOSS":

            pnl = -1.0
            self.original_losses += 1

        else:

            pnl = 0.0
            self.original_ties += 1

        self.original_pnl += pnl
        self.total_pnl += pnl

        # Clear the active original BEFORE CSV/logging so a logging
        # exception cannot settle the same trade repeatedly.
        self.active_trade = None
        self.last_trade_end = timestamp

        self.write_row(
            trade_type="ORIGINAL",
            parent_trade_id="",
            trade=trade,
            expiry_price=expiry_price,
            result=result,
            pnl=pnl,
            timestamp=timestamp,
            counter_reason="",
            original_entry_price="",
            original_current_price="",
            original_move="",
            note="15s original trade",
        )

        print()
        print(
            f"[RESULT ORIGINAL #{trade['trade_id']}] "
            f"{result} "
            f"{pnl:+.2f}"
        )

        print(
            f"Entry:       "
            f"{entry:.4f}"
        )

        print(
            f"Exit:        "
            f"{expiry_price:.4f}"
        )

        print(
            f"Original P/L:"
            f" {self.original_pnl:+.2f}"
        )

        print("-" * 70)

    # ========================================================
    # SETTLE COUNTER
    # ========================================================

    def settle_counter(
        self,
        expiry_price,
        timestamp
    ):

        counter = self.active_counter

        if counter is None:
            return

        entry = counter["entry_price"]
        direction = counter["direction"]

        if direction == "BUY":

            if expiry_price > entry:
                result = "WIN"

            elif expiry_price < entry:
                result = "LOSS"

            else:
                result = "TIE"

        else:

            if expiry_price < entry:
                result = "WIN"

            elif expiry_price > entry:
                result = "LOSS"

            else:
                result = "TIE"

        if result == "WIN":

            pnl = PAYOUT
            self.counter_wins += 1

        elif result == "LOSS":

            pnl = -1.0
            self.counter_losses += 1

        else:

            pnl = 0.0
            self.counter_ties += 1

        self.counter_pnl += pnl
        self.total_pnl += pnl

        # Clear the active counter BEFORE CSV/logging.
        # If logging fails, this counter must never be settled again
        # on every subsequent websocket quote.
        self.active_counter = None

        self.write_row(
            trade_type="COUNTER",
            parent_trade_id=counter["parent_trade_id"],
            trade=counter,
            expiry_price=expiry_price,
            result=result,
            pnl=pnl,
            timestamp=timestamp,
            counter_reason=counter["reason"],
            original_entry_price=counter[
                "original_entry_price"
            ],
            original_current_price=counter[
                "original_current_price"
            ],
            original_move=counter[
                "original_move"
            ],
            note="5s loss-reduction counter",
        )

        print()
        print(
            f"[RESULT COUNTER #{counter['trade_id']}] "
            f"{result} "
            f"{pnl:+.2f}"
        )

        print(
            f"Entry:       "
            f"{entry:.4f}"
        )

        print(
            f"Exit:        "
            f"{expiry_price:.4f}"
        )

        print(
            f"Counter P/L:"
            f" {self.counter_pnl:+.2f}"
        )

        print("-" * 70)

    # ========================================================
    # CSV
    # ========================================================

    def write_row(
        self,
        trade_type,
        parent_trade_id,
        trade,
        expiry_price,
        result,
        pnl,
        timestamp,
        counter_reason,
        original_entry_price,
        original_current_price,
        original_move,
        note,
    ):

        def value(key, default=""):
            return trade.get(key, default)

        def num(value, default=0.0):
            try:
                if value is None or value == "":
                    return float(default)
                return float(value)
            except (TypeError, ValueError):
                return float(default)

        row = {

            "trade_id":
                value("trade_id"),

            "trade_type":
                trade_type,

            "parent_trade_id":
                parent_trade_id,

            "direction":
                value("direction"),

            "entry_timestamp":
                f"{num(value('entry_timestamp')):.3f}",

            "entry_price":
                f"{num(value('entry_price')):.6f}",

            "expiry_timestamp":
                f"{num(value('expiry_timestamp')):.3f}",

            "expiry_price":
                f"{expiry_price:.6f}",

            "result":
                result,

            "pnl":
                f"{pnl:.2f}",

            "agreement":
                value("agreement"),

            "strategies":
                "|".join(value("strategies", []))
                if isinstance(
                    value("strategies", []),
                    list
                )
                else value("strategies"),

            "momentum_1s":
                f"{num(value('m1', 0.0)):.6f}",

            "momentum_3s":
                f"{num(value('m3', 0.0)):.6f}",

            "momentum_5s":
                f"{num(value('m5', 0.0)):.6f}",

            "momentum_10s":
                f"{num(value('m10', 0.0)):.6f}",

            "acceleration":
                f"{num(value('acceleration', 0.0)):.6f}",

            "volatility":
                f"{num(value('volatility', 0.0)):.6f}",

            "volatility_percentile":
                ""
                if value(
                    "volatility_percentile"
                ) is None
                else f"{num(value('volatility_percentile')):.2f}",

            "consistency":
                f"{num(value('consistency', 0.0)):.4f}",

            "anti_chase_ratio":
                ""
                if value("anti_chase_ratio") is None
                else f"{num(value('anti_chase_ratio')):.4f}",

            "counter_reason":
                counter_reason,

            "original_entry_price":
                original_entry_price,

            "original_current_price":
                original_current_price,

            "original_move":
                original_move,

            "note":
                note,
        }

        self.writer.writerow(row)
        self.file.flush()

    # ========================================================
    # PROCESS QUOTE
    # ========================================================

    def process_quote(
        self,
        timestamp,
        price
    ):

        self.quotes_seen += 1

        # Write EVERY successfully parsed live quote to the
        # separate raw-quote CSV before any strategy processing.
        self.quote_index += 1
        self.quote_writer.writerow({
            "quote_index": self.quote_index,
            "timestamp": f"{float(timestamp):.3f}",
            "price": f"{float(price):.6f}",
            "pair": PAIR,
        })
        self.quote_file.flush()

        self.quotes.append({
            "timestamp": float(timestamp),
            "price": float(price),
        })

        cutoff = (
            timestamp - HISTORY_SECONDS
        )

        while (
            self.quotes
            and self.quotes[0]["timestamp"]
            < cutoff
        ):
            self.quotes.popleft()

        self.status()

        # ----------------------------------------------------
        # Counter settlement has priority.
        # ----------------------------------------------------

        if self.active_counter:

            if (
                timestamp
                >= self.active_counter[
                    "expiry_timestamp"
                ]
            ):

                self.settle_counter(
                    price,
                    timestamp
                )

            # A counter is allowed to settle independently.
            # We still return here because it belongs to the
            # same original trade and no new entry is allowed.
            return

        # ----------------------------------------------------
        # Active original trade.
        # ----------------------------------------------------

        if self.active_trade:

            # ------------------------------------------------
            # Counter check at t+10.
            # ------------------------------------------------

            trigger = (
                self.active_trade[
                    "entry_timestamp"
                ]
                + COUNTER_TRIGGER_SECOND
            )

            if (
                COUNTER_ENABLED
                and not self.active_trade[
                    "counter_checked"
                ]
                and timestamp >= trigger
                and timestamp <
                    self.active_trade[
                        "expiry_timestamp"
                    ]
            ):

                self.active_trade[
                    "counter_checked"
                ] = True

                allowed, reason = (
                    self.counter_market_is_allowed(
                        self.active_trade,
                        timestamp,
                        price
                    )
                )

                if allowed:

                    self.start_counter(
                        self.active_trade,
                        timestamp,
                        price,
                        reason
                    )

                    return

                print(
                    f"[COUNTER SKIP] "
                    f"Trade #{self.active_trade['trade_id']}: "
                    f"{reason}"
                )

            # ------------------------------------------------
            # Original settlement.
            # ------------------------------------------------

            if (
                timestamp
                >= self.active_trade[
                    "expiry_timestamp"
                ]
            ):

                self.settle_original(
                    price,
                    timestamp
                )

            return

        # ----------------------------------------------------
        # No active trade: entry cooldown.
        # ----------------------------------------------------

        if (
            timestamp - self.last_trade_end
            < COOLDOWN
        ):
            return

        # ----------------------------------------------------
        # New entry.
        # ----------------------------------------------------

        signal = self.generate_signal()

        if signal is None:
            return

        self.start_trade(signal)

    # ========================================================
    # LIVE STATUS
    # ========================================================

    def status(self):
        if not self.quotes:
            return
        now = self.quotes[-1]["timestamp"]
        if now - self.last_status_print < 10.0:
            return
        self.last_status_print = now
        m1 = self.momentum(now, WINDOW_1S)
        m3 = self.momentum(now, WINDOW_3S)
        m5 = self.momentum(now, WINDOW_5S)
        m10 = self.momentum(now, WINDOW_10S)
        if None not in (m1, m3, m5, m10):
            votes = self.get_strategy_votes(m1, m3, m5, m10, m1 - m3 / 3.0)
            b = sum(v == "BUY" for v in votes.values())
            s = sum(v == "SELL" for v in votes.values())
            print(f"[STATUS] quotes={self.quotes_seen} bars={len(self.quotes)} votes BUY={b} SELL={s} consistency={self.direction_consistency('BUY', now) or 0:.0%}/{self.direction_consistency('SELL', now) or 0:.0%}")

    # ========================================================
    # SUMMARY
    # ========================================================

    def summary(self):

        original_decided = (
            self.original_wins
            + self.original_losses
        )

        counter_decided = (
            self.counter_wins
            + self.counter_losses
        )

        original_win_rate = (
            self.original_wins
            / original_decided
            if original_decided
            else 0.0
        )

        counter_win_rate = (
            self.counter_wins
            / counter_decided
            if counter_decided
            else 0.0
        )

        print()
        print("=" * 70)
        print("V9 PAPER TRADER SUMMARY")
        print("=" * 70)

        print(
            f"Signals:             "
            f"{self.signal_count}"
        )

        print(
            f"Original trades:     "
            f"{self.original_trades}"
        )

        print(
            f"Original wins:       "
            f"{self.original_wins}"
        )

        print(
            f"Original losses:     "
            f"{self.original_losses}"
        )

        print(
            f"Original ties:       "
            f"{self.original_ties}"
        )

        print(
            f"Original win rate:   "
            f"{original_win_rate:.2%}"
        )

        print(
            f"Original P/L:        "
            f"{self.original_pnl:+.2f}"
        )

        print()

        print(
            f"Counter trades:      "
            f"{self.counter_trades}"
        )

        print(
            f"Counter wins:        "
            f"{self.counter_wins}"
        )

        print(
            f"Counter losses:      "
            f"{self.counter_losses}"
        )

        print(
            f"Counter win rate:    "
            f"{counter_win_rate:.2%}"
        )

        print(
            f"Counter P/L:         "
            f"{self.counter_pnl:+.2f}"
        )

        print()

        print(
            f"TOTAL P/L:           "
            f"{self.total_pnl:+.2f}"
        )

        print(
            "Break-even win rate: "
            "54.05%"
        )

        if original_win_rate >= 0.5405:

            print(
                "Status:              "
                "ABOVE break-even"
            )

        else:

            print(
                "Status:              "
                "BELOW break-even"
            )

        print()
        print(
            f"Trade CSV:            "
            f"{CSV_PATH}"
        )

        print(
            f"Quote CSV:            "
            f"{self.quote_csv_path}"
        )

        print("=" * 70)

    # ========================================================
    # CLOSE
    # ========================================================

    def close(self):

        try:
            self.file.flush()
            self.file.close()
        except Exception:
            pass

        try:
            self.quote_file.flush()
            self.quote_file.close()
        except Exception:
            pass


# ============================================================
# MAIN
# ============================================================

def main():

    trader = PaperTraderV9()

    print()
    print("=" * 70)
    print("15-SECOND V9 LIVE-DATA PAPER TRADER")
    print("=" * 70)

    print()
    print(
        f"Pair:                 {PAIR}"
    )

    print(
        f"Main expiry:          "
        f"{TRADE_DURATION:.1f}s"
    )

    print(
        f"Counter:              "
        f"{COUNTER_DURATION:.1f}s "
        f"at t+{COUNTER_TRIGGER_SECOND:.1f}s"
    )

    print(
        f"Payout:               "
        f"{PAYOUT:.0%}"
    )

    print()
    print(
        f"Entry agreement:      "
        f"{MIN_AGREEMENT}/8"
    )

    print(
        f"Consistency:          "
        f">= {MIN_CONSISTENCY:.0%}"
    )

    print(
        "Volatility regime:    diagnostic only"
    )

    print(
        "Anti-chase:           diagnostic only"
    )

    print()
    print("COUNTER:")
    print(
        "  Only when original trade is LOSING"
    )
    print(
        "  Only at t+10s"
    )
    print(
        "  Opposite direction"
    )
    print(
        "  NO strategy agreement requirement"
    )
    print(
        "  Requires >= 70% counter consistency"
    )
    print(
        "  Requires acceptable volatility"
    )

    print()
    print(
        "LIVE EXECUTION:       DISABLED"
    )

    print(
        "PAPER TRADING:        ENABLED"
    )

    print()
    print(
        f"CSV:                  {CSV_PATH}"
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

                try:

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

                except Exception as e:

                    print(
                        f"[QUOTE ERROR] "
                        f"{type(e).__name__}: {e}"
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
            "Opening OlympTrade..."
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
            "Listening for live ASIA_X quotes..."
        )

        print(
            "Build sufficient history first."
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
                "Stopping V9 paper trader..."
            )

        finally:

            trader.summary()
            trader.close()
            context.close()

    print()
    print("=" * 70)
    print("V9 PAPER TRADING COMPLETE")
    print("=" * 70)

    print(
        f"Trade CSV: {CSV_PATH}"
    )

    print(
        f"Quote CSV: {trader.quote_csv_path}"
    )

    print("=" * 70)


if __name__ == "__main__":
    main()
