"""
paper_trader_v7.py

LIVE-DATA PAPER TRADER
======================

Reads live ASIA_X quotes directly from the OlympTrade platform
WebSocket and performs PAPER trades only.

V7 changes:
    - Minimum 4 independent strategy agreement required.
    - Volatility regime filter.
    - Direction consistency raised to 70%.
    - 5-vote trades are NOT automatically preferred.
    - Counter is NOT an entry strategy.
    - Counter is purely a loss-reduction mechanism.
    - Counter is considered only at t+10s of a losing 15s trade.
    - Counter expiry = 5 seconds.
    - No broker/order API is used.
    - All trades are logged to CSV.

Strategies:
    1. Mountain Stream
    2. EMA + Stochastic
    3. Bulls/Bears + PSAR
    4. Supertrend
    5. Alligator + AO
    6. Safari
    7. Heikin Ashi + Stochastic + MACD
    8. Microstructure

Entry:
    >= 4 strategies must agree.

Counter:
    Original trade must be LOSING at t+10.
    Counter direction must oppose original.
    Counter itself requires >= 4 strategy agreement.
"""

import csv
import json
import math
import time

from datetime import datetime
from pathlib import Path
from collections import deque

import numpy as np
import pandas as pd

from playwright.sync_api import sync_playwright


# ============================================================
# CONFIGURATION
# ============================================================

PLATFORM_URL = "https://olymptrade.com/platform"

PROFILE_DIR = "./browser_profile"

PAIR = "ASIA_X"

DATA_DIR = Path("data")
DATA_DIR.mkdir(exist_ok=True)


# ============================================================
# TRADE CONFIGURATION
# ============================================================

TRADE_DURATION = 15.0

COUNTER_TRIGGER = 10.0
COUNTER_DURATION = 5.0

PAYOUT = 0.85


# ============================================================
# ENTRY CONFIGURATION
# ============================================================

# Minimum number of strategies agreeing.

MIN_AGREEMENT = 4

# Number of strategies used.

TOTAL_STRATEGIES = 8


# ============================================================
# MOMENTUM WINDOWS
# ============================================================

WINDOW_1S = 1.0
WINDOW_3S = 3.0
WINDOW_5S = 5.0
WINDOW_10S = 10.0


# ============================================================
# ENTRY FILTERS
# ============================================================

MIN_MOMENTUM_3S = 0.03
MIN_MOMENTUM_5S = 0.04

MAX_MOMENTUM_3S = 0.30


# ============================================================
# DIRECTION CONSISTENCY
# ============================================================

MIN_CONSISTENCY = 0.70


# ============================================================
# VOLATILITY REGIME
# ============================================================

# Instead of using only an absolute volatility number,
# V7 compares current volatility against recent volatility.

VOLATILITY_LOOKBACK = 60

MIN_VOLATILITY_PERCENTILE = 30.0
MAX_VOLATILITY_PERCENTILE = 80.0


# ============================================================
# COUNTER CONFIGURATION
# ============================================================

COUNTER_ENABLED = True

# Minimum adverse movement relative to original entry.

COUNTER_MIN_ADVERSE_MOVE = 0.0005

# Counter must not be attempted in extreme volatility.

COUNTER_MAX_VOLATILITY_PERCENTILE = 80.0

# Direction consistency required for counter.

COUNTER_MIN_CONSISTENCY = 0.70

# Counter also needs strategy agreement.

COUNTER_MIN_AGREEMENT = 4


# ============================================================
# COOLDOWN
# ============================================================

COOLDOWN = 1.0


# ============================================================
# CSV
# ============================================================

SESSION_TIME = datetime.now().strftime(
    "%Y%m%d_%H%M%S"
)

CSV_PATH = (
    DATA_DIR
    / f"paper_trades_v7_{PAIR}_{SESSION_TIME}.csv"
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

class PaperTraderV7:

    def __init__(self):

        self.quotes = deque()

        self.active_trade = None

        self.trade_id = 0

        self.last_trade_timestamp = -999999.0

        self.counter_checked = False

        self.counter_trade = None

        # ----------------------------------------------------
        # Statistics
        # ----------------------------------------------------

        self.wins = 0
        self.losses = 0
        self.ties = 0

        self.total_pnl = 0.0

        self.signal_count = 0

        self.counter_count = 0
        self.counter_wins = 0
        self.counter_losses = 0
        self.counter_pnl = 0.0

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

            "trade_type",

            "direction",

            "entry_timestamp",
            "entry_price",

            "expiry_timestamp",
            "expiry_price",

            "result",
            "pnl",

            "strategy_score",

            "strategies",

            "momentum_1s",
            "momentum_3s",
            "momentum_5s",
            "momentum_10s",

            "acceleration",

            "volatility",

            "volatility_percentile",

            "direction_consistency",

            "adverse_move",

            "parent_trade_id",

        ])

        self.file.flush()


    # ========================================================
    # PRICE BEFORE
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

        if not self.quotes:
            return None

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
    # RAW VOLATILITY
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
    # VOLATILITY HISTORY
    # ========================================================

    def volatility_history(self):

        if len(self.quotes) < 10:

            return []

        quote_list = list(self.quotes)

        values = []

        # Build rolling volatility values.

        for end in range(
            max(5, len(quote_list) - 120),
            len(quote_list)
        ):

            recent = quote_list[
                max(0, end - 30):
                end + 1
            ]

            if len(recent) < 5:

                continue

            changes = []

            for i in range(1, len(recent)):

                change = abs(
                    recent[i]["price"]
                    - recent[i - 1]["price"]
                )

                changes.append(change)

            if changes:

                values.append(
                    sum(changes)
                    / len(changes)
                )

        return values


    # ========================================================
    # VOLATILITY PERCENTILE
    # ========================================================

    def volatility_percentile(self):

        current = self.volatility()

        if current is None:

            return None

        history = self.volatility_history()

        if len(history) < 10:

            return None

        less_equal = sum(
            1
            for x in history
            if x <= current
        )

        percentile = (
            less_equal
            / len(history)
            * 100.0
        )

        return percentile


    # ========================================================
    # MOVING AVERAGE
    # ========================================================

    def sma(
        self,
        values,
        period
    ):

        if len(values) < period:

            return None

        return (
            sum(values[-period:])
            / period
        )


    # ========================================================
    # EMA
    # ========================================================

    def ema(
        self,
        values,
        period
    ):

        if len(values) < period:

            return None

        alpha = 2.0 / (
            period + 1.0
        )

        result = (
            sum(values[:period])
            / period
        )

        for value in values[period:]:

            result = (
                alpha * value
                + (1 - alpha) * result
            )

        return result


    # ========================================================
    # WMA
    # ========================================================

    def wma(
        self,
        values,
        period
    ):

        if len(values) < period:

            return None

        recent = values[-period:]

        weights = range(
            1,
            period + 1
        )

        numerator = sum(
            value * weight
            for value, weight
            in zip(recent, weights)
        )

        denominator = sum(weights)

        return numerator / denominator


    # ========================================================
    # RSI
    # ========================================================

    def rsi(
        self,
        prices,
        period=7
    ):

        if len(prices) < period + 1:

            return None

        changes = []

        for i in range(
            len(prices) - period,
            len(prices)
        ):

            changes.append(
                prices[i]
                - prices[i - 1]
            )

        gains = [
            max(x, 0)
            for x in changes
        ]

        losses = [
            max(-x, 0)
            for x in changes
        ]

        avg_gain = (
            sum(gains)
            / period
        )

        avg_loss = (
            sum(losses)
            / period
        )

        if avg_loss == 0:

            return 100.0

        rs = (
            avg_gain
            / avg_loss
        )

        return (
            100
            - 100 / (1 + rs)
        )


    # ========================================================
    # STOCHASTIC
    # ========================================================

    def stochastic(
        self,
        prices,
        period=8
    ):

        if len(prices) < period:

            return None

        recent = prices[-period:]

        lowest = min(recent)
        highest = max(recent)

        if highest == lowest:

            return 50.0

        return (
            (prices[-1] - lowest)
            / (highest - lowest)
            * 100.0
        )


    # ========================================================
    # MACD
    # ========================================================

    def macd_values(
        self,
        prices
    ):

        if len(prices) < 20:

            return None

        fast = self.ema(
            prices,
            6
        )

        slow = self.ema(
            prices,
            13
        )

        if fast is None or slow is None:

            return None

        macd = fast - slow

        # Approximate signal using
        # historical MACD values.

        macds = []

        start = max(
            13,
            len(prices) - 20
        )

        for i in range(
            start,
            len(prices) + 1
        ):

            subset = prices[:i]

            f = self.ema(
                subset,
                6
            )

            s = self.ema(
                subset,
                13
            )

            if f is not None and s is not None:

                macds.append(
                    f - s
                )

        if len(macds) < 4:

            return None

        signal = self.ema(
            macds,
            4
        )

        if signal is None:

            return None

        histogram = (
            macd - signal
        )

        return (
            macd,
            signal,
            histogram
        )


    # ========================================================
    # STRATEGY 1
    # MOUNTAIN STREAM
    # ========================================================

    def strategy_mountain_stream(
        self,
        prices
    ):

        if len(prices) < 25:

            return None

        wma5 = self.wma(
            prices,
            5
        )

        wma20 = self.wma(
            prices,
            20
        )

        if wma5 is None or wma20 is None:

            return None

        momentum = (
            prices[-1]
            - prices[-4]
        )

        if (
            prices[-1] > wma5
            and wma5 > wma20
            and momentum > 0
        ):

            return "BUY"

        if (
            prices[-1] < wma5
            and wma5 < wma20
            and momentum < 0
        ):

            return "SELL"

        return None


    # ========================================================
    # STRATEGY 2
    # EMA + STOCHASTIC
    # ========================================================

    def strategy_ema_stochastic(
        self,
        prices
    ):

        if len(prices) < 30:

            return None

        ema_fast = self.ema(
            prices,
            12
        )

        ema_slow = self.ema(
            prices,
            24
        )

        stoch = self.stochastic(
            prices,
            8
        )

        if (
            ema_fast is None
            or ema_slow is None
            or stoch is None
        ):

            return None

        if (
            prices[-1] > ema_fast
            and ema_fast > ema_slow
            and stoch < 35
        ):

            return "BUY"

        if (
            prices[-1] < ema_fast
            and ema_fast < ema_slow
            and stoch > 65
        ):

            return "SELL"

        return None


    # ========================================================
    # STRATEGY 3
    # BULLS / BEARS + PSAR
    # ========================================================

    def strategy_bulls_bears_psar(
        self,
        prices
    ):

        if len(prices) < 20:

            return None

        ema11 = self.ema(
            prices,
            11
        )

        if ema11 is None:

            return None

        recent_high = max(
            prices[-5:]
        )

        recent_low = min(
            prices[-5:]
        )

        bulls = (
            recent_high
            - ema11
        )

        bears = (
            recent_low
            - ema11
        )

        # Lightweight PSAR approximation
        # suitable for the live short-horizon
        # paper trader.

        if (
            prices[-1] > ema11
            and bulls > 0
            and bears > 0
        ):

            return "BUY"

        if (
            prices[-1] < ema11
            and bulls < 0
            and bears < 0
        ):

            return "SELL"

        return None


    # ========================================================
    # STRATEGY 4
    # SUPERTREND
    # ========================================================

    def strategy_supertrend(
        self,
        prices
    ):

        if len(prices) < 15:

            return None

        current = prices[-1]

        fast = self.sma(
            prices,
            7
        )

        if fast is None:

            return None

        recent = prices[-7:]

        ranges = []

        for i in range(
            1,
            len(recent)
        ):

            ranges.append(
                abs(
                    recent[i]
                    - recent[i - 1]
                )
            )

        if not ranges:

            return None

        atr = (
            sum(ranges)
            / len(ranges)
        )

        upper = (
            fast
            + 2.0 * atr
        )

        lower = (
            fast
            - 2.0 * atr
        )

        if current > upper:

            return "BUY"

        if current < lower:

            return "SELL"

        return None


    # ========================================================
    # STRATEGY 5
    # ALLIGATOR + AO
    # ========================================================

    def strategy_alligator_ao(
        self,
        prices
    ):

        if len(prices) < 25:

            return None

        jaw = self.sma(
            prices,
            13
        )

        teeth = self.sma(
            prices,
            8
        )

        lips = self.sma(
            prices,
            5
        )

        if (
            jaw is None
            or teeth is None
            or lips is None
        ):

            return None

        median = prices[-13:]

        if len(median) < 13:

            return None

        ao_fast = self.sma(
            prices,
            5
        )

        ao_slow = self.sma(
            prices,
            13
        )

        if (
            ao_fast is None
            or ao_slow is None
        ):

            return None

        ao = (
            ao_fast
            - ao_slow
        )

        if (
            lips > teeth > jaw
            and ao > 0
        ):

            return "BUY"

        if (
            lips < teeth < jaw
            and ao < 0
        ):

            return "SELL"

        return None


    # ========================================================
    # STRATEGY 6
    # SAFARI
    # MACD + WILLIAMS STYLE MOMENTUM
    # ========================================================

    def strategy_safari(
        self,
        prices
    ):

        if len(prices) < 30:

            return None

        macd_data = (
            self.macd_values(
                prices
            )
        )

        if macd_data is None:

            return None

        macd, signal, histogram = (
            macd_data
        )

        highest = max(
            prices[-8:]
        )

        lowest = min(
            prices[-8:]
        )

        if highest == lowest:

            return None

        willr = (
            -100
            * (
                highest
                - prices[-1]
            )
            / (
                highest
                - lowest
            )
        )

        if (
            willr > -50
            and macd > 0
            and histogram > 0
        ):

            return "BUY"

        if (
            willr < -50
            and macd < 0
            and histogram < 0
        ):

            return "SELL"

        return None


    # ========================================================
    # STRATEGY 7
    # HEIKIN ASHI + STOCHASTIC + MACD
    # ========================================================

    def strategy_heikin_stoch_macd(
        self,
        prices
    ):

        if len(prices) < 30:

            return None

        macd_data = (
            self.macd_values(
                prices
            )
        )

        if macd_data is None:

            return None

        macd, signal, histogram = (
            macd_data
        )

        stoch = self.stochastic(
            prices,
            8
        )

        if stoch is None:

            return None

        # Approximate HA direction from
        # consecutive price movement.

        bullish_candle = (
            prices[-1] > prices[-2]
        )

        bearish_candle = (
            prices[-1] < prices[-2]
        )

        if (
            bullish_candle
            and stoch > 20
            and macd > 0
            and histogram > 0
        ):

            return "BUY"

        if (
            bearish_candle
            and stoch < 80
            and macd < 0
            and histogram < 0
        ):

            return "SELL"

        return None


    # ========================================================
    # STRATEGY 8
    # MICROSTRUCTURE
    # ========================================================

    def strategy_microstructure(
        self,
        now
    ):

        m1 = self.momentum(
            now,
            1
        )

        m3 = self.momentum(
            now,
            3
        )

        m5 = self.momentum(
            now,
            5
        )

        acceleration = (
            m1
            - m3 / 3
            if m1 is not None
            and m3 is not None
            else None
        )

        if (
            m1 is None
            or m3 is None
            or m5 is None
            or acceleration is None
        ):

            return None

        if (
            m1 > 0
            and m3 > 0
            and m5 > 0
            and acceleration > 0
        ):

            return "BUY"

        if (
            m1 < 0
            and m3 < 0
            and m5 < 0
            and acceleration < 0
        ):

            return "SELL"

        return None


    # ========================================================
    # RUN ALL STRATEGIES
    # ========================================================

    def get_strategy_votes(
        self,
        now
    ):

        prices = [
            q["price"]
            for q in self.quotes
        ]

        votes = {}

        result = (
            self.strategy_mountain_stream(
                prices
            )
        )

        if result:
            votes["mountain_stream"] = result

        result = (
            self.strategy_ema_stochastic(
                prices
            )
        )

        if result:
            votes["ema_stochastic"] = result

        result = (
            self.strategy_bulls_bears_psar(
                prices
            )
        )

        if result:
            votes["bulls_bears_psar"] = result

        result = (
            self.strategy_supertrend(
                prices
            )
        )

        if result:
            votes["supertrend"] = result

        result = (
            self.strategy_alligator_ao(
                prices
            )
        )

        if result:
            votes["alligator_ao"] = result

        result = (
            self.strategy_safari(
                prices
            )
        )

        if result:
            votes["safari"] = result

        result = (
            self.strategy_heikin_stoch_macd(
                prices
            )
        )

        if result:
            votes["heikin_stoch_macd"] = result

        result = (
            self.strategy_microstructure(
                now
            )
        )

        if result:
            votes["microstructure"] = result

        return votes


    # ========================================================
    # ENTRY SIGNAL
    # ========================================================

    def generate_signal(self):

        if len(self.quotes) < 40:

            return None

        now = (
            self.quotes[-1]["timestamp"]
        )

        current_price = (
            self.quotes[-1]["price"]
        )

        # ----------------------------------------------------
        # Momentum diagnostics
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

        acceleration = (
            m1
            - m3 / 3.0
        )

        # ----------------------------------------------------
        # Volatility
        # ----------------------------------------------------

        volatility = (
            self.volatility()
        )

        volatility_percentile = (
            self.volatility_percentile()
        )

        if (
            volatility is None
            or volatility_percentile is None
        ):

            return None

        # ----------------------------------------------------
        # V7 volatility regime
        # ----------------------------------------------------

        if (
            volatility_percentile
            < MIN_VOLATILITY_PERCENTILE
        ):

            return None

        if (
            volatility_percentile
            > MAX_VOLATILITY_PERCENTILE
        ):

            return None

        # ----------------------------------------------------
        # Strategy votes
        # ----------------------------------------------------

        votes = (
            self.get_strategy_votes(
                now
            )
        )

        buy_strategies = [
            name
            for name, direction
            in votes.items()
            if direction == "BUY"
        ]

        sell_strategies = [
            name
            for name, direction
            in votes.items()
            if direction == "SELL"
        ]

        buy_count = len(
            buy_strategies
        )

        sell_count = len(
            sell_strategies
        )

        # ----------------------------------------------------
        # Determine winner
        # ----------------------------------------------------

        if (
            buy_count >= MIN_AGREEMENT
            and buy_count > sell_count
        ):

            direction = "BUY"

            strategies = (
                buy_strategies
            )

        elif (
            sell_count >= MIN_AGREEMENT
            and sell_count > buy_count
        ):

            direction = "SELL"

            strategies = (
                sell_strategies
            )

        else:

            return None

        # ----------------------------------------------------
        # Momentum confirmation
        # ----------------------------------------------------

        if direction == "BUY":

            if not (
                m1 > 0
                and m3 > 0
                and m5 > 0
            ):

                return None

        else:

            if not (
                m1 < 0
                and m3 < 0
                and m5 < 0
            ):

                return None

        # ----------------------------------------------------
        # Spike protection
        # ----------------------------------------------------

        if (
            abs(m3)
            > MAX_MOMENTUM_3S
        ):

            return None

        # ----------------------------------------------------
        # Acceleration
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

        if (
            consistency
            < MIN_CONSISTENCY
        ):

            return None

        # ----------------------------------------------------
        # Signal
        # ----------------------------------------------------

        return {

            "direction":
                direction,

            "timestamp":
                now,

            "price":
                current_price,

            "m1":
                m1,

            "m3":
                m3,

            "m5":
                m5,

            "m10":
                m10,

            "acceleration":
                acceleration,

            "volatility":
                volatility,

            "volatility_percentile":
                volatility_percentile,

            "consistency":
                consistency,

            "strategies":
                strategies,

        }


    # ========================================================
    # START TRADE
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

            "expiry_timestamp":
                            signal["timestamp"] + TRADE_DURATION,

            "entry_timestamp":
                signal["timestamp"],

            "entry_price":
                signal["price"],

            "expiry_timestamp":
                signal["timestamp"]
                + TRADE_DURATION,

            "counter_checked":
                False,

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
                signal[
                    "volatility_percentile"
                ],

            "consistency":
                signal["consistency"],

            "strategies":
                "|".join(
                    signal["strategies"]
                ),

        }

        print()
        print("=" * 70)

        print(
            f"[V7 TRADE #{self.trade_id}] "
            f"{signal['direction']}"
        )

        print(
            f"Entry:       "
            f"{signal['price']:.4f}"
        )

        print(
            f"Agreement:   "
            f"{len(signal['strategies'])}/"
            f"{TOTAL_STRATEGIES}"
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
            f"Acceleration:"
            f" {signal['acceleration']:+.5f}"
        )

        print(
            f"Volatility:  "
            f"{signal['volatility']:.5f}"
        )

        print(
            f"Vol regime:  "
            f"{signal['volatility_percentile']:.1f}%"
        )

        print(
            f"Consistency: "
            f"{signal['consistency']:.2%}"
        )

        expiry_timestamp = (
            signal["timestamp"] + TRADE_DURATION
        )

        print(
            f"Expiry: "
            f"{expiry_timestamp:.3f}"
        )
        print(
            "[PAPER ONLY]"
        )

        print("=" * 70)


    # ========================================================
    # COUNTER MARKET CHECK
    # ========================================================

    def should_counter(
        self,
        trade,
        current_timestamp,
        current_price
    ):

        if not COUNTER_ENABLED:

            return False

        # ----------------------------------------------------
        # Only original 15s trade.
        # ----------------------------------------------------

        if (
            current_timestamp
            < trade["entry_timestamp"]
            + COUNTER_TRIGGER
        ):

            return False

        # ----------------------------------------------------
        # Never counter twice.
        # ----------------------------------------------------

        if trade["counter_checked"]:

            return False

        trade["counter_checked"] = True

        entry = (
            trade["entry_price"]
        )

        direction = (
            trade["direction"]
        )

        # ----------------------------------------------------
        # Determine whether original is losing.
        # ----------------------------------------------------

        if direction == "BUY":

            losing = (
                current_price < entry
            )

            adverse_move = (
                entry - current_price
            )

        else:

            losing = (
                current_price > entry
            )

            adverse_move = (
                current_price - entry
            )

        # ----------------------------------------------------
        # THIS IS CRITICAL:
        # Counter is ONLY a loss reduction mechanism.
        # ----------------------------------------------------

        if not losing:

            print(
                "[COUNTER] Original trade "
                "is not losing. No counter."
            )

            return False

        # ----------------------------------------------------
        # Require meaningful adverse movement.
        # ----------------------------------------------------

        adverse_fraction = (
            adverse_move
            / max(abs(entry), 1e-12)
        )

        if (
            adverse_fraction
            < COUNTER_MIN_ADVERSE_MOVE
        ):

            print(
                "[COUNTER] Losing, but adverse "
                "movement is too small."
            )

            return False

        # ----------------------------------------------------
        # Volatility regime.
        # ----------------------------------------------------

        vp = (
            self.volatility_percentile()
        )

        if vp is None:

            return False

        if (
            vp
            > COUNTER_MAX_VOLATILITY_PERCENTILE
        ):

            print(
                "[COUNTER] Market too unstable."
            )

            return False

        # ----------------------------------------------------
        # Opposite direction.
        # ----------------------------------------------------

        counter_direction = (
            "SELL"
            if direction == "BUY"
            else "BUY"
        )

        consistency = (
            self.direction_consistency(
                counter_direction,
                current_timestamp
            )
        )

        if consistency is None:

            return False

        if (
            consistency
            < COUNTER_MIN_CONSISTENCY
        ):

            print(
                "[COUNTER] Direction "
                "not consistent enough."
            )

            return False

        # ----------------------------------------------------
        # Counter gets its OWN strategy votes.
        # ----------------------------------------------------

        votes = (
            self.get_strategy_votes(
                current_timestamp
            )
        )

        counter_strategies = [

            name
            for name, value
            in votes.items()

            if value == counter_direction
        ]

        agreement = len(
            counter_strategies
        )

        if (
            agreement
            < COUNTER_MIN_AGREEMENT
        ):

            print(
                f"[COUNTER] Only "
                f"{agreement} opposing strategies. "
                f"Need {COUNTER_MIN_AGREEMENT}."
            )

            return False

        # ----------------------------------------------------
        # COUNTER APPROVED
        # ----------------------------------------------------

        print()
        print("-" * 70)

        print(
            "[COUNTER APPROVED]"
        )

        print(
            f"Original:    "
            f"{direction}"
        )

        print(
            f"Original entry:"
            f" {entry:.4f}"
        )

        print(
            f"Current:     "
            f"{current_price:.4f}"
        )

        print(
            f"Adverse:     "
            f"{adverse_fraction:.4%}"
        )

        print(
            f"Counter:     "
            f"{counter_direction}"
        )

        print(
            f"Agreement:   "
            f"{agreement}/{TOTAL_STRATEGIES}"
        )

        print(
            f"Strategies:  "
            f"{', '.join(counter_strategies)}"
        )

        print(
            f"Consistency: "
            f"{consistency:.2%}"
        )

        print("-" * 70)

        return {

            "direction":
                counter_direction,

            "timestamp":
                current_timestamp,

            "price":
                current_price,

            "strategies":
                counter_strategies,

            "consistency":
                consistency,

            "volatility_percentile":
                vp,

            "adverse_fraction":
                adverse_fraction,
        }


    # ========================================================
    # START COUNTER
    # ========================================================

    def start_counter(
        self,
        signal,
        parent_trade
    ):

        self.trade_id += 1

        self.counter_count += 1

        self.counter_trade = {

            "trade_id":
                self.trade_id,

            "trade_type":
                "COUNTER",

            "direction":
                signal["direction"],

            "entry_timestamp":
                signal["timestamp"],

            "entry_price":
                signal["price"],

            "expiry_timestamp":
                signal["timestamp"]
                + COUNTER_DURATION,

            "parent_trade_id":
                parent_trade["trade_id"],

            "strategies":
                "|".join(
                    signal["strategies"]
                ),

            "consistency":
                signal["consistency"],

            "volatility_percentile":
                signal[
                    "volatility_percentile"
                ],

            "adverse_fraction":
                signal["adverse_fraction"],

        }

        print()
        print(
            f"[COUNTER #{self.trade_id}] "
            f"{signal['direction']} "
            f"entry={signal['price']:.4f} "
            f"expiry=5s"
        )

        print(
            "[PAPER ONLY] Counter not sent "
            "to broker."
        )


    # ========================================================
    # COMPLETE COUNTER
    # ========================================================

    def complete_counter(
        self,
        expiry_price
    ):

        trade = (
            self.counter_trade
        )

        if trade is None:

            return

        direction = (
            trade["direction"]
        )

        entry = (
            trade["entry_price"]
        )

        if direction == "BUY":

            won = (
                expiry_price
                > entry
            )

        else:

            won = (
                expiry_price
                < entry
            )

        if won:

            result = "WIN"

            pnl = PAYOUT

            self.counter_wins += 1

        else:

            result = "LOSS"

            pnl = -1.0

            self.counter_losses += 1

        self.counter_pnl += pnl
        self.total_pnl += pnl

        self.writer.writerow([

            trade["trade_id"],

            "COUNTER",

            direction,

            f"{trade['entry_timestamp']:.3f}",

            f"{entry:.4f}",

            f"{trade['expiry_timestamp']:.3f}",

            f"{expiry_price:.4f}",

            result,

            f"{pnl:.2f}",

            len(
                trade["strategies"].split("|")
            ),

            trade["strategies"],

            "", "", "", "",

            "",

            "",

            f"{trade['volatility_percentile']:.2f}",

            f"{trade['consistency']:.4f}",

            f"{trade['adverse_fraction']:.6f}",

            trade["parent_trade_id"],

        ])

        self.file.flush()

        print()
        print(
            f"[COUNTER RESULT #{trade['trade_id']}] "
            f"{result} "
            f"{pnl:+.2f}"
        )

        self.counter_trade = None


    # ========================================================
    # COMPLETE ORIGINAL TRADE
    # ========================================================

    def complete_trade(
        self,
        expiry_price
    ):

        trade = (
            self.active_trade
        )

        if trade is None:

            return

        direction = (
            trade["direction"]
        )

        entry = (
            trade["entry_price"]
        )

        if direction == "BUY":

            if expiry_price > entry:

                result = "WIN"

                pnl = PAYOUT

                self.wins += 1

            elif expiry_price < entry:

                result = "LOSS"

                pnl = -1.0

                self.losses += 1

            else:

                result = "TIE"

                pnl = 0.0

                self.ties += 1

        else:

            if expiry_price < entry:

                result = "WIN"

                pnl = PAYOUT

                self.wins += 1

            elif expiry_price > entry:

                result = "LOSS"

                pnl = -1.0

                self.losses += 1

            else:

                result = "TIE"

                pnl = 0.0

                self.ties += 1

        self.total_pnl += pnl

        self.writer.writerow([

            trade["trade_id"],

            "ORIGINAL",

            direction,

            f"{trade['entry_timestamp']:.3f}",

            f"{entry:.4f}",

            f"{trade['expiry_timestamp']:.3f}",

            f"{expiry_price:.4f}",

            result,

            f"{pnl:.2f}",

            len(
                trade["strategies"].split("|")
            ),

            trade["strategies"],

            f"{trade['m1']:.5f}",

            f"{trade['m3']:.5f}",

            f"{trade['m5']:.5f}",

            f"{trade['m10']:.5f}",

            f"{trade['acceleration']:.5f}",

            f"{trade['volatility']:.5f}",

            f"{trade['volatility_percentile']:.2f}",

            f"{trade['consistency']:.4f}",

            "",

            "",

        ])

        self.file.flush()

        print()
        print(
            f"[RESULT #{trade['trade_id']}] "
            f"{result} "
            f"{pnl:+.2f}"
        )

        print(
            f"Entry: "
            f"{entry:.4f}"
        )

        print(
            f"Exit:  "
            f"{expiry_price:.4f}"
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

        # ----------------------------------------------------
        # Add live quote
        # ----------------------------------------------------

        self.quotes.append({

            "timestamp":
                timestamp,

            "price":
                price,

        })

        # ----------------------------------------------------
        # Keep enough history.
        # ----------------------------------------------------

        cutoff = (
            timestamp - 90.0
        )

        while (
            self.quotes
            and self.quotes[0]["timestamp"]
            < cutoff
        ):

            self.quotes.popleft()

        # ----------------------------------------------------
        # COUNTER
        #
        # IMPORTANT:
        # Counter gets checked at t+10.
        # It does NOT interfere with original trade.
        # ----------------------------------------------------

        if self.active_trade:

            trade = (
                self.active_trade
            )

            counter_time = (
                trade["entry_timestamp"]
                + COUNTER_TRIGGER
            )

            if (
                not trade["counter_checked"]
                and timestamp >= counter_time
            ):

                signal = (
                    self.should_counter(
                        trade,
                        timestamp,
                        price
                    )
                )

                if signal:

                    self.start_counter(
                        signal,
                        trade
                    )

            # ------------------------------------------------
            # Counter settlement
            # ------------------------------------------------

            if self.counter_trade:

                if (
                    timestamp
                    >= self.counter_trade[
                        "expiry_timestamp"
                    ]
                ):

                    self.complete_counter(
                        price
                    )

            # ------------------------------------------------
            # Original settlement
            # ------------------------------------------------

            if (
                timestamp
                >= trade["expiry_timestamp"]
            ):

                self.complete_trade(
                    price
                )

            # ------------------------------------------------
            # DO NOT generate another
            # original trade while active.
            # ------------------------------------------------

            return

        # ----------------------------------------------------
        # Cooldown
        # ----------------------------------------------------

        if (
            timestamp
            - self.last_trade_timestamp
            < COOLDOWN
        ):

            return

        # ----------------------------------------------------
        # Generate new entry
        # ----------------------------------------------------

        signal = (
            self.generate_signal()
        )

        if signal is None:

            return

        self.last_trade_timestamp = (
            timestamp
        )

        self.start_trade(
            signal
        )


    # ========================================================
    # SUMMARY
    # ========================================================

    def summary(self):

        total_original = (
            self.wins
            + self.losses
            + self.ties
        )

        decided_original = (
            self.wins
            + self.losses
        )

        win_rate = (
            self.wins
            / decided_original
            if decided_original
            else 0
        )

        print()
        print("=" * 70)
        print("V7 PAPER TRADER SUMMARY")
        print("=" * 70)

        print(
            f"Signals:             "
            f"{self.signal_count}"
        )

        print(
            f"Original trades:     "
            f"{total_original}"
        )

        print(
            f"Original wins:       "
            f"{self.wins}"
        )

        print(
            f"Original losses:     "
            f"{self.losses}"
        )

        print(
            f"Original ties:       "
            f"{self.ties}"
        )

        print(
            f"Original win rate:   "
            f"{win_rate:.2%}"
        )

        print()

        print(
            f"Counter trades:      "
            f"{self.counter_count}"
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
            f"Counter P/L:         "
            f"{self.counter_pnl:+.2f}"
        )

        print()

        print(
            f"TOTAL P/L:           "
            f"{self.total_pnl:+.2f}"
        )

        print()

        print(
            "Break-even win rate: "
            "54.05%"
        )

        if win_rate >= 0.5405:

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
            f"CSV:                 "
            f"{CSV_PATH}"
        )

        print("=" * 70)


# ============================================================
# MAIN
# ============================================================

def main():

    trader = PaperTraderV7()

    print()
    print("=" * 70)
    print("15-SECOND V7 LIVE-DATA PAPER TRADER")
    print("=" * 70)

    print()
    print(
        f"Pair:                 {PAIR}"
    )

    print(
        f"Main expiry:          {TRADE_DURATION}s"
    )

    print(
        f"Counter:              "
        f"{COUNTER_DURATION}s at t+{COUNTER_TRIGGER}s"
    )

    print(
        f"Payout:               {PAYOUT:.0%}"
    )

    print()

    print(
        f"Entry agreement:      "
        f"{MIN_AGREEMENT}/{TOTAL_STRATEGIES}"
    )

    print(
        f"Consistency:          "
        f">= {MIN_CONSISTENCY:.0%}"
    )

    print(
        f"Volatility regime:    "
        f"{MIN_VOLATILITY_PERCENTILE:.0f}% "
        f"to "
        f"{MAX_VOLATILITY_PERCENTILE:.0f}%"
    )

    print()

    print(
        "COUNTER:"
    )

    print(
        "  Only when original trade is LOSING"
    )

    print(
        "  Only at t+10s"
    )

    print(
        "  Requires opposite >= 4 strategy votes"
    )

    print(
        "  Requires >= 70% direction consistency"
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
        # WebSocket listener
        # ----------------------------------------------------

        def websocket_handler(ws):

            def frame_handler(payload):

                try:
                    result = parse_quote(payload)

                    if result is None:
                        return

                    timestamp, price = result

                    trader.process_quote(
                        timestamp,
                        price
                    )

                except Exception as e:
                    print(
                        f"[QUOTE ERROR] {type(e).__name__}: {e}"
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
                "Stopping V7 paper trader..."
            )

        finally:

            trader.summary()

            trader.file.flush()
            trader.file.close()

            context.close()

    print()
    print("=" * 70)
    print("V7 PAPER TRADING COMPLETE")
    print("=" * 70)

    print(
        f"Dataset: {CSV_PATH}"
    )

    print("=" * 70)


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":

    main()