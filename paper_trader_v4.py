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

# ============================================================
# TRADE CONFIG
# ============================================================

TRADE_DURATION = 15.0
COUNTER_TRIGGER = 10.0
COUNTER_DURATION = 5.0

PAYOUT = 0.85

# ============================================================
# STRATEGY CONFIG
# ============================================================

TOTAL_STRATEGIES = 8

# IMPORTANT:
# A NORMAL trade requires at least 4 agreeing strategies.

MIN_AGREEMENT = 4

# Counter does NOT count as a strategy.
# It is only a loss-reduction mechanism.

COUNTER_MIN_AGREEMENT = 2

# ============================================================
# COUNTER SAFETY
# ============================================================

# Original trade must have moved against us by at least this
# fraction before a counter can even be considered.

COUNTER_MIN_ADVERSE_MOVE = 0.0005

# Reject counter when short-term volatility becomes too high.

COUNTER_MAX_VOLATILITY = 0.0015

# Minimum consistency of movement against original trade.

COUNTER_MIN_DIRECTION_CONSISTENCY = 0.60

# ============================================================
# DATA WINDOWS
# ============================================================

WINDOW_1S = 1.0
WINDOW_3S = 3.0
WINDOW_5S = 5.0
WINDOW_10S = 10.0

# ============================================================
# CSV
# ============================================================

SESSION_TIME = datetime.now().strftime("%Y%m%d_%H%M%S")

CSV_PATH = (
    DATA_DIR
    / f"paper_trades_v4_{PAIR}_{SESSION_TIME}.csv"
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
# INDICATOR HELPERS
# ============================================================

def sma(values, period):

    if len(values) < period:
        return None

    return sum(values[-period:]) / period


def ema(values, period):

    if len(values) < period:
        return None

    multiplier = 2.0 / (period + 1)

    result = sum(values[:period]) / period

    for price in values[period:]:

        result = (
            (price - result) * multiplier
            + result
        )

    return result


def wma(values, period):

    if len(values) < period:
        return None

    recent = values[-period:]

    denominator = sum(
        range(1, period + 1)
    )

    numerator = 0.0

    for i, value in enumerate(recent, 1):

        numerator += value * i

    return numerator / denominator


def true_range(highs, lows, closes):

    if len(closes) < 2:
        return None

    high = highs[-1]
    low = lows[-1]
    previous_close = closes[-2]

    return max(
        high - low,
        abs(high - previous_close),
        abs(low - previous_close)
    )


def atr(highs, lows, closes, period=7):

    if len(closes) < period + 1:
        return None

    trs = []

    start = max(
        1,
        len(closes) - period
    )

    for i in range(start, len(closes)):

        tr = max(
            highs[i] - lows[i],
            abs(highs[i] - closes[i - 1]),
            abs(lows[i] - closes[i - 1])
        )

        trs.append(tr)

    if not trs:
        return None

    return sum(trs) / len(trs)


def rsi(values, period=7):

    if len(values) < period + 1:
        return None

    gains = []
    losses = []

    start = len(values) - period

    for i in range(start, len(values)):

        change = (
            values[i]
            - values[i - 1]
        )

        if change > 0:

            gains.append(change)
            losses.append(0.0)

        else:

            gains.append(0.0)
            losses.append(abs(change))

    avg_gain = sum(gains) / period
    avg_loss = sum(losses) / period

    if avg_loss == 0:

        return 100.0

    rs = avg_gain / avg_loss

    return 100.0 - (
        100.0 / (1.0 + rs)
    )


def stochastic(
    highs,
    lows,
    closes,
    period=8
):

    if len(closes) < period:
        return None

    highest = max(
        highs[-period:]
    )

    lowest = min(
        lows[-period:]
    )

    if highest == lowest:
        return 50.0

    return (
        (
            closes[-1]
            - lowest
        )
        /
        (highest - lowest)
        * 100.0
    )


# ============================================================
# PAPER TRADER V4
# ============================================================

class PaperTraderV4:

    def __init__(self):

        self.quotes = deque()

        self.active_trade = None

        self.trade_id = 0

        # ----------------------------------------------------
        # Statistics
        # ----------------------------------------------------

        self.wins = 0
        self.losses = 0
        self.ties = 0

        self.counter_wins = 0
        self.counter_losses = 0
        self.counter_ties = 0

        self.original_pnl = 0.0
        self.counter_pnl = 0.0

        self.total_pnl = 0.0

        self.signal_count = 0
        self.counter_count = 0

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

            # Strategy votes
            "strategy_score",
            "strategies",

            # Diagnostics
            "momentum_1s",
            "momentum_3s",
            "momentum_5s",
            "momentum_10s",

            "acceleration",
            "volatility",
            "direction_consistency",

            # Counter
            "counter_triggered",

            "counter_timestamp",
            "counter_direction",
            "counter_entry_price",
            "counter_expiry_timestamp",
            "counter_exit_price",
            "counter_result",
            "counter_pnl",

            "counter_strategy_score",
            "counter_strategies",

            "counter_adverse_move",
            "counter_volatility",
            "counter_direction_consistency",

        ])

        self.file.flush()


    # ========================================================
    # PRICE LOOKUP
    # ========================================================

    def price_before(self, target):

        for q in reversed(self.quotes):

            if q["timestamp"] <= target:

                return q["price"]

        return None


    # ========================================================
    # MOMENTUM
    # ========================================================

    def momentum(self, now, window):

        if not self.quotes:
            return None

        current = self.quotes[-1]["price"]

        old = self.price_before(
            now - window
        )

        if old is None:
            return None

        return current - old


    # ========================================================
    # DIRECTION CONSISTENCY
    # ========================================================

    def direction_consistency(
        self,
        direction,
        now
    ):

        recent = [

            q for q in self.quotes

            if (
                now - 5.0
                <= q["timestamp"]
                <= now
            )
        ]

        if len(recent) < 3:
            return None

        positive = 0
        negative = 0

        for i in range(1, len(recent)):

            change = (
                recent[i]["price"]
                - recent[i - 1]["price"]
            )

            if change > 0:
                positive += 1

            elif change < 0:
                negative += 1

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

        recent = list(
            self.quotes
        )[-30:]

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

        return (
            sum(changes)
            / len(changes)
        )


    # ========================================================
    # BUILD SHORT-TERM BARS
    # ========================================================

    def build_bars(self):

        if len(self.quotes) < 20:
            return None

        quotes = list(
            self.quotes
        )

        bars = []

        current_second = None
        current = None

        for q in quotes:

            second = int(
                q["timestamp"]
            )

            if (
                current_second is None
                or second != current_second
            ):

                if current is not None:

                    bars.append(current)

                current_second = second

                current = {

                    "timestamp":
                        q["timestamp"],

                    "open":
                        q["price"],

                    "high":
                        q["price"],

                    "low":
                        q["price"],

                    "close":
                        q["price"],
                }

            else:

                current["high"] = max(
                    current["high"],
                    q["price"]
                )

                current["low"] = min(
                    current["low"],
                    q["price"]
                )

                current["close"] = (
                    q["price"]
                )

        if current is not None:

            bars.append(current)

        return bars


    # ========================================================
    # STRATEGY 1
    # MOUNTAIN STREAM
    # WMA + ADX / DI
    # ========================================================

    def strategy_mountain(self, bars):

        if len(bars) < 20:
            return 0

        closes = [
            b["close"]
            for b in bars
        ]

        highs = [
            b["high"]
            for b in bars
        ]

        lows = [
            b["low"]
            for b in bars
        ]

        wma5 = wma(
            closes,
            5
        )

        wma20 = wma(
            closes,
            20
        )

        if wma5 is None or wma20 is None:
            return 0

        current = closes[-1]

        if (
            current > wma5
            and wma5 > wma20
        ):

            return 1

        if (
            current < wma5
            and wma5 < wma20
        ):

            return -1

        return 0


    # ========================================================
    # STRATEGY 2
    # EMA + STOCHASTIC
    # ========================================================

    def strategy_ema_stochastic(
        self,
        bars
    ):

        if len(bars) < 25:
            return 0

        closes = [
            b["close"]
            for b in bars
        ]

        highs = [
            b["high"]
            for b in bars
        ]

        lows = [
            b["low"]
            for b in bars
        ]

        fast = ema(
            closes,
            12
        )

        slow = ema(
            closes,
            24
        )

        stoch = stochastic(
            highs,
            lows,
            closes,
            8
        )

        if (
            fast is None
            or slow is None
            or stoch is None
        ):
            return 0

        if (
            fast > slow
            and closes[-1] > fast
            and stoch > 50
        ):

            return 1

        if (
            fast < slow
            and closes[-1] < fast
            and stoch < 50
        ):

            return -1

        return 0


    # ========================================================
    # STRATEGY 3
    # BULLS / BEARS + PSAR
    # ========================================================

    def strategy_psar(self, bars):

        if len(bars) < 15:
            return 0

        closes = [
            b["close"]
            for b in bars
        ]

        highs = [
            b["high"]
            for b in bars
        ]

        lows = [
            b["low"]
            for b in bars
        ]

        ema11 = ema(
            closes,
            11
        )

        if ema11 is None:
            return 0

        bulls = (
            highs[-1]
            - ema11
        )

        bears = (
            lows[-1]
            - ema11
        )

        # Simplified live PSAR calculation.
        psar = lows[-2]

        if (
            closes[-1] > psar
            and bulls > 0
            and bears > 0
        ):

            return 1

        if (
            closes[-1] < psar
            and bulls < 0
            and bears < 0
        ):

            return -1

        return 0


    # ========================================================
    # STRATEGY 4
    # SUPERTREND
    # ========================================================

    def strategy_supertrend(
        self,
        bars
    ):

        if len(bars) < 10:
            return 0

        closes = [
            b["close"]
            for b in bars
        ]

        highs = [
            b["high"]
            for b in bars
        ]

        lows = [
            b["low"]
            for b in bars
        ]

        atr_value = atr(
            highs,
            lows,
            closes,
            7
        )

        if atr_value is None:
            return 0

        middle = (
            highs[-1]
            + lows[-1]
        ) / 2.0

        upper = (
            middle
            + 2.0 * atr_value
        )

        lower = (
            middle
            - 2.0 * atr_value
        )

        if closes[-1] > upper:
            return 1

        if closes[-1] < lower:
            return -1

        # Momentum-confirmed trend.

        if (
            closes[-1]
            > closes[-5]
        ):

            return 1

        if (
            closes[-1]
            < closes[-5]
        ):

            return -1

        return 0


    # ========================================================
    # STRATEGY 5
    # ALLIGATOR + AWESOME OSCILLATOR
    # ========================================================

    def strategy_alligator(
        self,
        bars
    ):

        if len(bars) < 20:
            return 0

        closes = [
            b["close"]
            for b in bars
        ]

        jaw = sma(
            closes,
            13
        )

        teeth = sma(
            closes,
            8
        )

        lips = sma(
            closes,
            5
        )

        if (
            jaw is None
            or teeth is None
            or lips is None
        ):
            return 0

        median_prices = [

            (
                b["high"]
                + b["low"]
            ) / 2.0

            for b in bars
        ]

        ao_fast = sma(
            median_prices,
            5
        )

        ao_slow = sma(
            median_prices,
            13
        )

        if (
            ao_fast is None
            or ao_slow is None
        ):
            return 0

        ao = (
            ao_fast
            - ao_slow
        )

        if (
            lips > teeth
            and teeth > jaw
            and ao > 0
        ):

            return 1

        if (
            lips < teeth
            and teeth < jaw
            and ao < 0
        ):

            return -1

        return 0


    # ========================================================
    # STRATEGY 6
    # SAFARI
    # MACD + WILLIAMS %R
    # ========================================================

    def strategy_safari(
        self,
        bars
    ):

        if len(bars) < 15:
            return 0

        closes = [
            b["close"]
            for b in bars
        ]

        highs = [
            b["high"]
            for b in bars
        ]

        lows = [
            b["low"]
            for b in bars
        ]

        fast = ema(
            closes,
            6
        )

        slow = ema(
            closes,
            13
        )

        if (
            fast is None
            or slow is None
        ):
            return 0

        macd = (
            fast
            - slow
        )

        will_high = max(
            highs[-8:]
        )

        will_low = min(
            lows[-8:]
        )

        if will_high == will_low:
            return 0

        willr = (
            -100.0
            * (
                will_high
                - closes[-1]
            )
            /
            (
                will_high
                - will_low
            )
        )

        if (
            macd > 0
            and willr > -50
        ):

            return 1

        if (
            macd < 0
            and willr < -50
        ):

            return -1

        return 0


    # ========================================================
    # STRATEGY 7
    # HEIKIN ASHI + STOCHASTIC + MACD
    # ========================================================

    def strategy_heikin(
        self,
        bars
    ):

        if len(bars) < 20:
            return 0

        ha_closes = []
        ha_opens = []

        previous_ha_open = None
        previous_ha_close = None

        for b in bars:

            ha_close = (
                b["open"]
                + b["high"]
                + b["low"]
                + b["close"]
            ) / 4.0

            if previous_ha_open is None:

                ha_open = (
                    b["open"]
                    + b["close"]
                ) / 2.0

            else:

                ha_open = (
                    previous_ha_open
                    + previous_ha_close
                ) / 2.0

            ha_opens.append(
                ha_open
            )

            ha_closes.append(
                ha_close
            )

            previous_ha_open = ha_open
            previous_ha_close = ha_close

        closes = [
            b["close"]
            for b in bars
        ]

        fast = ema(
            closes,
            6
        )

        slow = ema(
            closes,
            13
        )

        if (
            fast is None
            or slow is None
        ):
            return 0

        macd = (
            fast
            - slow
        )

        current_green = (
            ha_closes[-1]
            > ha_opens[-1]
        )

        current_red = (
            ha_closes[-1]
            < ha_opens[-1]
        )

        if (
            current_green
            and macd > 0
        ):

            return 1

        if (
            current_red
            and macd < 0
        ):

            return -1

        return 0


    # ========================================================
    # STRATEGY 8
    # MICROSTRUCTURE / MOMENTUM
    # ========================================================

    def strategy_microstructure(
        self
    ):

        if len(self.quotes) < 10:
            return 0

        now = self.quotes[-1]["timestamp"]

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

            return 0

        if (
            m1 > 0
            and m3 > 0
            and m5 > 0
            and m10 > 0
        ):

            return 1

        if (
            m1 < 0
            and m3 < 0
            and m5 < 0
            and m10 < 0
        ):

            return -1

        return 0


    # ========================================================
    # RUN ALL 8 STRATEGIES
    # ========================================================

    def get_strategy_votes(self):

        bars = self.build_bars()

        if bars is None:
            return {}

        votes = {}

        votes["Mountain"] = (
            self.strategy_mountain(
                bars
            )
        )

        votes["EMA_Stochastic"] = (
            self.strategy_ema_stochastic(
                bars
            )
        )

        votes["Bulls_Bears_PSAR"] = (
            self.strategy_psar(
                bars
            )
        )

        votes["Supertrend"] = (
            self.strategy_supertrend(
                bars
            )
        )

        votes["Alligator_AO"] = (
            self.strategy_alligator(
                bars
            )
        )

        votes["Safari_MACD"] = (
            self.strategy_safari(
                bars
            )
        )

        votes["Heikin_MACD"] = (
            self.strategy_heikin(
                bars
            )
        )

        votes["Microstructure"] = (
            self.strategy_microstructure()
        )

        return votes


    # ========================================================
    # NORMAL TRADE DECISION
    # ========================================================

    def generate_trade_signal(self):

        if len(self.quotes) < 30:
            return None

        votes = self.get_strategy_votes()

        if not votes:
            return None

        buy_strategies = [
            name
            for name, vote in votes.items()
            if vote == 1
        ]

        sell_strategies = [
            name
            for name, vote in votes.items()
            if vote == -1
        ]

        buy_score = len(
            buy_strategies
        )

        sell_score = len(
            sell_strategies
        )

        # ----------------------------------------------------
        # REQUIRE 4 STRATEGIES
        # ----------------------------------------------------

        if (
            buy_score >= MIN_AGREEMENT
            and buy_score > sell_score
        ):

            direction = "BUY"
            strategies = buy_strategies
            score = buy_score

        elif (
            sell_score >= MIN_AGREEMENT
            and sell_score > buy_score
        ):

            direction = "SELL"
            strategies = sell_strategies
            score = sell_score

        else:

            return None

        now = self.quotes[-1]["timestamp"]
        price = self.quotes[-1]["price"]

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

        volatility = self.volatility()

        consistency = (
            self.direction_consistency(
                direction,
                now
            )
        )

        acceleration = None

        if (
            m1 is not None
            and m3 is not None
        ):

            acceleration = (
                m1
                - m3 / 3.0
            )

        return {

            "direction": direction,

            "timestamp": now,

            "price": price,

            "score": score,

            "strategies": strategies,

            "m1": m1,

            "m3": m3,

            "m5": m5,

            "m10": m10,

            "acceleration":
                acceleration,

            "volatility":
                volatility,

            "consistency":
                consistency,
        }


    # ========================================================
    # START ORIGINAL 15 SECOND TRADE
    # ========================================================

    def start_trade(self, signal):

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

            "score":
                signal["score"],

            "strategies":
                signal["strategies"],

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

            "counter_checked":
                False,

            "counter":
                None,
        }

        print()
        print("=" * 70)
        print(
            f"[TRADE #{self.trade_id}] "
            f"{signal['direction']}"
        )
        print("=" * 70)

        print(
            f"Entry:       "
            f"{signal['price']:.8f}"
        )

        print(
            f"Strategies:   "
            f"{signal['score']}/8"
        )

        print(
            "Agreement:    "
            + ", ".join(
                signal["strategies"]
            )
        )

        print(
            f"Expiry:       "
            f"{TRADE_DURATION:.0f}s"
        )

        print(
            "[PAPER ONLY]"
        )


    # ========================================================
    # CHECK WHETHER ORIGINAL TRADE IS LOSING
    # ========================================================

    def original_trade_is_losing(
        self,
        current_price
    ):

        trade = self.active_trade

        if trade is None:
            return False

        entry = trade["entry_price"]

        direction = trade["direction"]

        if direction == "BUY":

            return current_price < entry

        return current_price > entry


    # ========================================================
    # COUNTER MARKET SAFETY
    # ========================================================

    def counter_conditions(
        self,
        current_price
    ):

        trade = self.active_trade

        if trade is None:
            return False, {}

        entry = trade["entry_price"]

        direction = trade["direction"]

        # ----------------------------------------------------
        # Must actually be losing.
        # ----------------------------------------------------

        if not self.original_trade_is_losing(
            current_price
        ):

            return False, {
                "reason":
                    "original trade is not losing"
            }

        # ----------------------------------------------------
        # Adverse movement.
        # ----------------------------------------------------

        adverse_move = (
            abs(
                current_price
                - entry
            )
            /
            max(
                abs(entry),
                1e-12
            )
        )

        if (
            adverse_move
            < COUNTER_MIN_ADVERSE_MOVE
        ):

            return False, {
                "reason":
                    "insufficient adverse movement"
            }

        # ----------------------------------------------------
        # Volatility.
        # ----------------------------------------------------

        volatility = self.volatility()

        if volatility is None:

            return False, {
                "reason":
                    "volatility unavailable"
            }

        if (
            volatility
            > COUNTER_MAX_VOLATILITY
        ):

            return False, {
                "reason":
                    "market too unstable"
            }

        # ----------------------------------------------------
        # Direction consistency AGAINST original.
        # ----------------------------------------------------

        counter_direction = (
            "SELL"
            if direction == "BUY"
            else "BUY"
        )

        consistency = (
            self.direction_consistency(
                counter_direction,
                self.quotes[-1]["timestamp"]
            )
        )

        if consistency is None:

            return False, {
                "reason":
                    "consistency unavailable"
            }

        if (
            consistency
            < COUNTER_MIN_DIRECTION_CONSISTENCY
        ):

            return False, {
                "reason":
                    "movement not consistent enough"
            }

        return True, {

            "adverse_move":
                adverse_move,

            "volatility":
                volatility,

            "consistency":
                consistency,

            "counter_direction":
                counter_direction,
        }


    # ========================================================
    # COUNTER DECISION
    #
    # IMPORTANT:
    #
    # This is NOT a trading strategy.
    #
    # It is only a LOSS-REDUCTION mechanism.
    # ========================================================

    def attempt_counter(self):

        trade = self.active_trade

        if trade is None:
            return

        if trade["counter_checked"]:
            return

        trade["counter_checked"] = True

        current_price = (
            self.quotes[-1]["price"]
        )

        allowed, info = (
            self.counter_conditions(
                current_price
            )
        )

        if not allowed:

            print()
            print(
                "[COUNTER] NOT PLACED"
            )

            print(
                f"Reason: "
                f"{info.get('reason')}"
            )

            return

        counter_direction = (
            info["counter_direction"]
        )

        # ----------------------------------------------------
        # Get current strategy votes.
        #
        # Counter needs opposing confirmation.
        # But this does NOT count toward the
        # original 4-strategy trade requirement.
        # ----------------------------------------------------

        votes = self.get_strategy_votes()

        opposing = [

            name

            for name, vote
            in votes.items()

            if (
                (
                    counter_direction == "BUY"
                    and vote == 1
                )
                or
                (
                    counter_direction == "SELL"
                    and vote == -1
                )
            )
        ]

        if (
            len(opposing)
            < COUNTER_MIN_AGREEMENT
        ):

            print()
            print(
                "[COUNTER] NOT PLACED"
            )

            print(
                f"Opposing strategies: "
                f"{len(opposing)}"
            )

            print(
                f"Required: "
                f"{COUNTER_MIN_AGREEMENT}"
            )

            return

        counter_timestamp = (
            self.quotes[-1]["timestamp"]
        )

        counter_entry = current_price

        counter_expiry = (
            counter_timestamp
            + COUNTER_DURATION
        )

        trade["counter"] = {

            "direction":
                counter_direction,

            "timestamp":
                counter_timestamp,

            "entry_price":
                counter_entry,

            "expiry_timestamp":
                counter_expiry,

            "strategies":
                opposing,

            "score":
                len(opposing),

            "adverse_move":
                info["adverse_move"],

            "volatility":
                info["volatility"],

            "consistency":
                info["consistency"],
        }

        self.counter_count += 1

        print()
        print("-" * 70)
        print(
            "[COUNTER ACTIVATED]"
        )
        print("-" * 70)

        print(
            f"Original:       "
            f"{trade['direction']}"
        )

        print(
            f"Counter:        "
            f"{counter_direction}"
        )

        print(
            f"Counter entry:  "
            f"{counter_entry:.8f}"
        )

        print(
            f"Counter score:   "
            f"{len(opposing)}/8"
        )

        print(
            "Counter votes:   "
            + ", ".join(opposing)
        )

        print(
            f"Adverse move:   "
            f"{info['adverse_move']:.5%}"
        )

        print(
            f"Volatility:     "
            f"{info['volatility']:.8f}"
        )

        print(
            f"Consistency:    "
            f"{info['consistency']:.2%}"
        )

        print(
            "[PAPER ONLY]"
        )


    # ========================================================
    # SETTLE ORIGINAL TRADE
    # ========================================================

    def settle_original(
        self,
        expiry_price
    ):

        trade = self.active_trade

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
            self.wins += 1

        elif result == "LOSS":

            pnl = -1.0
            self.losses += 1

        else:

            pnl = 0.0
            self.ties += 1

        self.original_pnl += pnl
        self.total_pnl += pnl

        trade["result"] = result
        trade["exit_price"] = expiry_price
        trade["pnl"] = pnl

        print()
        print(
            f"[ORIGINAL RESULT #{trade['trade_id']}] "
            f"{result} "
            f"{pnl:+.2f}"
        )

        print(
            f"Entry: {entry:.8f}"
        )

        print(
            f"Exit:  {expiry_price:.8f}"
        )


    # ========================================================
    # SETTLE COUNTER
    # ========================================================

    def settle_counter(
        self,
        counter_exit
    ):

        trade = self.active_trade

        if trade is None:
            return

        counter = trade.get(
            "counter"
        )

        if counter is None:
            return

        direction = (
            counter["direction"]
        )

        entry = (
            counter["entry_price"]
        )

        if direction == "BUY":

            if counter_exit > entry:
                result = "WIN"

            elif counter_exit < entry:
                result = "LOSS"

            else:
                result = "TIE"

        else:

            if counter_exit < entry:
                result = "WIN"

            elif counter_exit > entry:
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

        counter["result"] = result
        counter["exit_price"] = counter_exit
        counter["pnl"] = pnl

        print()
        print(
            f"[COUNTER RESULT] "
            f"{result} "
            f"{pnl:+.2f}"
        )

        print(
            f"Entry: {entry:.8f}"
        )

        print(
            f"Exit:  {counter_exit:.8f}"
        )


    # ========================================================
    # WRITE COMPLETE TRADE
    # ========================================================

    def write_trade(self):

        trade = self.active_trade

        if trade is None:
            return

        counter = trade.get(
            "counter"
        )

        self.writer.writerow([

            trade["trade_id"],

            trade["direction"],

            f"{trade['entry_timestamp']:.3f}",

            f"{trade['entry_price']:.8f}",

            f"{trade['expiry_timestamp']:.3f}",

            f"{trade['exit_price']:.8f}",

            trade["result"],

            f"{trade['pnl']:.2f}",

            trade["score"],

            "|".join(
                trade["strategies"]
            ),

            "" if trade["m1"] is None
            else f"{trade['m1']:.8f}",

            "" if trade["m3"] is None
            else f"{trade['m3']:.8f}",

            "" if trade["m5"] is None
            else f"{trade['m5']:.8f}",

            "" if trade["m10"] is None
            else f"{trade['m10']:.8f}",

            "" if trade["acceleration"] is None
            else f"{trade['acceleration']:.8f}",

            "" if trade["volatility"] is None
            else f"{trade['volatility']:.8f}",

            "" if trade["consistency"] is None
            else f"{trade['consistency']:.4f}",

            "YES" if counter else "NO",

            "" if not counter
            else f"{counter['timestamp']:.3f}",

            "" if not counter
            else counter["direction"],

            "" if not counter
            else f"{counter['entry_price']:.8f}",

            "" if not counter
            else f"{counter['expiry_timestamp']:.3f}",

            "" if not counter or "exit_price" not in counter
            else f"{counter['exit_price']:.8f}",

            "" if not counter or "result" not in counter
            else counter["result"],

            "" if not counter or "pnl" not in counter
            else f"{counter['pnl']:.2f}",

            "" if not counter
            else counter["score"],

            "" if not counter
            else "|".join(
                counter["strategies"]
            ),

            "" if not counter
            else f"{counter['adverse_move']:.8f}",

            "" if not counter
            else f"{counter['volatility']:.8f}",

            "" if not counter
            else f"{counter['consistency']:.4f}",

        ])

        self.file.flush()


    # ========================================================
    # PROCESS LIVE QUOTE
    # ========================================================

    def process_quote(
        self,
        timestamp,
        price
    ):

        self.quotes.append({

            "timestamp":
                timestamp,

            "price":
                price,
        })

        # ----------------------------------------------------
        # Keep enough history for all indicators.
        # ----------------------------------------------------

        cutoff = (
            timestamp - 60.0
        )

        while (
            self.quotes
            and
            self.quotes[0]["timestamp"]
            < cutoff
        ):

            self.quotes.popleft()

        # ----------------------------------------------------
        # EXISTING TRADE
        # ----------------------------------------------------

        if self.active_trade:

            trade = self.active_trade

            # ------------------------------------------------
            # t = 10
            # Counter is checked exactly once.
            # ------------------------------------------------

            counter_target = (
                trade["entry_timestamp"]
                + COUNTER_TRIGGER
            )

            if (
                not trade["counter_checked"]
                and timestamp >= counter_target
            ):

                self.attempt_counter()

            # ------------------------------------------------
            # Counter expiry
            # ------------------------------------------------

            counter = trade.get(
                "counter"
            )

            if (
                counter is not None
                and "result" not in counter
                and timestamp
                >= counter["expiry_timestamp"]
            ):

                self.settle_counter(
                    price
                )

            # ------------------------------------------------
            # Original expiry
            # ------------------------------------------------

            if (
                timestamp
                >= trade["expiry_timestamp"]
            ):

                self.settle_original(
                    price
                )

                self.write_trade()

                self.active_trade = None

            return

        # ----------------------------------------------------
        # NO ACTIVE TRADE
        #
        # Look for new 15s signal.
        # ----------------------------------------------------

        signal = (
            self.generate_trade_signal()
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

        original_total = (
            self.wins
            + self.losses
            + self.ties
        )

        decided = (
            self.wins
            + self.losses
        )

        win_rate = (

            self.wins / decided

            if decided

            else 0.0
        )

        print()
        print("=" * 70)
        print("PAPER TRADER V4 SUMMARY")
        print("=" * 70)

        print(
            f"Pair:             {PAIR}"
        )

        print(
            f"Signals:          "
            f"{self.signal_count}"
        )

        print(
            f"Original trades:  "
            f"{original_total}"
        )

        print(
            f"Original wins:    "
            f"{self.wins}"
        )

        print(
            f"Original losses:  "
            f"{self.losses}"
        )

        print(
            f"Original ties:    "
            f"{self.ties}"
        )

        print(
            f"Original winrate: "
            f"{win_rate:.2%}"
        )

        print()

        print(
            f"Counters:         "
            f"{self.counter_count}"
        )

        print(
            f"Counter wins:     "
            f"{self.counter_wins}"
        )

        print(
            f"Counter losses:   "
            f"{self.counter_losses}"
        )

        print()

        print(
            f"Original P/L:     "
            f"{self.original_pnl:+.2f}"
        )

        print(
            f"Counter P/L:      "
            f"{self.counter_pnl:+.2f}"
        )

        print(
            f"Combined P/L:     "
            f"{self.total_pnl:+.2f}"
        )

        print()

        print(
            "Minimum agreement:"
            f" {MIN_AGREEMENT}/8"
        )

        print(
            "Counter agreement:"
            f" {COUNTER_MIN_AGREEMENT}/8"
        )

        print()

        print(
            "LIVE EXECUTION:   DISABLED"
        )

        print(
            "PAPER TRADING:    ENABLED"
        )

        print(
            f"CSV:              {CSV_PATH}"
        )

        print("=" * 70)


# ============================================================
# MAIN
# ============================================================

def main():

    trader = PaperTraderV4()

    print()
    print("=" * 70)
    print("15-SECOND V4 LIVE PAPER TRADER")
    print("=" * 70)

    print()
    print(
        f"Pair:              {PAIR}"
    )

    print(
        f"Main expiry:       {TRADE_DURATION:.0f}s"
    )

    print(
        f"Counter check:     t={COUNTER_TRIGGER:.0f}s"
    )

    print(
        f"Counter expiry:    {COUNTER_DURATION:.0f}s"
    )

    print(
        f"Strategy count:    {TOTAL_STRATEGIES}"
    )

    print(
        f"Trade approval:    "
        f"{MIN_AGREEMENT}/{TOTAL_STRATEGIES}"
    )

    print()
    print(
        "COUNTER:"
    )

    print(
        "  Only when original trade is losing"
    )

    print(
        "  Checked once at t=10"
    )

    print(
        "  5-second opposing trade"
    )

    print(
        "  Separate from strategy approval"
    )

    print()
    print(
        "LIVE EXECUTION: DISABLED"
    )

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
        # WEBSOCKET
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
            "Paper trader is running."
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
                "Stopping V4..."
            )

        finally:

            trader.summary()

            trader.file.flush()
            trader.file.close()

            context.close()

    print()
    print("=" * 70)
    print("V4 PAPER TRADING COMPLETE")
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