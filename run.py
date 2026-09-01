import csv
import json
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
# PAPER TRADE CONFIGURATION
# ============================================================

TRADE_DURATION = 15.0

# Counter is evaluated after 10 seconds.
COUNTER_CHECK_TIME = 10.0

# Counter has 5 seconds remaining.
COUNTER_DURATION = 5.0

PAYOUT = 0.85

# IMPORTANT:
# This program DOES NOT click trade buttons.
LIVE_EXECUTION = False


# ============================================================
# NORMAL ENSEMBLE
# ============================================================

MIN_ENSEMBLE_SCORE = 4
MIN_AGREEMENT = 4

MIN_DIRECTION_CONSISTENCY = 0.60


# ============================================================
# MOMENTUM
# ============================================================

WINDOW_1S = 1.0
WINDOW_3S = 3.0
WINDOW_5S = 5.0
WINDOW_10S = 10.0

MIN_MOMENTUM_3S = 0.03
MIN_MOMENTUM_5S = 0.04

MAX_MOMENTUM_3S = 0.30


# ============================================================
# VOLATILITY
# ============================================================

MIN_VOLATILITY = 0.005
MAX_VOLATILITY = 0.30

COUNTER_MAX_VOLATILITY = 0.20


# ============================================================
# MOVING AVERAGE
# ============================================================

MA_FAST = 3
MA_SLOW = 8


# ============================================================
# RSI
# ============================================================

RSI_PERIOD = 7

RSI_OVERSOLD = 30
RSI_OVERBOUGHT = 70


# ============================================================
# BREAKOUT
# ============================================================

BREAKOUT_LOOKBACK = 10

BREAKOUT_TOLERANCE = 0.01


# ============================================================
# MEAN REVERSION
# ============================================================

REVERSION_LOOKBACK = 10

REVERSION_DISTANCE = 0.08


# ============================================================
# PRICE ACTION
# ============================================================

PRICE_ACTION_WINDOW = 5


# ============================================================
# TRIPLE / MONOTONIC MODE
# ============================================================

ENABLE_TRIPLE_MODE = True

# The graph must remain monotonic over this period.
TRIPLE_LOOKBACK = 5.0

# Prevent microscopic movement from triggering triple mode.
TRIPLE_MIN_MOVEMENT = 0.10

# Require enough observations.
TRIPLE_MIN_TICKS = 10

# Conceptual stake.
NORMAL_STAKE = 1.0

TRIPLE_STAKE = 3.0


# ============================================================
# CSV
# ============================================================

SESSION_TIME = datetime.now().strftime(
    "%Y%m%d_%H%M%S"
)

CSV_PATH = (
    DATA_DIR
    / f"ensemble_detour_{PAIR}_{SESSION_TIME}.csv"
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
# TRADER
# ============================================================

class EnsembleDetourTrader:

    def __init__(self):

        self.quotes = deque()

        self.active_trade = None

        self.trade_id = 0

        self.signal_count = 0

        # ----------------------------------------------------
        # Normal statistics
        # ----------------------------------------------------

        self.original_wins = 0
        self.original_losses = 0

        self.original_pnl = 0.0

        # ----------------------------------------------------
        # Counter statistics
        # ----------------------------------------------------

        self.counter_placed = 0

        self.counter_wins = 0
        self.counter_losses = 0

        self.counter_pnl = 0.0

        # ----------------------------------------------------
        # Triple statistics
        # ----------------------------------------------------

        self.triple_trades = 0

        self.triple_wins = 0
        self.triple_losses = 0

        self.triple_pnl = 0.0

        # ----------------------------------------------------
        # Combined
        # ----------------------------------------------------

        self.total_pnl = 0.0

        # ----------------------------------------------------
        # CSV
        # ----------------------------------------------------

        self.file = open(
            CSV_PATH,
            "w",
            newline="",
            encoding="utf-8"
        )

        self.writer = csv.writer(self.file)

        self.writer.writerow([

            # Trade
            "trade_id",

            "direction",

            "entry_timestamp",
            "entry_price",

            "expiry_timestamp",
            "expiry_price",

            "stake_multiplier",

            "trade_mode",

            # Original
            "original_result",
            "original_pnl",

            # Ensemble
            "ensemble_score",
            "buy_score",
            "sell_score",
            "agreement",

            # Momentum
            "momentum_1s",
            "momentum_3s",
            "momentum_5s",
            "momentum_10s",

            "acceleration",

            # Volatility
            "volatility",

            "direction_consistency",

            # Moving averages
            "ma_fast",
            "ma_slow",

            # RSI
            "rsi",

            # Individual strategies
            "momentum_signal",
            "breakout_signal",
            "breakout_retest_signal",
            "mean_reversion_signal",
            "rsi_signal",
            "moving_average_signal",
            "sar_signal",
            "divergence_signal",
            "price_action_signal",

            # Triple
            "triple_mode",

            "monotonic_ticks",
            "monotonic_movement",
            "monotonic_consistency",

            # Counter
            "counter_checked",

            "counter_placed",

            "counter_reason",

            "counter_direction",

            "counter_entry_timestamp",
            "counter_entry_price",

            "counter_expiry_timestamp",
            "counter_expiry_price",

            "counter_result",
            "counter_pnl",

            # Combined
            "combined_pnl",

        ])

        self.file.flush()


    # ========================================================
    # PRICE HISTORY
    # ========================================================

    def prices(self):

        return [
            q["price"]
            for q in self.quotes
        ]


    # ========================================================
    # PRICE BEFORE
    # ========================================================

    def price_before(self, target_timestamp):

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

        previous = recent[0]["price"]

        for q in recent[1:]:

            change = (
                q["price"]
                - previous
            )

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
    # MOVING AVERAGE
    # ========================================================

    def moving_average(self, period):

        prices = self.prices()

        if len(prices) < period:
            return None

        values = prices[-period:]

        return (
            sum(values)
            / len(values)
        )


    # ========================================================
    # RSI
    # ========================================================

    def calculate_rsi(self):

        prices = self.prices()

        if len(prices) < RSI_PERIOD + 1:
            return None

        recent = prices[
            -(RSI_PERIOD + 1):
        ]

        gains = []
        losses = []

        for i in range(1, len(recent)):

            change = (
                recent[i]
                - recent[i - 1]
            )

            if change > 0:

                gains.append(change)
                losses.append(0)

            else:

                gains.append(0)
                losses.append(
                    abs(change)
                )

        average_gain = (
            sum(gains)
            / RSI_PERIOD
        )

        average_loss = (
            sum(losses)
            / RSI_PERIOD
        )

        if average_loss == 0:

            return 100.0

        rs = (
            average_gain
            / average_loss
        )

        return (
            100
            - (
                100
                / (1 + rs)
            )
        )


    # ========================================================
    # MOMENTUM STRATEGY
    # ========================================================

    def momentum_signal(self, now):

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

            return "NONE"

        acceleration = (
            m1
            - (m3 / 3.0)
        )

        if abs(m3) > MAX_MOMENTUM_3S:

            return "NONE"

        if (
            m3 >= MIN_MOMENTUM_3S
            and m5 >= MIN_MOMENTUM_5S
            and m1 > 0
            and m10 > 0
            and acceleration > 0
        ):

            return "BUY"

        if (
            m3 <= -MIN_MOMENTUM_3S
            and m5 <= -MIN_MOMENTUM_5S
            and m1 < 0
            and m10 < 0
            and acceleration < 0
        ):

            return "SELL"

        return "NONE"


    # ========================================================
    # BREAKOUT
    # ========================================================

    def breakout_signal(self):

        prices = self.prices()

        if len(prices) < (
            BREAKOUT_LOOKBACK + 1
        ):

            return "NONE"

        previous = prices[
            -(BREAKOUT_LOOKBACK + 1):-1
        ]

        current = prices[-1]

        resistance = max(previous)

        support = min(previous)

        if (
            current
            > resistance + BREAKOUT_TOLERANCE
        ):

            return "BUY"

        if (
            current
            < support - BREAKOUT_TOLERANCE
        ):

            return "SELL"

        return "NONE"


    # ========================================================
    # BREAKOUT RETEST
    # ========================================================

    def breakout_retest_signal(self):

        prices = self.prices()

        if len(prices) < 15:
            return "NONE"

        current = prices[-1]

        previous = prices[-6:-1]

        resistance = max(previous)

        support = min(previous)

        if (
            prices[-5] > resistance
            and current <= prices[-5]
            and current
            > resistance - BREAKOUT_TOLERANCE
        ):

            return "BUY"

        if (
            prices[-5] < support
            and current >= prices[-5]
            and current
            < support + BREAKOUT_TOLERANCE
        ):

            return "SELL"

        return "NONE"


    # ========================================================
    # MEAN REVERSION
    # ========================================================

    def mean_reversion_signal(self):

        prices = self.prices()

        if len(prices) < REVERSION_LOOKBACK:
            return "NONE"

        recent = prices[
            -REVERSION_LOOKBACK:
        ]

        mean = (
            sum(recent)
            / len(recent)
        )

        current = prices[-1]

        distance = (
            current
            - mean
        )

        if distance >= REVERSION_DISTANCE:

            return "SELL"

        if distance <= -REVERSION_DISTANCE:

            return "BUY"

        return "NONE"


    # ========================================================
    # RSI SIGNAL
    # ========================================================

    def rsi_signal(self):

        rsi = self.calculate_rsi()

        if rsi is None:
            return "NONE"

        if rsi <= RSI_OVERSOLD:

            return "BUY"

        if rsi >= RSI_OVERBOUGHT:

            return "SELL"

        return "NONE"


    # ========================================================
    # MOVING AVERAGE SIGNAL
    # ========================================================

    def moving_average_signal(self):

        fast = self.moving_average(
            MA_FAST
        )

        slow = self.moving_average(
            MA_SLOW
        )

        if fast is None or slow is None:

            return "NONE"

        if fast > slow:

            return "BUY"

        if fast < slow:

            return "SELL"

        return "NONE"


    # ========================================================
    # PARABOLIC-SAR-STYLE TICK SIGNAL
    # ========================================================

    def sar_signal(self):

        prices = self.prices()

        if len(prices) < 12:
            return "NONE"

        early = prices[-12:-6]

        late = prices[-3:]

        early_average = (
            sum(early)
            / len(early)
        )

        late_average = (
            sum(late)
            / len(late)
        )

        if late_average > early_average:

            return "BUY"

        if late_average < early_average:

            return "SELL"

        return "NONE"


    # ========================================================
    # DIVERGENCE
    # ========================================================

    def divergence_signal(self):

        prices = self.prices()

        if len(prices) < 12:
            return "NONE"

        first = prices[-10:-5]

        second = prices[-5:]

        first_move = (
            first[-1]
            - first[0]
        )

        second_move = (
            second[-1]
            - second[0]
        )

        # Falling price but selling pressure weakening.
        if (
            first_move < 0
            and second_move < 0
            and second_move > first_move
        ):

            return "BUY"

        # Rising price but buying pressure weakening.
        if (
            first_move > 0
            and second_move > 0
            and second_move < first_move
        ):

            return "SELL"

        return "NONE"


    # ========================================================
    # PRICE ACTION
    # ========================================================

    def price_action_signal(self):

        prices = self.prices()

        if len(prices) < (
            PRICE_ACTION_WINDOW + 1
        ):

            return "NONE"

        recent = prices[
            -(PRICE_ACTION_WINDOW + 1):
        ]

        changes = []

        for i in range(1, len(recent)):

            changes.append(
                recent[i]
                - recent[i - 1]
            )

        positive = sum(
            1 for x in changes
            if x > 0
        )

        negative = sum(
            1 for x in changes
            if x < 0
        )

        if positive >= (
            PRICE_ACTION_WINDOW - 1
        ):

            return "BUY"

        if negative >= (
            PRICE_ACTION_WINDOW - 1
        ):

            return "SELL"

        return "NONE"


    # ========================================================
    # STRICT MONOTONIC DETECTOR
    #
    # This is the gate for 3x stake mode.
    #
    # One reversal => TRIPLE MODE REJECTED.
    # ========================================================

    def monotonic_signal(self, now):

        cutoff = (
            now
            - TRIPLE_LOOKBACK
        )

        recent = [

            q for q in self.quotes

            if q["timestamp"] >= cutoff
        ]

        if len(recent) < TRIPLE_MIN_TICKS:

            return None

        positive = 0
        negative = 0
        zero = 0

        for i in range(1, len(recent)):

            change = (
                recent[i]["price"]
                - recent[i - 1]["price"]
            )

            if change > 0:

                positive += 1

            elif change < 0:

                negative += 1

            else:

                zero += 1

        moving = (
            positive
            + negative
        )

        if moving == 0:

            return None

        # ----------------------------------------------------
        # ABSOLUTE MONOTONIC REQUIREMENT
        # ----------------------------------------------------

        if positive > 0 and negative == 0:

            direction = "BUY"

        elif negative > 0 and positive == 0:

            direction = "SELL"

        else:

            # Any reversal kills triple mode.
            return None

        first_price = (
            recent[0]["price"]
        )

        last_price = (
            recent[-1]["price"]
        )

        movement = abs(
            last_price
            - first_price
        )

        if movement < TRIPLE_MIN_MOVEMENT:

            return None

        return {

            "direction": direction,

            "ticks": len(recent),

            "positive_ticks": positive,

            "negative_ticks": negative,

            "zero_ticks": zero,

            "movement": movement,

            "consistency": 1.0,

        }


    # ========================================================
    # TRIPLE MODE GATE
    # ========================================================

    def triple_mode_check(
        self,
        now,
        strategy_signals
    ):

        if not ENABLE_TRIPLE_MODE:

            return None

        monotonic = (
            self.monotonic_signal(now)
        )

        if monotonic is None:

            return None

        direction = (
            monotonic["direction"]
        )

        # ----------------------------------------------------
        # Trend-following strategies must agree.
        #
        # Mean reversion and RSI are excluded because they
        # intentionally attempt to fade extreme movement.
        # ----------------------------------------------------

        trend_signals = [

            strategy_signals["momentum"],

            strategy_signals["breakout"],

            strategy_signals["breakout_retest"],

            strategy_signals["moving_average"],

            strategy_signals["sar"],

            strategy_signals["price_action"],

        ]

        # Every trend strategy must explicitly agree.
        for signal in trend_signals:

            if signal != direction:

                return None

        # ----------------------------------------------------
        # Perfect consistency
        # ----------------------------------------------------

        consistency = (
            self.direction_consistency(
                direction,
                now
            )
        )

        if consistency != 1.0:

            return None

        # ----------------------------------------------------
        # Momentum must agree.
        # ----------------------------------------------------

        if (
            strategy_signals["momentum"]
            != direction
        ):

            return None

        # ----------------------------------------------------
        # Volatility must be reasonable.
        # ----------------------------------------------------

        volatility = self.volatility()

        if volatility is None:

            return None

        if (
            volatility < MIN_VOLATILITY
            or volatility > MAX_VOLATILITY
        ):

            return None

        # ----------------------------------------------------
        # TRIPLE APPROVED
        # ----------------------------------------------------

        return {

            "direction": direction,

            "ticks":
                monotonic["ticks"],

            "movement":
                monotonic["movement"],

            "consistency":
                monotonic["consistency"],

        }


    # ========================================================
    # GENERATE SIGNAL
    # ========================================================

    def generate_signal(self):

        if len(self.quotes) < 20:

            return None

        now = (
            self.quotes[-1]["timestamp"]
        )

        current_price = (
            self.quotes[-1]["price"]
        )

        # ----------------------------------------------------
        # Volatility
        # ----------------------------------------------------

        volatility = self.volatility()

        if volatility is None:

            return None

        if (
            volatility < MIN_VOLATILITY
            or volatility > MAX_VOLATILITY
        ):

            return None

        # ----------------------------------------------------
        # Strategy signals
        # ----------------------------------------------------

        momentum = (
            self.momentum_signal(now)
        )

        breakout = (
            self.breakout_signal()
        )

        breakout_retest = (
            self.breakout_retest_signal()
        )

        mean_reversion = (
            self.mean_reversion_signal()
        )

        rsi = (
            self.rsi_signal()
        )

        moving_average = (
            self.moving_average_signal()
        )

        sar = (
            self.sar_signal()
        )

        divergence = (
            self.divergence_signal()
        )

        price_action = (
            self.price_action_signal()
        )

        strategy_signals = {

            "momentum":
                momentum,

            "breakout":
                breakout,

            "breakout_retest":
                breakout_retest,

            "mean_reversion":
                mean_reversion,

            "rsi":
                rsi,

            "moving_average":
                moving_average,

            "sar":
                sar,

            "divergence":
                divergence,

            "price_action":
                price_action,

        }

        # ----------------------------------------------------
        # Ensemble score
        # ----------------------------------------------------

        all_signals = list(
            strategy_signals.values()
        )

        buy_score = sum(
            1
            for s in all_signals
            if s == "BUY"
        )

        sell_score = sum(
            1
            for s in all_signals
            if s == "SELL"
        )

        if buy_score > sell_score:

            direction = "BUY"
            score = buy_score

        elif sell_score > buy_score:

            direction = "SELL"
            score = sell_score

        else:

            return None

        if score < MIN_ENSEMBLE_SCORE:

            return None

        agreement = sum(
            1
            for s in all_signals
            if s == direction
        )

        if agreement < MIN_AGREEMENT:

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
            < MIN_DIRECTION_CONSISTENCY
        ):

            return None

        # ----------------------------------------------------
        # Momentum values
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
            - (m3 / 3.0)
        )

        # ----------------------------------------------------
        # Triple mode
        # ----------------------------------------------------

        triple = (
            self.triple_mode_check(
                now,
                strategy_signals
            )
        )

        if triple is not None:

            # Triple direction MUST equal normal ensemble
            # direction.
            if (
                triple["direction"]
                != direction
            ):

                triple = None

        triple_mode = (
            triple is not None
        )

        # ----------------------------------------------------
        # Trade mode
        # ----------------------------------------------------

        if triple_mode:

            trade_mode = "TRIPLE"

            stake_multiplier = (
                TRIPLE_STAKE
            )

        else:

            trade_mode = "NORMAL"

            stake_multiplier = (
                NORMAL_STAKE
            )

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

            "ensemble_score":
                score,

            "buy_score":
                buy_score,

            "sell_score":
                sell_score,

            "agreement":
                agreement,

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

            "consistency":
                consistency,

            "ma_fast":
                self.moving_average(MA_FAST),

            "ma_slow":
                self.moving_average(MA_SLOW),

            "rsi":
                self.calculate_rsi(),

            "momentum_signal":
                momentum,

            "breakout_signal":
                breakout,

            "breakout_retest_signal":
                breakout_retest,

            "mean_reversion_signal":
                mean_reversion,

            "rsi_signal":
                rsi,

            "moving_average_signal":
                moving_average,

            "sar_signal":
                sar,

            "divergence_signal":
                divergence,

            "price_action_signal":
                price_action,

            "triple_mode":
                triple_mode,

            "stake_multiplier":
                stake_multiplier,

            "trade_mode":
                trade_mode,

            "monotonic_ticks":
                (
                    triple["ticks"]
                    if triple
                    else 0
                ),

            "monotonic_movement":
                (
                    triple["movement"]
                    if triple
                    else 0.0
                ),

            "monotonic_consistency":
                (
                    triple["consistency"]
                    if triple
                    else 0.0
                ),

        }


    # ========================================================
    # START TRADE
    # ========================================================

    def start_trade(self, signal):

        self.trade_id += 1

        self.signal_count += 1

        if signal["triple_mode"]:

            self.triple_trades += 1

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
                (
                    signal["timestamp"]
                    + TRADE_DURATION
                ),

            "stake_multiplier":
                signal["stake_multiplier"],

            "trade_mode":
                signal["trade_mode"],

            # -------------------------------
            # Triple
            # -------------------------------

            "triple_mode":
                signal["triple_mode"],

            "monotonic_ticks":
                signal["monotonic_ticks"],

            "monotonic_movement":
                signal["monotonic_movement"],

            "monotonic_consistency":
                signal["monotonic_consistency"],

            # -------------------------------
            # Features
            # -------------------------------

            "ensemble_score":
                signal["ensemble_score"],

            "buy_score":
                signal["buy_score"],

            "sell_score":
                signal["sell_score"],

            "agreement":
                signal["agreement"],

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

            "ma_fast":
                signal["ma_fast"],

            "ma_slow":
                signal["ma_slow"],

            "rsi":
                signal["rsi"],

            "momentum_signal":
                signal["momentum_signal"],

            "breakout_signal":
                signal["breakout_signal"],

            "breakout_retest_signal":
                signal["breakout_retest_signal"],

            "mean_reversion_signal":
                signal["mean_reversion_signal"],

            "rsi_signal":
                signal["rsi_signal"],

            "moving_average_signal":
                signal["moving_average_signal"],

            "sar_signal":
                signal["sar_signal"],

            "divergence_signal":
                signal["divergence_signal"],

            "price_action_signal":
                signal["price_action_signal"],

            # -------------------------------
            # Counter
            # -------------------------------

            "counter_checked":
                False,

            "counter_placed":
                False,

            "counter_reason":
                "",

            "counter_direction":
                None,

            "counter_entry_timestamp":
                None,

            "counter_entry_price":
                None,

            "counter_expiry_timestamp":
                None,

            "counter_expiry_price":
                None,

            "counter_result":
                "NONE",

            "counter_pnl":
                0.0,
        }

        print()
        print("=" * 75)

        if signal["triple_mode"]:

            print(
                f"[TRIPLE TRADE #{self.trade_id}]"
            )

        else:

            print(
                f"[TRADE #{self.trade_id}]"
            )

        print("=" * 75)

        print(
            f"Direction:        "
            f"{signal['direction']}"
        )

        print(
            f"Entry:            "
            f"{signal['price']:.4f}"
        )

        print(
            f"Mode:             "
            f"{signal['trade_mode']}"
        )

        print(
            f"Stake multiplier: "
            f"{signal['stake_multiplier']:.0f}x"
        )

        print(
            f"Ensemble:         "
            f"{signal['ensemble_score']}"
        )

        print(
            f"BUY score:        "
            f"{signal['buy_score']}"
        )

        print(
            f"SELL score:       "
            f"{signal['sell_score']}"
        )

        print(
            f"Agreement:        "
            f"{signal['agreement']}"
        )

        print(
            f"Consistency:      "
            f"{signal['consistency']:.2%}"
        )

        print(
            f"RSI:              "
            f"{signal['rsi']:.2f}"
            if signal["rsi"] is not None
            else "RSI:              N/A"
        )

        print(
            f"Momentum 1s:      "
            f"{signal['m1']:+.5f}"
        )

        print(
            f"Momentum 3s:      "
            f"{signal['m3']:+.5f}"
        )

        print(
            f"Momentum 5s:      "
            f"{signal['m5']:+.5f}"
        )

        print(
            f"Momentum 10s:     "
            f"{signal['m10']:+.5f}"
        )

        print(
            f"Volatility:       "
            f"{signal['volatility']:.5f}"
        )

        if signal["triple_mode"]:

            print()
            print(
                "!!! STRICT MONOTONIC MODE !!!"
            )

            print(
                f"Monotonic ticks:  "
                f"{signal['monotonic_ticks']}"
            )

            print(
                f"Movement:         "
                f"{signal['monotonic_movement']:.5f}"
            )

            print(
                "Consistency:      100%"
            )

            print(
                "Paper stake:      3x"
            )

            print(
                f"Potential WIN:    "
                f"+{3 * PAYOUT:.2f}"
            )

            print(
                "Potential LOSS:   -3.00"
            )

        print()
        print(
            f"Expiry:           "
            f"{signal['timestamp'] + TRADE_DURATION:.3f}"
        )

        print()
        print(
            "[PAPER ONLY] No UI button clicked."
        )


    # ========================================================
    # COUNTER
    # ========================================================

    def evaluate_counter(
        self,
        timestamp,
        current_price
    ):

        trade = self.active_trade

        if trade is None:
            return

        if trade["counter_checked"]:
            return

        trade["counter_checked"] = True

        original_direction = (
            trade["direction"]
        )

        original_entry = (
            trade["entry_price"]
        )

        volatility = (
            self.volatility()
        )

        m1 = self.momentum(
            timestamp,
            WINDOW_1S
        )

        m3 = self.momentum(
            timestamp,
            WINDOW_3S
        )

        m5 = self.momentum(
            timestamp,
            WINDOW_5S
        )

        # ----------------------------------------------------
        # Validate data
        # ----------------------------------------------------

        if (
            volatility is None
            or m1 is None
            or m3 is None
            or m5 is None
        ):

            trade["counter_reason"] = (
                "INSUFFICIENT_DATA"
            )

            return

        # ----------------------------------------------------
        # Volatility safety
        # ----------------------------------------------------

        if volatility > COUNTER_MAX_VOLATILITY:

            trade["counter_reason"] = (
                "UNSTABLE"
            )

            print(
                f"[COUNTER] "
                f"NO - volatility too high"
            )

            return

        # ----------------------------------------------------
        # Original losing?
        # ----------------------------------------------------

        if original_direction == "BUY":

            losing = (
                current_price
                < original_entry
            )

        else:

            losing = (
                current_price
                > original_entry
            )

        if not losing:

            trade["counter_reason"] = (
                "ORIGINAL_NOT_LOSING"
            )

            print(
                "[COUNTER] "
                "NO - original position not losing"
            )

            return

        # ----------------------------------------------------
        # Is original recovering?
        # ----------------------------------------------------

        recovering = False

        if original_direction == "BUY":

            if (
                m1 > 0
                and m3 > 0
                and m5 > 0
            ):

                recovering = True

        else:

            if (
                m1 < 0
                and m3 < 0
                and m5 < 0
            ):

                recovering = True

        if recovering:

            trade["counter_reason"] = (
                "ORIGINAL_RECOVERING"
            )

            print(
                "[COUNTER] "
                "NO - original recovering"
            )

            return

        # ----------------------------------------------------
        # Counter direction
        # ----------------------------------------------------

        if original_direction == "BUY":

            counter_direction = "SELL"

        else:

            counter_direction = "BUY"

        # ----------------------------------------------------
        # Counter confirmation
        # ----------------------------------------------------

        if counter_direction == "SELL":

            confirmed = (
                m1 < 0
                and m3 < 0
            )

        else:

            confirmed = (
                m1 > 0
                and m3 > 0
            )

        if not confirmed:

            trade["counter_reason"] = (
                "NO_CLEAR_REVERSAL"
            )

            print(
                "[COUNTER] "
                "NO - no clear opposing momentum"
            )

            return

        # ----------------------------------------------------
        # PLACE PAPER COUNTER
        # ----------------------------------------------------

        trade["counter_placed"] = True

        trade["counter_direction"] = (
            counter_direction
        )

        trade["counter_entry_timestamp"] = (
            timestamp
        )

        trade["counter_entry_price"] = (
            current_price
        )

        trade["counter_expiry_timestamp"] = (
            timestamp
            + COUNTER_DURATION
        )

        trade["counter_reason"] = (
            "LOSING_POSITION_WITH_CONFIRMED_OPPOSING_MOMENTUM"
        )

        self.counter_placed += 1

        print()
        print(">>> DETOUR COUNTER <<<")

        print(
            f"Original:       "
            f"{original_direction}"
        )

        print(
            f"Original entry: "
            f"{original_entry:.4f}"
        )

        print(
            f"Current:        "
            f"{current_price:.4f}"
        )

        print(
            f"Counter:        "
            f"{counter_direction}"
        )

        print(
            f"Counter entry:  "
            f"{current_price:.4f}"
        )

        print(
            "Duration:       5s"
        )

        print(
            "Reason:         "
            f"{trade['counter_reason']}"
        )

        print(
            "[PAPER ONLY] Counter not executed."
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

        stake = (
            trade["stake_multiplier"]
        )

        # ----------------------------------------------------
        # Original result
        # ----------------------------------------------------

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

            original_result = "WIN"

            original_pnl = (
                PAYOUT
                * stake
            )

            self.original_wins += 1

        else:

            original_result = "LOSS"

            original_pnl = (
                -1.0
                * stake
            )

            self.original_losses += 1

        self.original_pnl += (
            original_pnl
        )

        # ----------------------------------------------------
        # Triple statistics
        # ----------------------------------------------------

        if trade["triple_mode"]:

            self.triple_pnl += (
                original_pnl
            )

            if won:

                self.triple_wins += 1

            else:

                self.triple_losses += 1

        # ----------------------------------------------------
        # Counter
        # ----------------------------------------------------

        counter_result = "NONE"

        counter_pnl = 0.0

        counter_expiry_price = None

        if trade["counter_placed"]:

            counter_direction = (
                trade["counter_direction"]
            )

            counter_entry = (
                trade["counter_entry_price"]
            )

            counter_expiry_price = (
                expiry_price
            )

            if counter_direction == "BUY":

                counter_won = (
                    counter_expiry_price
                    > counter_entry
                )

            else:

                counter_won = (
                    counter_expiry_price
                    < counter_entry
                )

            if counter_won:

                counter_result = "WIN"

                counter_pnl = PAYOUT

                self.counter_wins += 1

            else:

                counter_result = "LOSS"

                counter_pnl = -1.0

                self.counter_losses += 1

            self.counter_pnl += (
                counter_pnl
            )

        # ----------------------------------------------------
        # Combined
        # ----------------------------------------------------

        combined_pnl = (
            original_pnl
            + counter_pnl
        )

        self.total_pnl += (
            combined_pnl
        )

        # ----------------------------------------------------
        # CSV
        # ----------------------------------------------------

        self.writer.writerow([

            trade["trade_id"],

            direction,

            f"{trade['entry_timestamp']:.3f}",

            f"{entry_price:.4f}",

            f"{trade['expiry_timestamp']:.3f}",

            f"{expiry_price:.4f}",

            f"{stake:.1f}",

            trade["trade_mode"],

            original_result,

            f"{original_pnl:.2f}",

            trade["ensemble_score"],

            trade["buy_score"],

            trade["sell_score"],

            trade["agreement"],

            f"{trade['m1']:.6f}",

            f"{trade['m3']:.6f}",

            f"{trade['m5']:.6f}",

            f"{trade['m10']:.6f}",

            f"{trade['acceleration']:.6f}",

            f"{trade['volatility']:.6f}",

            f"{trade['consistency']:.4f}",

            (
                f"{trade['ma_fast']:.6f}"
                if trade["ma_fast"] is not None
                else ""
            ),

            (
                f"{trade['ma_slow']:.6f}"
                if trade["ma_slow"] is not None
                else ""
            ),

            (
                f"{trade['rsi']:.4f}"
                if trade["rsi"] is not None
                else ""
            ),

            trade["momentum_signal"],

            trade["breakout_signal"],

            trade["breakout_retest_signal"],

            trade["mean_reversion_signal"],

            trade["rsi_signal"],

            trade["moving_average_signal"],

            trade["sar_signal"],

            trade["divergence_signal"],

            trade["price_action_signal"],

            trade["triple_mode"],

            trade["monotonic_ticks"],

            f"{trade['monotonic_movement']:.6f}",

            f"{trade['monotonic_consistency']:.4f}",

            trade["counter_checked"],

            trade["counter_placed"],

            trade["counter_reason"],

            (
                trade["counter_direction"]
                if trade["counter_direction"]
                else ""
            ),

            (
                f"{trade['counter_entry_timestamp']:.3f}"
                if trade["counter_entry_timestamp"]
                is not None
                else ""
            ),

            (
                f"{trade['counter_entry_price']:.4f}"
                if trade["counter_entry_price"]
                is not None
                else ""
            ),

            (
                f"{trade['counter_expiry_timestamp']:.3f}"
                if trade["counter_expiry_timestamp"]
                is not None
                else ""
            ),

            (
                f"{counter_expiry_price:.4f}"
                if counter_expiry_price is not None
                else ""
            ),

            counter_result,

            f"{counter_pnl:.2f}",

            f"{combined_pnl:.2f}",

        ])

        self.file.flush()

        # ----------------------------------------------------
        # Console
        # ----------------------------------------------------

        print()
        print("-" * 75)

        print(
            f"[RESULT #{trade['trade_id']}]"
        )

        print(
            f"Original: "
            f"{original_result} "
            f"{original_pnl:+.2f}"
        )

        if trade["triple_mode"]:

            print(
                "Mode:     TRIPLE 3x"
            )

        if trade["counter_placed"]:

            print(
                f"Counter:  "
                f"{counter_result} "
                f"{counter_pnl:+.2f}"
            )

        else:

            print(
                "Counter:  NOT PLACED"
            )

        print(
            f"Combined: "
            f"{combined_pnl:+.2f}"
        )

        print(
            f"Session:  "
            f"{self.total_pnl:+.2f}"
        )

        print("-" * 75)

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
        # Keep 60 seconds
        # ----------------------------------------------------

        cutoff = (
            timestamp
            - 60.0
        )

        while (
            self.quotes
            and self.quotes[0]["timestamp"]
            < cutoff
        ):

            self.quotes.popleft()

        # ----------------------------------------------------
        # Existing trade
        # ----------------------------------------------------

        if self.active_trade:

            trade = self.active_trade

            # -----------------------------------------------
            # Counter at +10s
            # -----------------------------------------------

            counter_time = (
                trade["entry_timestamp"]
                + COUNTER_CHECK_TIME
            )

            if (
                not trade["counter_checked"]
                and timestamp >= counter_time
            ):

                self.evaluate_counter(
                    timestamp,
                    price
                )

            # -----------------------------------------------
            # Expiry at +15s
            # -----------------------------------------------

            if (
                timestamp
                >= trade["expiry_timestamp"]
            ):

                self.complete_trade(
                    price
                )

            return

        # ----------------------------------------------------
        # Generate new signal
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

        original_total = (
            self.original_wins
            + self.original_losses
        )

        counter_total = (
            self.counter_wins
            + self.counter_losses
        )

        original_win_rate = (

            self.original_wins
            / original_total

            if original_total

            else 0
        )

        counter_win_rate = (

            self.counter_wins
            / counter_total

            if counter_total

            else 0
        )

        triple_total = (
            self.triple_wins
            + self.triple_losses
        )

        triple_win_rate = (

            self.triple_wins
            / triple_total

            if triple_total

            else 0
        )

        print()
        print("=" * 75)
        print("ENSEMBLE + DETOUR PAPER TRADER")
        print("=" * 75)

        print()

        print(
            f"Signals:             "
            f"{self.signal_count}"
        )

        print()

        print("NORMAL / ORIGINAL")
        print("-" * 40)

        print(
            f"Trades:              "
            f"{original_total}"
        )

        print(
            f"Wins:                "
            f"{self.original_wins}"
        )

        print(
            f"Losses:              "
            f"{self.original_losses}"
        )

        print(
            f"Win rate:            "
            f"{original_win_rate:.2%}"
        )

        print(
            f"P/L:                 "
            f"{self.original_pnl:+.2f}"
        )

        print()

        print("TRIPLE MODE")
        print("-" * 40)

        print(
            f"Trades:              "
            f"{self.triple_trades}"
        )

        print(
            f"Wins:                "
            f"{self.triple_wins}"
        )

        print(
            f"Losses:              "
            f"{self.triple_losses}"
        )

        print(
            f"Win rate:            "
            f"{triple_win_rate:.2%}"
        )

        print(
            f"P/L:                 "
            f"{self.triple_pnl:+.2f}"
        )

        print()

        print("COUNTER / DETOUR")
        print("-" * 40)

        print(
            f"Placed:              "
            f"{self.counter_placed}"
        )

        print(
            f"Wins:                "
            f"{self.counter_wins}"
        )

        print(
            f"Losses:              "
            f"{self.counter_losses}"
        )

        print(
            f"Win rate:            "
            f"{counter_win_rate:.2%}"
        )

        print(
            f"P/L:                 "
            f"{self.counter_pnl:+.2f}"
        )

        print()

        print("COMBINED")
        print("-" * 40)

        print(
            f"Total P/L:            "
            f"{self.total_pnl:+.2f}"
        )

        print()

        print(
            "Normal break-even:    "
            "54.05%"
        )

        print(
            "Triple WIN payout:    "
            f"+{3 * PAYOUT:.2f}"
        )

        print(
            "Triple LOSS:          -3.00"
        )

        print()

        print(
            "LIVE EXECUTION:      DISABLED"
        )

        print()

        print(
            f"Dataset:              "
            f"{CSV_PATH}"
        )

        print("=" * 75)


# ============================================================
# MAIN
# ============================================================

def main():

    trader = EnsembleDetourTrader()

    print()
    print("=" * 75)
    print("15-SECOND ENSEMBLE + DETOUR + TRIPLE PAPER TRADER")
    print("=" * 75)

    print()

    print(
        f"Pair:                 {PAIR}"
    )

    print(
        f"Original duration:    "
        f"{TRADE_DURATION}s"
    )

    print(
        f"Counter check:        "
        f"+{COUNTER_CHECK_TIME}s"
    )

    print(
        f"Counter duration:     "
        f"{COUNTER_DURATION}s"
    )

    print(
        f"Payout:               "
        f"{PAYOUT:.0%}"
    )

    print()

    print("STRATEGIES")
    print("-" * 40)

    print("Momentum")
    print("Breakout")
    print("Breakout + Retest")
    print("Mean Reversion")
    print("RSI")
    print("Moving Average")
    print("Parabolic-SAR-style trend")
    print("Momentum Divergence")
    print("Price Action")
    print("Volatility Filter")

    print()

    print("ENSEMBLE")
    print("-" * 40)

    print(
        f"Minimum score:        "
        f"{MIN_ENSEMBLE_SCORE}"
    )

    print(
        f"Minimum agreement:    "
        f"{MIN_AGREEMENT}"
    )

    print()

    print("DETOUR")
    print("-" * 40)

    print(
        "Check:                +10s"
    )

    print(
        "Counter duration:     5s"
    )

    print(
        "Only while losing:    YES"
    )

    print(
        "Recovering:           NO COUNTER"
    )

    print(
        "Unstable:             NO COUNTER"
    )

    print()

    print("TRIPLE MODE")
    print("-" * 40)

    print(
        "Strict monotonic:     REQUIRED"
    )

    print(
        "Reversals allowed:    0"
    )

    print(
        "Minimum movement:     "
        f"{TRIPLE_MIN_MOVEMENT}"
    )

    print(
        "Minimum ticks:        "
        f"{TRIPLE_MIN_TICKS}"
    )

    print(
        "Stake:                3x"
    )

    print(
        "Entries:              1"
    )

    print(
        "Entry price:          SAME"
    )

    print()

    print(
        "LIVE EXECUTION:       DISABLED"
    )

    print(
        "All trades are PAPER ONLY."
    )

    print()

    print(
        f"CSV:                  "
        f"{CSV_PATH}"
    )

    print("=" * 75)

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
            "Paper trading only."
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
    print("=" * 75)
    print("PAPER TRADING COMPLETE")
    print("=" * 75)

    print(
        f"Dataset: {CSV_PATH}"
    )

    print("=" * 75)


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":

    main()