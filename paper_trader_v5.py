"""
paper_trader_v5.py

LIVE PORTAL PAPER TRADER
------------------------

Paper trading only. NO broker/order API is used.

Pipeline:

    OlympTrade WebSocket
            |
            v
        Live ticks
            |
            v
       1-second bars
            |
            v
      Technical indicators
            |
            v
       8 strategies
            |
            v
       >= 4 agreement
            |
            v
       V5 quality filter
            |
            v
        15s trade
            |
          t=10s
            |
      Original losing?
        /          \
      NO            YES
      |              |
    nothing     Counter checks
                     |
                  5s counter

Counter is NOT a voting strategy.

PAPER TRADING ONLY.
"""

import csv
import json
import time
from datetime import datetime
from pathlib import Path
from collections import deque
from dataclasses import dataclass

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

BREAK_EVEN = 1.0 / (1.0 + PAYOUT)


# ============================================================
# ENTRY CONFIGURATION
# ============================================================

# Minimum number of agreeing strategies.

MIN_AGREEMENT = 4


# V5 requires the winning side to have a meaningful lead.

MIN_VOTE_ADVANTAGE = 2


# Do not trade if the market is too quiet.

MIN_VOLATILITY = 0.000001


# Do not trade if the market is extremely unstable.

MAX_VOLATILITY = 0.0015


# Minimum normalized momentum.

MIN_MOMENTUM_SCORE = 0.15


# Minimum directional consistency.

MIN_DIRECTION_CONSISTENCY = 0.60


# Don't chase enormous one-second movements.

MAX_SINGLE_MOVE = 0.0015


# Cooldown between completed trades.

COOLDOWN = 1.0


# ============================================================
# COUNTER CONFIGURATION
# ============================================================

COUNTER_ENABLED = True

# Original trade must be genuinely losing at t=10.

COUNTER_REQUIRE_LOSING = True

# Minimum adverse movement.

# This is intentionally much smaller than the old 0.05%
# threshold because the historical data showed that
# 10-second movements are usually much smaller.

COUNTER_MIN_ADVERSE_FRACTION = 0.000005


# Counter market must not be too unstable.

COUNTER_MAX_VOLATILITY = 0.0015


# Counter must have directional consistency.

COUNTER_MIN_CONSISTENCY = 0.60


# Counter must have at least this many strategy votes
# for the opposite direction.

COUNTER_MIN_AGREEMENT = 2


# ============================================================
# SESSION CSV
# ============================================================

SESSION_TIME = datetime.now().strftime("%Y%m%d_%H%M%S")

CSV_PATH = (
    DATA_DIR
    / f"paper_trades_v5_{PAIR}_{SESSION_TIME}.csv"
)


# ============================================================
# DATA STRUCTURES
# ============================================================

@dataclass
class Signal:

    strategy: str

    direction: int

    reason: str


# direction:
#
# +1 = BUY
# -1 = SELL
#  0 = NONE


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
# INDICATOR FUNCTIONS
# ============================================================

def safe_div(a, b):

    if isinstance(a, pd.Series):

        b = pd.Series(
            b,
            index=a.index
        )

        return (
            a.astype(float)
            .div(
                b.where(
                    b.abs() > 1e-12
                )
            )
            .replace(
                [np.inf, -np.inf],
                np.nan
            )
            .fillna(0)
        )

    return np.divide(
        np.asarray(a, dtype=float),
        np.asarray(b, dtype=float),
        out=np.zeros_like(
            np.asarray(a, dtype=float)
        ),
        where=np.abs(
            np.asarray(b, dtype=float)
        ) > 1e-12
    )


# ------------------------------------------------------------
# EMA
# ------------------------------------------------------------

def ema(series, period):

    return series.ewm(
        span=period,
        adjust=False,
        min_periods=period
    ).mean()


# ------------------------------------------------------------
# SMA
# ------------------------------------------------------------

def sma(series, period):

    return series.rolling(
        period,
        min_periods=period
    ).mean()


# ------------------------------------------------------------
# WMA
# ------------------------------------------------------------

def wma(series, period):

    weights = np.arange(
        1,
        period + 1,
        dtype=float
    )

    return series.rolling(
        period,
        min_periods=period
    ).apply(
        lambda x:
        np.dot(x, weights)
        / weights.sum(),
        raw=True
    )


# ------------------------------------------------------------
# RSI
# ------------------------------------------------------------

def rsi(series, period=14):

    delta = series.diff()

    gain = delta.clip(
        lower=0
    )

    loss = -delta.clip(
        upper=0
    )

    avg_gain = gain.ewm(
        alpha=1 / period,
        adjust=False,
        min_periods=period
    ).mean()

    avg_loss = loss.ewm(
        alpha=1 / period,
        adjust=False,
        min_periods=period
    ).mean()

    rs = safe_div(
        avg_gain,
        avg_loss
    )

    result = (
        100
        - 100 / (1 + rs)
    )

    return result.fillna(50)


# ------------------------------------------------------------
# STOCHASTIC
# ------------------------------------------------------------

def stochastic(
    high,
    low,
    close,
    period=8
):

    lowest = low.rolling(
        period,
        min_periods=period
    ).min()

    highest = high.rolling(
        period,
        min_periods=period
    ).max()

    k = (
        100
        * safe_div(
            close - lowest,
            highest - lowest
        )
    )

    d = k.rolling(
        3,
        min_periods=3
    ).mean()

    return k, d


# ------------------------------------------------------------
# TRUE RANGE
# ------------------------------------------------------------

def true_range(df):

    previous_close = (
        df["close"].shift(1)
    )

    return pd.concat(
        [

            df["high"]
            - df["low"],

            (
                df["high"]
                - previous_close
            ).abs(),

            (
                df["low"]
                - previous_close
            ).abs(),

        ],
        axis=1
    ).max(axis=1)


# ------------------------------------------------------------
# ATR
# ------------------------------------------------------------

def atr(df, period=7):

    return true_range(
        df
    ).rolling(
        period,
        min_periods=period
    ).mean()


# ------------------------------------------------------------
# ADX
# ------------------------------------------------------------

def adx(df, period=7):

    high = df["high"]
    low = df["low"]

    up_move = high.diff()

    down_move = -low.diff()

    plus_dm = pd.Series(
        np.where(
            (
                (up_move > down_move)
                & (up_move > 0)
            ),
            up_move,
            0.0
        ),
        index=df.index
    )

    minus_dm = pd.Series(
        np.where(
            (
                (down_move > up_move)
                & (down_move > 0)
            ),
            down_move,
            0.0
        ),
        index=df.index
    )

    tr = true_range(df)

    atr_value = tr.ewm(
        alpha=1 / period,
        adjust=False,
        min_periods=period
    ).mean()

    plus_smoothed = plus_dm.ewm(
        alpha=1 / period,
        adjust=False,
        min_periods=period
    ).mean()

    minus_smoothed = minus_dm.ewm(
        alpha=1 / period,
        adjust=False,
        min_periods=period
    ).mean()

    plus_di = (
        100
        * safe_div(
            plus_smoothed,
            atr_value
        )
    )

    minus_di = (
        100
        * safe_div(
            minus_smoothed,
            atr_value
        )
    )

    denominator = (
        plus_di
        + minus_di
    )

    dx = pd.Series(
        np.where(
            denominator > 1e-12,
            (
                100
                * (
                    plus_di
                    - minus_di
                ).abs()
                / denominator
            ),
            0
        ),
        index=df.index
    )

    adx_value = dx.ewm(
        alpha=1 / period,
        adjust=False,
        min_periods=period
    ).mean()

    return (
        adx_value,
        plus_di,
        minus_di
    )


# ------------------------------------------------------------
# PARABOLIC SAR
# ------------------------------------------------------------

def parabolic_sar(
    df,
    step=0.02,
    max_step=0.2
):

    high = df["high"].to_numpy(
        dtype=float
    )

    low = df["low"].to_numpy(
        dtype=float
    )

    psar = np.zeros(
        len(df),
        dtype=float
    )

    if len(df) == 0:

        return pd.Series(
            psar,
            index=df.index
        )

    bullish = True

    acceleration = step

    extreme = high[0]

    psar[0] = low[0]

    for i in range(
        1,
        len(df)
    ):

        previous = psar[i - 1]

        psar[i] = (
            previous
            + acceleration
            * (extreme - previous)
        )

        if bullish:

            if i >= 2:

                psar[i] = min(
                    psar[i],
                    low[i - 1],
                    low[i - 2]
                )

            else:

                psar[i] = min(
                    psar[i],
                    low[i - 1]
                )

            if low[i] < psar[i]:

                bullish = False

                psar[i] = extreme

                extreme = low[i]

                acceleration = step

            elif high[i] > extreme:

                extreme = high[i]

                acceleration = min(
                    max_step,
                    acceleration + step
                )

        else:

            if i >= 2:

                psar[i] = max(
                    psar[i],
                    high[i - 1],
                    high[i - 2]
                )

            else:

                psar[i] = max(
                    psar[i],
                    high[i - 1]
                )

            if high[i] > psar[i]:

                bullish = True

                psar[i] = extreme

                extreme = high[i]

                acceleration = step

            elif low[i] < extreme:

                extreme = low[i]

                acceleration = min(
                    max_step,
                    acceleration + step
                )

    return pd.Series(
        psar,
        index=df.index
    )


# ------------------------------------------------------------
# SUPERTREND
# ------------------------------------------------------------

def supertrend(
    df,
    period=7,
    multiplier=2.0
):

    atr_value = atr(
        df,
        period
    )

    hl2 = (
        df["high"]
        + df["low"]
    ) / 2

    upper = (
        hl2
        + multiplier * atr_value
    )

    lower = (
        hl2
        - multiplier * atr_value
    )

    final_upper = upper.copy()
    final_lower = lower.copy()

    direction = pd.Series(
        0,
        index=df.index,
        dtype=int
    )

    result = pd.Series(
        np.nan,
        index=df.index
    )

    for i in range(
        1,
        len(df)
    ):

        if not pd.isna(
            final_upper.iloc[i - 1]
        ):

            if (
                upper.iloc[i]
                < final_upper.iloc[i - 1]
                or
                df["close"].iloc[i - 1]
                > final_upper.iloc[i - 1]
            ):

                final_upper.iloc[i] = (
                    upper.iloc[i]
                )

            else:

                final_upper.iloc[i] = (
                    final_upper.iloc[i - 1]
                )

        if not pd.isna(
            final_lower.iloc[i - 1]
        ):

            if (
                lower.iloc[i]
                > final_lower.iloc[i - 1]
                or
                df["close"].iloc[i - 1]
                < final_lower.iloc[i - 1]
            ):

                final_lower.iloc[i] = (
                    lower.iloc[i]
                )

            else:

                final_lower.iloc[i] = (
                    final_lower.iloc[i - 1]
                )

        if direction.iloc[i - 1] <= 0:

            if (
                df["close"].iloc[i]
                > final_upper.iloc[i]
            ):

                direction.iloc[i] = 1

            else:

                direction.iloc[i] = -1

        else:

            if (
                df["close"].iloc[i]
                < final_lower.iloc[i]
            ):

                direction.iloc[i] = -1

            else:

                direction.iloc[i] = 1

        result.iloc[i] = (
            final_lower.iloc[i]
            if direction.iloc[i] == 1
            else final_upper.iloc[i]
        )

    return result, direction


# ============================================================
# BAR ENGINE
# ============================================================

class BarEngine:

    def __init__(self):

        self.current_second = None

        self.open = None
        self.high = None
        self.low = None
        self.close = None

        self.bars = deque(
            maxlen=120
        )


    def process(
        self,
        timestamp,
        price
    ):

        second = int(
            timestamp
        )

        completed = None

        if (
            self.current_second
            is not None
            and second != self.current_second
        ):

            completed = {

                "timestamp":
                    float(
                        self.current_second + 1
                    ),

                "open":
                    self.open,

                "high":
                    self.high,

                "low":
                    self.low,

                "close":
                    self.close,

            }

            self.bars.append(
                completed
            )

            self.open = None
            self.high = None
            self.low = None
            self.close = None

        if (
            self.current_second
            != second
        ):

            self.current_second = second

            self.open = price
            self.high = price
            self.low = price
            self.close = price

        else:

            self.high = max(
                self.high,
                price
            )

            self.low = min(
                self.low,
                price
            )

            self.close = price

        return completed


    def dataframe(self):

        if not self.bars:

            return pd.DataFrame()

        return pd.DataFrame(
            list(self.bars)
        )


# ============================================================
# INDICATOR ENGINE
# ============================================================

def calculate_indicators(
    bars
):

    df = bars.copy()

    close = df["close"]
    high = df["high"]
    low = df["low"]

    # --------------------------------------------------------
    # Momentum
    # --------------------------------------------------------

    for n in [
        1,
        2,
        3,
        5,
        10
    ]:

        df[
            f"ret_{n}"
        ] = close.pct_change(n)

    df["acceleration"] = (
        df["ret_1"]
        - df["ret_3"] / 3.0
    )

    df["volatility"] = (
        df["ret_1"]
        .rolling(
            10,
            min_periods=5
        )
        .std()
    )

    # --------------------------------------------------------
    # WMA
    # --------------------------------------------------------

    df["wma5"] = wma(
        close,
        5
    )

    df["wma20"] = wma(
        close,
        20
    )

    # --------------------------------------------------------
    # ADX
    # --------------------------------------------------------

    (
        df["adx"],
        df["plus_di"],
        df["minus_di"]
    ) = adx(
        df,
        7
    )

    # --------------------------------------------------------
    # EMA
    # --------------------------------------------------------

    df["ema_fast"] = ema(
        close,
        12
    )

    df["ema_slow"] = ema(
        close,
        24
    )

    # --------------------------------------------------------
    # Stochastic
    # --------------------------------------------------------

    (
        df["stoch_k"],
        df["stoch_d"]
    ) = stochastic(
        high,
        low,
        close,
        8
    )

    # --------------------------------------------------------
    # Bulls / Bears
    # --------------------------------------------------------

    ema11 = ema(
        close,
        11
    )

    df["bulls"] = (
        high - ema11
    )

    df["bears"] = (
        low - ema11
    )

    # --------------------------------------------------------
    # PSAR
    # --------------------------------------------------------

    df["psar"] = parabolic_sar(
        df
    )

    # --------------------------------------------------------
    # ATR
    # --------------------------------------------------------

    df["atr"] = atr(
        df,
        7
    )

    # --------------------------------------------------------
    # Supertrend
    # --------------------------------------------------------

    (
        df["supertrend"],
        df["super_dir"]
    ) = supertrend(
        df,
        7,
        2.0
    )

    # --------------------------------------------------------
    # Alligator
    # --------------------------------------------------------

    df["jaw"] = (
        sma(close, 13)
        .shift(8)
    )

    df["teeth"] = (
        sma(close, 8)
        .shift(5)
    )

    df["lips"] = (
        sma(close, 5)
        .shift(3)
    )

    # --------------------------------------------------------
    # Awesome Oscillator
    # --------------------------------------------------------

    median = (
        high + low
    ) / 2

    df["ao"] = (
        sma(median, 5)
        - sma(median, 13)
    )

    # --------------------------------------------------------
    # MACD
    # --------------------------------------------------------

    df["macd_fast"] = ema(
        close,
        6
    )

    df["macd_slow"] = ema(
        close,
        13
    )

    df["macd"] = (
        df["macd_fast"]
        - df["macd_slow"]
    )

    df["macd_signal"] = ema(
        df["macd"],
        4
    )

    df["macd_hist"] = (
        df["macd"]
        - df["macd_signal"]
    )

    # --------------------------------------------------------
    # Williams %R
    # --------------------------------------------------------

    hh = high.rolling(
        8,
        min_periods=8
    ).max()

    ll = low.rolling(
        8,
        min_periods=8
    ).min()

    df["willr"] = (
        -100
        * safe_div(
            hh - close,
            hh - ll
        )
    )

    # --------------------------------------------------------
    # RSI
    # --------------------------------------------------------

    df["rsi"] = rsi(
        close,
        7
    )

    # --------------------------------------------------------
    # Heikin Ashi
    # --------------------------------------------------------

    ha_close = (
        df["open"]
        + high
        + low
        + close
    ) / 4

    ha_open = pd.Series(
        np.nan,
        index=df.index
    )

    if len(df):

        ha_open.iloc[0] = (
            df["open"].iloc[0]
            + close.iloc[0]
        ) / 2

        for i in range(
            1,
            len(df)
        ):

            ha_open.iloc[i] = (
                ha_open.iloc[i - 1]
                + ha_close.iloc[i - 1]
            ) / 2

    df["ha_open"] = ha_open

    df["ha_close"] = ha_close

    df["ha_green"] = (
        ha_close > ha_open
    )

    return df


# ============================================================
# STRATEGY 1
# MOUNTAIN STREAM
# ============================================================

def strategy_mountain(df):

    if len(df) < 3:
        return 0, ""

    r = df.iloc[-1]
    p = df.iloc[-2]

    buy = (

        r.close > r.wma5

        and r.plus_di
        > r.minus_di

        and r.plus_di
        > p.plus_di

        and r.minus_di
        < p.minus_di

        and r.adx > 15

    )

    sell = (

        r.close < r.wma5

        and r.minus_di
        > r.plus_di

        and r.minus_di
        > p.minus_di

        and r.plus_di
        < p.plus_di

        and r.adx > 15

    )

    if buy:

        return 1, "WMA +DI/-DI bullish"

    if sell:

        return -1, "WMA +DI/-DI bearish"

    return 0, ""


# ============================================================
# STRATEGY 2
# EMA + STOCHASTIC
# ============================================================

def strategy_ema_stoch(df):

    r = df.iloc[-1]

    buy = (

        r.close > r.ema_fast

        and r.ema_fast
        > r.ema_slow

        and r.stoch_k < 35

        and r.stoch_k
        > r.stoch_d

    )

    sell = (

        r.close < r.ema_fast

        and r.ema_fast
        < r.ema_slow

        and r.stoch_k > 65

        and r.stoch_k
        < r.stoch_d

    )

    if buy:

        return 1, "EMA bullish + stochastic recovery"

    if sell:

        return -1, "EMA bearish + stochastic rejection"

    return 0, ""


# ============================================================
# STRATEGY 3
# BULLS / BEARS + PSAR
# ============================================================

def strategy_psar(df):

    if len(df) < 2:
        return 0, ""

    r = df.iloc[-1]
    p = df.iloc[-2]

    buy = (

        r.close > r.psar

        and r.bulls > 0
        and r.bears > 0

        and r.bulls > p.bulls
        and r.bears > p.bears

    )

    sell = (

        r.close < r.psar

        and r.bulls < 0
        and r.bears < 0

        and r.bulls < p.bulls
        and r.bears < p.bears

    )

    if buy:

        return 1, "PSAR + Bulls/Bears bullish"

    if sell:

        return -1, "PSAR + Bulls/Bears bearish"

    return 0, ""


# ============================================================
# STRATEGY 4
# SUPERTREND
# ============================================================

def strategy_supertrend(df):

    if len(df) < 2:
        return 0, ""

    r = df.iloc[-1]
    p = df.iloc[-2]

    if (
        r.super_dir == 1
        and p.super_dir == -1
    ):

        return 1, "Supertrend bullish flip"

    if (
        r.super_dir == -1
        and p.super_dir == 1
    ):

        return -1, "Supertrend bearish flip"

    if (
        r.super_dir == 1
        and r.ret_5 > 0
    ):

        return 1, "Supertrend bullish momentum"

    if (
        r.super_dir == -1
        and r.ret_5 < 0
    ):

        return -1, "Supertrend bearish momentum"

    return 0, ""


# ============================================================
# STRATEGY 5
# ALLIGATOR + AO
# ============================================================

def strategy_alligator(df):

    if len(df) < 2:
        return 0, ""

    r = df.iloc[-1]
    p = df.iloc[-2]

    buy = (

        r.lips
        > r.teeth
        > r.jaw

        and r.ao > 0

        and r.ao > p.ao

    )

    sell = (

        r.lips
        < r.teeth
        < r.jaw

        and r.ao < 0

        and r.ao < p.ao

    )

    if buy:

        return 1, "Alligator bullish + AO"

    if sell:

        return -1, "Alligator bearish + AO"

    return 0, ""


# ============================================================
# STRATEGY 6
# SAFARI
# MACD + WILLIAMS %R
# ============================================================

def strategy_safari(df):

    if len(df) < 2:
        return 0, ""

    r = df.iloc[-1]
    p = df.iloc[-2]

    buy = (

        r.willr > -50

        and r.willr > p.willr

        and r.macd > 0

        and r.macd_hist > 0

        and r.macd_hist > p.macd_hist

    )

    sell = (

        r.willr < -50

        and r.willr < p.willr

        and r.macd < 0

        and r.macd_hist < 0

        and r.macd_hist < p.macd_hist

    )

    if buy:

        return 1, "Williams + MACD bullish"

    if sell:

        return -1, "Williams + MACD bearish"

    return 0, ""


# ============================================================
# STRATEGY 7
# HEIKIN ASHI + STOCH + MACD
# ============================================================

def strategy_heikin(df):

    if len(df) < 3:
        return 0, ""

    r = df.iloc[-1]
    p = df.iloc[-2]

    buy = (

        r.ha_green
        and not p.ha_green

        and r.stoch_k > 20
        and p.stoch_k <= 20

        and r.macd > 0
        and p.macd <= 0

    )

    sell = (

        not r.ha_green
        and p.ha_green

        and r.stoch_k < 80
        and p.stoch_k >= 80

        and r.macd < 0
        and p.macd >= 0

    )

    if buy:

        return 1, "Heikin + stochastic + MACD bullish"

    if sell:

        return -1, "Heikin + stochastic + MACD bearish"

    return 0, ""


# ============================================================
# STRATEGY 8
# MICROSTRUCTURE
# ============================================================

def strategy_microstructure(df):

    r = df.iloc[-1]

    bullish = (

        r.ret_1 > 0
        and r.ret_3 > 0
        and r.ret_5 > 0

        and r.acceleration >= 0

        and r.rsi >= 50

    )

    bearish = (

        r.ret_1 < 0
        and r.ret_3 < 0
        and r.ret_5 < 0

        and r.acceleration <= 0

        and r.rsi <= 50

    )

    if bullish:

        return 1, "short-term bullish momentum"

    if bearish:

        return -1, "short-term bearish momentum"

    return 0, ""


# ============================================================
# STRATEGY COLLECTION
# ============================================================

STRATEGIES = [

    (
        "mountain_stream",
        strategy_mountain
    ),

    (
        "ema_stochastic",
        strategy_ema_stoch
    ),

    (
        "bulls_bears_psar",
        strategy_psar
    ),

    (
        "supertrend",
        strategy_supertrend
    ),

    (
        "alligator_ao",
        strategy_alligator
    ),

    (
        "safari",
        strategy_safari
    ),

    (
        "heikin_stoch_macd",
        strategy_heikin
    ),

    (
        "microstructure",
        strategy_microstructure
    ),

]


# ============================================================
# STRATEGY VOTING
# ============================================================

def get_strategy_votes(df):

    signals = []

    for name, function in STRATEGIES:

        try:

            direction, reason = (
                function(df)
            )

        except Exception:

            direction = 0
            reason = ""

        if direction != 0:

            signals.append(
                Signal(
                    strategy=name,
                    direction=direction,
                    reason=reason
                )
            )

    return signals


# ============================================================
# DIRECTION CONSISTENCY
# ============================================================

def calculate_consistency(
    df,
    direction
):

    if len(df) < 6:

        return 0.0

    recent = (
        df["ret_1"]
        .tail(8)
        .dropna()
    )

    if len(recent) < 5:

        return 0.0

    if direction == 1:

        return float(
            (recent > 0).mean()
        )

    return float(
        (recent < 0).mean()
    )


# ============================================================
# V5 QUALITY FILTER
# ============================================================

def evaluate_quality(
    df,
    direction,
    signals
):

    if len(df) < 30:

        return False, "not enough history"

    r = df.iloc[-1]

    buy_votes = sum(
        s.direction == 1
        for s in signals
    )

    sell_votes = sum(
        s.direction == -1
        for s in signals
    )

    score = (
        buy_votes
        if direction == 1
        else sell_votes
    )

    opposite = (
        sell_votes
        if direction == 1
        else buy_votes
    )

    # --------------------------------------------------------
    # Agreement
    # --------------------------------------------------------

    if score < MIN_AGREEMENT:

        return False, "less than 4 strategies"

    # --------------------------------------------------------
    # Vote advantage
    # --------------------------------------------------------

    if (
        score - opposite
        < MIN_VOTE_ADVANTAGE
    ):

        return False, "weak vote advantage"

    # --------------------------------------------------------
    # Volatility
    # --------------------------------------------------------

    volatility = r.volatility

    if pd.isna(volatility):

        return False, "volatility unavailable"

    if volatility < MIN_VOLATILITY:

        return False, "market too quiet"

    if volatility > MAX_VOLATILITY:

        return False, "market too unstable"

    # --------------------------------------------------------
    # Direction consistency
    # --------------------------------------------------------

    consistency = (
        calculate_consistency(
            df,
            direction
        )
    )

    if (
        consistency
        < MIN_DIRECTION_CONSISTENCY
    ):

        return False, "poor direction consistency"

    # --------------------------------------------------------
    # Momentum
    # --------------------------------------------------------

    ret5 = r.ret_5

    if pd.isna(ret5):

        return False, "5s momentum unavailable"

    momentum_score = (
        abs(ret5)
        / max(
            volatility,
            1e-12
        )
    )

    if (
        momentum_score
        < MIN_MOMENTUM_SCORE
    ):

        return False, "weak normalized momentum"

    # --------------------------------------------------------
    # Direction must agree with momentum
    # --------------------------------------------------------

    if direction == 1 and ret5 <= 0:

        return False, "votes bullish but momentum bearish"

    if direction == -1 and ret5 >= 0:

        return False, "votes bearish but momentum bullish"

    # --------------------------------------------------------
    # Don't chase a massive one-second spike
    # --------------------------------------------------------

    if abs(r.ret_1) > MAX_SINGLE_MOVE:

        return False, "single tick/bar movement too large"

    return True, "V5 quality passed"


# ============================================================
# SIGNAL GENERATION
# ============================================================

def generate_signal(df):

    signals = get_strategy_votes(
        df
    )

    if not signals:

        return None

    buy_votes = sum(
        s.direction == 1
        for s in signals
    )

    sell_votes = sum(
        s.direction == -1
        for s in signals
    )

    if (
        buy_votes >= MIN_AGREEMENT
        and buy_votes > sell_votes
    ):

        direction = 1

    elif (
        sell_votes >= MIN_AGREEMENT
        and sell_votes > buy_votes
    ):

        direction = -1

    else:

        return None

    passed, reason = evaluate_quality(
        df,
        direction,
        signals
    )

    if not passed:

        return None

    r = df.iloc[-1]

    return {

        "direction":
            direction,

        "timestamp":
            float(r.timestamp),

        "price":
            float(r.close),

        "signals":
            signals,

        "buy_votes":
            buy_votes,

        "sell_votes":
            sell_votes,

        "consistency":
            calculate_consistency(
                df,
                direction
            ),

        "volatility":
            float(r.volatility),

        "momentum":
            float(r.ret_5),

        "reason":
            reason,

    }


# ============================================================
# PAPER TRADER
# ============================================================

class PaperTrader:

    def __init__(self):

        self.quotes = deque(
            maxlen=5000
        )

        self.bar_engine = (
            BarEngine()
        )

        self.active_trade = None

        self.trade_id = 0

        self.cooldown_until = 0.0

        # ----------------------------------------------------
        # Statistics
        # ----------------------------------------------------

        self.signals = 0

        self.trades = 0

        self.wins = 0

        self.losses = 0

        self.ties = 0

        self.total_pnl = 0.0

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

            "parent_trade_id",

            "direction",

            "entry_timestamp",
            "entry_price",

            "expiry_timestamp",
            "expiry_price",

            "result",
            "pnl",

            "buy_votes",
            "sell_votes",

            "strategy_score",

            "strategies",

            "consistency",

            "volatility",

            "momentum",

            "counter_triggered",

            "original_entry",

            "original_price_at_10s",

            "combined_pnl",

        ])

        self.file.flush()


    # ========================================================
    # ADD QUOTE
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
        # Complete old trade
        # ----------------------------------------------------

        if self.active_trade:

            if (
                timestamp
                >= self.active_trade[
                    "expiry_timestamp"
                ]
            ):

                self.complete_trade(
                    timestamp,
                    price
                )

                return

            # ------------------------------------------------
            # Counter check at t=10
            # ------------------------------------------------

            if (
                COUNTER_ENABLED
                and not self.active_trade[
                    "counter_checked"
                ]
                and timestamp
                >= self.active_trade[
                    "counter_timestamp"
                ]
            ):

                self.active_trade[
                    "counter_checked"
                ] = True

                self.evaluate_counter(
                    timestamp,
                    price
                )

            return

        # ----------------------------------------------------
        # Cooldown
        # ----------------------------------------------------

        if (
            timestamp
            < self.cooldown_until
        ):

            return

        # ----------------------------------------------------
        # Need completed bars
        # ----------------------------------------------------

        completed = (
            self.bar_engine.process(
                timestamp,
                price
            )
        )

        if completed is None:

            return

        bars = (
            self.bar_engine.dataframe()
        )

        if len(bars) < 35:

            return

        bars = (
            calculate_indicators(
                bars
            )
        )

        signal = generate_signal(
            bars
        )

        if signal is None:

            return

        self.start_trade(
            signal
        )


    # ========================================================
    # START ORIGINAL TRADE
    # ========================================================

    def start_trade(
        self,
        signal
    ):

        self.trade_id += 1

        self.signals += 1

        direction = (
            signal["direction"]
        )

        direction_name = (
            "BUY"
            if direction == 1
            else "SELL"
        )

        strategies = [
            s.strategy
            for s in signal["signals"]
            if s.direction == direction
        ]

        self.active_trade = {

            "trade_id":
                self.trade_id,

            "direction":
                direction,

            "entry_timestamp":
                signal["timestamp"],

            "entry_price":
                signal["price"],

            "expiry_timestamp":
                signal["timestamp"]
                + TRADE_DURATION,

            "counter_timestamp":
                signal["timestamp"]
                + COUNTER_TRIGGER,

            "counter_checked":
                False,

            "counter_triggered":
                False,

            "counter_pnl":
                0.0,

            "buy_votes":
                signal["buy_votes"],

            "sell_votes":
                signal["sell_votes"],

            "strategy_score":
                len(strategies),

            "strategies":
                "|".join(
                    strategies
                ),

            "consistency":
                signal["consistency"],

            "volatility":
                signal["volatility"],

            "momentum":
                signal["momentum"],

        }

        print()
        print("=" * 70)

        print(
            f"[V5 TRADE #{self.trade_id}] "
            f"{direction_name}"
        )

        print(
            f"Entry:       "
            f"{signal['price']:.6f}"
        )

        print(
            f"Votes:       "
            f"BUY={signal['buy_votes']} "
            f"SELL={signal['sell_votes']}"
        )

        print(
            f"Agreement:   "
            f"{len(strategies)}"
        )

        print(
            f"Momentum:    "
            f"{signal['momentum']:+.8f}"
        )

        print(
            f"Volatility:  "
            f"{signal['volatility']:.8f}"
        )

        print(
            f"Consistency: "
            f"{signal['consistency']:.2%}"
        )

        print(
            f"Expiry:      "
            f"{signal['timestamp'] + TRADE_DURATION:.3f}"
        )

        print(
            f"Counter:     "
            f"CHECK AT +{COUNTER_TRIGGER:.0f}s"
        )

        print(
            "[PAPER ONLY]"
        )

        print("=" * 70)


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

        original_direction = (
            trade["direction"]
        )

        entry_price = (
            trade["entry_price"]
        )

        # ----------------------------------------------------
        # Is original trade actually losing?
        # ----------------------------------------------------

        if original_direction == 1:

            losing = (
                current_price
                < entry_price
            )

        else:

            losing = (
                current_price
                > entry_price
            )

        print()
        print(
            f"[COUNTER CHECK] "
            f"#{trade['trade_id']}"
        )

        print(
            f"Original entry: "
            f"{entry_price:.6f}"
        )

        print(
            f"Price @ 10s:    "
            f"{current_price:.6f}"
        )

        if not losing:

            print(
                "NO COUNTER: "
                "original trade is not losing."
            )

            return

        # ----------------------------------------------------
        # Adverse movement
        # ----------------------------------------------------

        adverse_fraction = (
            abs(
                current_price
                - entry_price
            )
            / max(
                abs(entry_price),
                1e-12
            )
        )

        if (
            adverse_fraction
            < COUNTER_MIN_ADVERSE_FRACTION
        ):

            print(
                "NO COUNTER: "
                "adverse movement too small."
            )

            return

        # ----------------------------------------------------
        # Build current indicators
        # ----------------------------------------------------

        bars = (
            self.bar_engine.dataframe()
        )

        if len(bars) < 35:

            print(
                "NO COUNTER: "
                "insufficient history."
            )

            return

        bars = calculate_indicators(
            bars
        )

        r = bars.iloc[-1]

        volatility = r.volatility

        if pd.isna(volatility):

            print(
                "NO COUNTER: "
                "volatility unavailable."
            )

            return

        if (
            volatility
            > COUNTER_MAX_VOLATILITY
        ):

            print(
                "NO COUNTER: "
                "market too unstable."
            )

            return

        # ----------------------------------------------------
        # Counter direction
        # ----------------------------------------------------

        counter_direction = (
            -original_direction
        )

        consistency = (
            calculate_consistency(
                bars,
                counter_direction
            )
        )

        if (
            consistency
            < COUNTER_MIN_CONSISTENCY
        ):

            print(
                "NO COUNTER: "
                f"consistency={consistency:.2%}"
            )

            return

        # ----------------------------------------------------
        # Get strategy votes
        # ----------------------------------------------------

        signals = get_strategy_votes(
            bars
        )

        counter_votes = [
            s
            for s in signals
            if s.direction
            == counter_direction
        ]

        counter_score = len(
            counter_votes
        )

        if (
            counter_score
            < COUNTER_MIN_AGREEMENT
        ):

            print(
                "NO COUNTER: "
                f"only {counter_score} opposite votes."
            )

            return

        # ----------------------------------------------------
        # Counter accepted
        # ----------------------------------------------------

        counter_direction_name = (
            "BUY"
            if counter_direction == 1
            else "SELL"
        )

        counter_expiry = (
            timestamp
            + COUNTER_DURATION
        )

        counter_entry = (
            current_price
        )

        trade["counter_triggered"] = True

        self.counter_count += 1

        print()
        print(
            f"[COUNTER #{trade['trade_id']}] "
            f"{counter_direction_name}"
        )

        print(
            f"Entry:       "
            f"{counter_entry:.6f}"
        )

        print(
            f"Votes:       "
            f"{counter_score}"
        )

        print(
            f"Consistency: "
            f"{consistency:.2%}"
        )

        print(
            f"Expiry:      "
            f"{counter_expiry:.3f}"
        )

        print(
            "[PAPER ONLY]"
        )

        # ----------------------------------------------------
        # Store counter
        # ----------------------------------------------------

        trade["counter"] = {

            "direction":
                counter_direction,

            "entry_timestamp":
                timestamp,

            "entry_price":
                counter_entry,

            "expiry_timestamp":
                counter_expiry,

            "score":
                counter_score,

            "consistency":
                consistency,

            "volatility":
                volatility,

            "strategies":
                "|".join(
                    s.strategy
                    for s in counter_votes
                ),

        }


    # ========================================================
    # COMPLETE ORIGINAL + COUNTER
    # ========================================================

    def complete_trade(
        self,
        timestamp,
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

        # ----------------------------------------------------
        # Original result
        # ----------------------------------------------------

        if direction == 1:

            if expiry_price > entry_price:

                result = "WIN"

            elif expiry_price < entry_price:

                result = "LOSS"

            else:

                result = "TIE"

        else:

            if expiry_price < entry_price:

                result = "WIN"

            elif expiry_price > entry_price:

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

        self.total_pnl += pnl

        self.trades += 1

        # ----------------------------------------------------
        # Counter
        #
        # We cannot settle the counter here unless its
        # 5-second expiry has also been reached.
        #
        # In a live tick stream, if the original reaches
        # 15 seconds, the counter (started at 10s) has also
        # completed.
        # ----------------------------------------------------

        counter_pnl = 0.0

        counter_result = ""

        counter = trade.get(
            "counter"
        )

        if counter:

            counter_entry = (
                counter["entry_price"]
            )

            counter_direction = (
                counter["direction"]
            )

            if counter_direction == 1:

                if expiry_price > counter_entry:

                    counter_result = "WIN"

                elif expiry_price < counter_entry:

                    counter_result = "LOSS"

                else:

                    counter_result = "TIE"

            else:

                if expiry_price < counter_entry:

                    counter_result = "WIN"

                elif expiry_price > counter_entry:

                    counter_result = "LOSS"

                else:

                    counter_result = "TIE"

            if counter_result == "WIN":

                counter_pnl = PAYOUT

                self.counter_wins += 1

            elif counter_result == "LOSS":

                counter_pnl = -1.0

                self.counter_losses += 1

            else:

                counter_pnl = 0.0

            self.counter_pnl += (
                counter_pnl
            )

        # ----------------------------------------------------
        # Combined P/L
        # ----------------------------------------------------

        combined_pnl = (
            pnl
            + counter_pnl
        )

        # ----------------------------------------------------
        # Write CSV
        # ----------------------------------------------------

        self.writer.writerow([

            trade["trade_id"],

            "ORIGINAL",

            "",

            "BUY"
            if direction == 1
            else "SELL",

            f"{trade['entry_timestamp']:.3f}",

            f"{entry_price:.6f}",

            f"{trade['expiry_timestamp']:.3f}",

            f"{expiry_price:.6f}",

            result,

            f"{pnl:.2f}",

            trade["buy_votes"],

            trade["sell_votes"],

            trade["strategy_score"],

            trade["strategies"],

            f"{trade['consistency']:.4f}",

            f"{trade['volatility']:.8f}",

            f"{trade['momentum']:.8f}",

            "YES"
            if counter
            else "NO",

            f"{entry_price:.6f}",

            f"{counter['entry_price']:.6f}"
            if counter
            else "",

            f"{combined_pnl:.2f}",

        ])

        self.file.flush()

        # ----------------------------------------------------
        # Output
        # ----------------------------------------------------

        print()
        print(
            f"[RESULT #{trade['trade_id']}] "
            f"{result} "
            f"{pnl:+.2f}"
        )

        print(
            f"Entry:       "
            f"{entry_price:.6f}"
        )

        print(
            f"Exit:        "
            f"{expiry_price:.6f}"
        )

        if counter:

            print(
                f"Counter:     "
                f"{counter_result} "
                f"{counter_pnl:+.2f}"
            )

        print(
            f"Combined:    "
            f"{combined_pnl:+.2f}"
        )

        print(
            f"Total P/L:   "
            f"{self.total_pnl + self.counter_pnl:+.2f}"
        )

        print("-" * 70)

        self.cooldown_until = (
            timestamp
            + COOLDOWN
        )

        self.active_trade = None


    # ========================================================
    # SUMMARY
    # ========================================================

    def summary(self):

        decided = (
            self.wins
            + self.losses
        )

        win_rate = (
            self.wins / decided
            if decided
            else 0.0
        )

        counter_decided = (
            self.counter_wins
            + self.counter_losses
        )

        counter_rate = (
            self.counter_wins
            / counter_decided
            if counter_decided
            else 0.0
        )

        combined = (
            self.total_pnl
            + self.counter_pnl
        )

        print()
        print("=" * 70)
        print("PAPER TRADER V5 SUMMARY")
        print("=" * 70)

        print(
            f"Signals:             {self.signals}"
        )

        print(
            f"Original trades:     {self.trades}"
        )

        print(
            f"Original wins:       {self.wins}"
        )

        print(
            f"Original losses:     {self.losses}"
        )

        print(
            f"Original ties:       {self.ties}"
        )

        print(
            f"Original win rate:   {win_rate:.2%}"
        )

        print()

        print(
            f"Counters:            {self.counter_count}"
        )

        print(
            f"Counter wins:        {self.counter_wins}"
        )

        print(
            f"Counter losses:      {self.counter_losses}"
        )

        print(
            f"Counter win rate:    {counter_rate:.2%}"
        )

        print()

        print(
            f"Original P/L:        "
            f"{self.total_pnl:+.2f}"
        )

        print(
            f"Counter P/L:         "
            f"{self.counter_pnl:+.2f}"
        )

        print(
            f"Combined P/L:        "
            f"{combined:+.2f}"
        )

        print()

        print(
            f"Break-even:          "
            f"{BREAK_EVEN:.2%}"
        )

        if win_rate >= BREAK_EVEN:

            print(
                "Original status:     ABOVE break-even"
            )

        else:

            print(
                "Original status:     BELOW break-even"
            )

        print()

        print(
            f"CSV:                 {CSV_PATH}"
        )

        print("=" * 70)


# ============================================================
# MAIN
# ============================================================

def main():

    trader = PaperTrader()

    print()
    print("=" * 70)
    print("15-SECOND V5 LIVE PAPER TRADER")
    print("=" * 70)

    print()

    print(
        f"Pair:                 {PAIR}"
    )

    print(
        f"Main expiry:          {TRADE_DURATION:.0f}s"
    )

    print(
        f"Counter trigger:      +{COUNTER_TRIGGER:.0f}s"
    )

    print(
        f"Counter expiry:       {COUNTER_DURATION:.0f}s"
    )

    print(
        f"Payout:               {PAYOUT:.2f}"
    )

    print()

    print(
        "ENTRY RULE"
    )

    print(
        "------------------------------"
    )

    print(
        f"Minimum agreement:    "
        f"{MIN_AGREEMENT}"
    )

    print(
        f"Vote advantage:       "
        f"{MIN_VOTE_ADVANTAGE}"
    )

    print(
        f"Min consistency:      "
        f"{MIN_DIRECTION_CONSISTENCY:.0%}"
    )

    print(
        f"Min normalized momentum:"
        f" {MIN_MOMENTUM_SCORE}"
    )

    print(
        "V5 regime filter:     ENABLED"
    )

    print()

    print(
        "COUNTER"
    )

    print(
        "------------------------------"
    )

    print(
        "Counter is NOT a strategy."
    )

    print(
        "Counter only activates if"
    )

    print(
        "the original 15s trade is LOSING at t=10."
    )

    print(
        f"Counter agreement:    "
        f"{COUNTER_MIN_AGREEMENT}"
    )

    print(
        f"Counter consistency:  "
        f"{COUNTER_MIN_CONSISTENCY:.0%}"
    )

    print()

    print(
        "LIVE EXECUTION:       DISABLED"
    )

    print(
        f"CSV:                  {CSV_PATH}"
    )

    print("=" * 70)

    with sync_playwright() as p:

        context = (
            p.chromium.launch_persistent_context(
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
                "Stopping V5..."
            )

        finally:

            trader.summary()

            trader.file.flush()

            trader.file.close()

            context.close()

    print()
    print("=" * 70)
    print("V5 PAPER TRADING COMPLETE")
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