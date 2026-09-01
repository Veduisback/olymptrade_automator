"""
paper_trader_v3.py

LIVE PORTAL PAPER TRADER - V3

Data source:
    OlympTrade WebSocket quotes

IMPORTANT:
    PAPER TRADING ONLY.
    No broker/order API is used.
    No Buy/Sell button is clicked.

Main trade:
    - 15 seconds
    - Requires >= 4 agreeing strategies

Counter:
    - NOT a strategy
    - NOT included in strategy agreement
    - Checked only at t+10 seconds
    - Only considered if the original 15s trade is LOSING
    - Opposite direction
    - 5 second paper trade

Strategies:
    1. Mountain Stream
    2. EMA + Stochastic
    3. Bulls/Bears + PSAR
    4. Supertrend
    5. Alligator + AO
    6. Safari (MACD + Williams %R)
    7. Heikin Ashi + Stochastic + MACD
    8. Microstructure

The program also records:
    - Every strategy's vote
    - Agreement count
    - Exact strategy combination
    - Main trade result
    - Counter result
    - Combined P/L
"""

# ============================================================
# IMPORTS
# ============================================================

import csv
import json
import math
import time

from datetime import datetime
from pathlib import Path
from collections import deque
from itertools import combinations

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
# MAIN TRADE
# ============================================================

TRADE_DURATION = 15.0

PAYOUT = 0.85

MIN_AGREEMENT = 4


# ============================================================
# COUNTER
# ============================================================

COUNTER_ENABLED = True

COUNTER_TRIGGER_SECOND = 10.0

COUNTER_DURATION = 5.0


# Minimum adverse movement required before counter.

# Example:
#
# BUY entered at 100
# At t=10 price = 99.90
#
# adverse movement = 0.10 / 100 = 0.001
#
# This filter prevents tiny fluctuations from triggering
# a counter.

COUNTER_MIN_ADVERSE_MOVE = 0.0005


# Maximum short-term volatility for counter.

COUNTER_MAX_VOLATILITY = 0.0015


# Direction consistency required for counter.

COUNTER_MIN_DIRECTION_CONSISTENCY = 0.60


# ============================================================
# BAR SETTINGS
# ============================================================

BAR_SECONDS = 1

MAX_QUOTES_KEPT = 90

MIN_BARS_FOR_SIGNAL = 35


# ============================================================
# CSV
# ============================================================

SESSION_TIME = datetime.now().strftime(
    "%Y%m%d_%H%M%S"
)

CSV_PATH = (
    DATA_DIR
    / f"paper_trades_v3_{PAIR}_{SESSION_TIME}.csv"
)


# ============================================================
# STRATEGY NAMES
# ============================================================

STRATEGY_NAMES = [
    "Mountain Stream",
    "EMA + Stochastic",
    "Bulls/Bears + PSAR",
    "Supertrend",
    "Alligator + AO",
    "Safari",
    "Heikin + Stochastic + MACD",
    "Microstructure",
]


# ============================================================
# CSV COLUMNS
# ============================================================

CSV_COLUMNS = [

    # Identification
    "trade_id",
    "trade_type",
    "parent_trade_id",

    # Main trade information
    "direction",
    "entry_timestamp",
    "entry_price",
    "expiry_timestamp",
    "expiry_price",

    # Result
    "result",
    "pnl",

    # Agreement
    "strategy_count",
    "strategies",
    "reasons",

    # Individual strategy votes
    "mountain_stream",
    "ema_stochastic",
    "bulls_bears_psar",
    "supertrend",
    "alligator_ao",
    "safari",
    "heikin_stoch_macd",
    "microstructure",

    # Counter information
    "counter_triggered",
    "counter_entry_price",
    "counter_exit_price",
    "counter_result",
    "counter_pnl",

    # Combined result
    "combined_pnl",

    # Diagnostics
    "m1",
    "m3",
    "m5",
    "m10",
    "acceleration",
    "volatility",
    "consistency",
]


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
# SAFE DIVISION
# ============================================================

def safe_div(a, b):

    if isinstance(a, pd.Series) or isinstance(b, pd.Series):

        if isinstance(a, pd.Series):

            index = a.index

        else:

            index = b.index

        if isinstance(a, pd.Series):

            a_series = a.astype(float)

        else:

            a_series = pd.Series(
                a,
                index=index,
                dtype=float
            )

        if isinstance(b, pd.Series):

            b_series = b.astype(float)

        else:

            b_series = pd.Series(
                b,
                index=index,
                dtype=float
            )

        denominator = b_series.where(
            b_series.abs() > 1e-12
        )

        return (
            a_series
            .div(denominator)
            .fillna(0.0)
        )

    a_arr = np.asarray(a, dtype=float)

    b_arr = np.asarray(b, dtype=float)

    return np.divide(
        a_arr,
        b_arr,
        out=np.zeros_like(a_arr),
        where=np.abs(b_arr) > 1e-12
    )


# ============================================================
# INDICATORS
# ============================================================

def ema(series, n):

    return series.ewm(
        span=n,
        adjust=False,
        min_periods=n
    ).mean()


def sma(series, n):

    return series.rolling(
        n,
        min_periods=n
    ).mean()


def wma(series, n):

    weights = np.arange(
        1,
        n + 1,
        dtype=float
    )

    return series.rolling(
        n,
        min_periods=n
    ).apply(
        lambda x:
        np.dot(x, weights)
        / weights.sum(),
        raw=True
    )


def rsi(series, n=14):

    delta = series.diff()

    gain = delta.clip(lower=0)

    loss = -delta.clip(upper=0)

    avg_gain = gain.ewm(
        alpha=1 / n,
        adjust=False,
        min_periods=n
    ).mean()

    avg_loss = loss.ewm(
        alpha=1 / n,
        adjust=False,
        min_periods=n
    ).mean()

    rs = safe_div(
        avg_gain,
        avg_loss
    )

    result = (
        100
        - 100 / (1 + rs)
    )

    result = result.where(
        avg_loss > 0,
        100
    )

    result = result.where(
        ~(
            (avg_gain == 0)
            &
            (avg_loss == 0)
        ),
        50
    )

    return result


def stochastic(
    high,
    low,
    close,
    n=14
):

    lowest = low.rolling(
        n,
        min_periods=n
    ).min()

    highest = high.rolling(
        n,
        min_periods=n
    ).max()

    k = (
        100
        *
        safe_div(
            close - lowest,
            highest - lowest
        )
    )

    d = k.rolling(
        3,
        min_periods=3
    ).mean()

    return k, d


def true_range(df):

    previous_close = (
        df["close"].shift(1)
    )

    return pd.concat(
        [

            df["high"] - df["low"],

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


def atr(df, n=10):

    return (
        true_range(df)
        .rolling(
            n,
            min_periods=n
        )
        .mean()
    )


# ============================================================
# ADX
# ============================================================

def adx(df, n=14):

    high = df["high"]

    low = df["low"]

    up_move = high.diff()

    down_move = -low.diff()

    plus_dm = pd.Series(
        np.where(
            (
                (up_move > down_move)
                &
                (up_move > 0)
            ),
            up_move,
            0.0
        ),
        index=df.index,
        dtype=float
    )

    minus_dm = pd.Series(
        np.where(
            (
                (down_move > up_move)
                &
                (down_move > 0)
            ),
            down_move,
            0.0
        ),
        index=df.index,
        dtype=float
    )

    tr = true_range(df)

    atr_value = tr.ewm(
        alpha=1 / n,
        adjust=False,
        min_periods=n
    ).mean()

    plus_dm_smoothed = (
        plus_dm.ewm(
            alpha=1 / n,
            adjust=False,
            min_periods=n
        ).mean()
    )

    minus_dm_smoothed = (
        minus_dm.ewm(
            alpha=1 / n,
            adjust=False,
            min_periods=n
        ).mean()
    )

    plus_di = (
        100
        *
        safe_div(
            plus_dm_smoothed,
            atr_value
        )
    )

    minus_di = (
        100
        *
        safe_div(
            minus_dm_smoothed,
            atr_value
        )
    )

    denominator = (
        plus_di
        + minus_di
    )

    dx = pd.Series(
        np.where(
            denominator.abs() > 1e-12,

            100
            *
            np.abs(
                plus_di
                - minus_di
            )
            / denominator,

            0.0
        ),
        index=df.index,
        dtype=float
    )

    adx_value = (
        dx.ewm(
            alpha=1 / n,
            adjust=False,
            min_periods=n
        ).mean()
    )

    return (
        adx_value,
        plus_di,
        minus_di
    )


# ============================================================
# PARABOLIC SAR
# ============================================================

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

    bull = True

    af = step

    ep = high[0]

    psar[0] = low[0]

    for i in range(1, len(df)):

        previous = psar[i - 1]

        if bull:

            psar[i] = (
                previous
                + af * (
                    ep - previous
                )
            )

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

                bull = False

                psar[i] = ep

                ep = low[i]

                af = step

            elif high[i] > ep:

                ep = high[i]

                af = min(
                    max_step,
                    af + step
                )

        else:

            psar[i] = (
                previous
                + af * (
                    ep - previous
                )
            )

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

                bull = True

                psar[i] = ep

                ep = high[i]

                af = step

            elif low[i] < ep:

                ep = low[i]

                af = min(
                    max_step,
                    af + step
                )

    return pd.Series(
        psar,
        index=df.index
    )


# ============================================================
# SUPERTREND
# ============================================================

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

    st = pd.Series(
        np.nan,
        index=df.index
    )

    for i in range(len(df)):

        if i == 0:

            continue

        if not pd.isna(
            final_upper.iloc[i - 1]
        ):

            if (
                upper.iloc[i]
                <
                final_upper.iloc[i - 1]
                or
                df["close"].iloc[i - 1]
                >
                final_upper.iloc[i - 1]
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
                >
                final_lower.iloc[i - 1]
                or
                df["close"].iloc[i - 1]
                <
                final_lower.iloc[i - 1]
            ):

                final_lower.iloc[i] = (
                    lower.iloc[i]
                )

            else:

                final_lower.iloc[i] = (
                    final_lower.iloc[i - 1]
                )

        previous_direction = (
            direction.iloc[i - 1]
        )

        if previous_direction <= 0:

            if (
                df["close"].iloc[i]
                >
                final_upper.iloc[i]
            ):

                direction.iloc[i] = 1

            else:

                direction.iloc[i] = -1

        else:

            if (
                df["close"].iloc[i]
                <
                final_lower.iloc[i]
            ):

                direction.iloc[i] = -1

            else:

                direction.iloc[i] = 1

        if direction.iloc[i] == 1:

            st.iloc[i] = (
                final_lower.iloc[i]
            )

        else:

            st.iloc[i] = (
                final_upper.iloc[i]
            )

    return st, direction


# ============================================================
# BUILD 1 SECOND BARS
# ============================================================

def build_bars(
    quotes
):

    if len(quotes) < 2:

        return pd.DataFrame()

    rows = list(quotes)

    df = pd.DataFrame(rows)

    if df.empty:

        return pd.DataFrame()

    df["datetime"] = pd.to_datetime(
        df["timestamp"],
        unit="s",
        utc=True
    )

    df = df.sort_values(
        "datetime"
    )

    df = df.set_index(
        "datetime"
    )

    bars = (
        df["price"]
        .resample(
            "1s",
            label="right",
            closed="right"
        )
        .ohlc()
    )

    bars = bars.dropna()

    return bars.reset_index()


# ============================================================
# ADD INDICATORS
# ============================================================

def add_indicators(
    bars
):

    b = bars.copy()

    close = b["close"]

    high = b["high"]

    low = b["low"]

    # --------------------------------------------------------
    # Microstructure
    # --------------------------------------------------------

    for n in [1, 2, 3, 5, 10]:

        b[
            f"ret_{n}s"
        ] = close.pct_change(n)

    b["acceleration"] = (
        b["ret_1s"].diff()
    )

    b["volatility"] = (
        b["ret_1s"]
        .rolling(
            10,
            min_periods=5
        )
        .std()
    )

    # --------------------------------------------------------
    # Mountain Stream
    # --------------------------------------------------------

    b["wma5"] = wma(
        close,
        5
    )

    b["wma20"] = wma(
        close,
        20
    )

    (
        b["adx"],
        b["plus_di"],
        b["minus_di"]
    ) = adx(
        b,
        7
    )

    # --------------------------------------------------------
    # EMA + Stochastic
    # --------------------------------------------------------

    b["ema_fast"] = ema(
        close,
        12
    )

    b["ema_slow"] = ema(
        close,
        24
    )

    (
        b["stoch_k"],
        b["stoch_d"]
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

    b["bulls"] = (
        high - ema11
    )

    b["bears"] = (
        low - ema11
    )

    # --------------------------------------------------------
    # PSAR
    # --------------------------------------------------------

    b["psar"] = parabolic_sar(
        b,
        step=0.02,
        max_step=0.2
    )

    # --------------------------------------------------------
    # ATR
    # --------------------------------------------------------

    b["atr7"] = atr(
        b,
        7
    )

    # --------------------------------------------------------
    # Supertrend
    # --------------------------------------------------------

    (
        b["supertrend"],
        b["super_dir"]
    ) = supertrend(
        b,
        7,
        2.0
    )

    # --------------------------------------------------------
    # Alligator
    # --------------------------------------------------------

    b["jaw"] = (
        sma(close, 13)
        .shift(8)
    )

    b["teeth"] = (
        sma(close, 8)
        .shift(5)
    )

    b["lips"] = (
        sma(close, 5)
        .shift(3)
    )

    # --------------------------------------------------------
    # Awesome Oscillator
    # --------------------------------------------------------

    median = (
        high + low
    ) / 2

    b["ao"] = (
        sma(median, 5)
        -
        sma(median, 13)
    )

    # --------------------------------------------------------
    # MACD
    # --------------------------------------------------------

    b["macd_fast"] = ema(
        close,
        6
    )

    b["macd_slow"] = ema(
        close,
        13
    )

    b["macd"] = (
        b["macd_fast"]
        -
        b["macd_slow"]
    )

    b["macd_signal"] = ema(
        b["macd"],
        4
    )

    b["macd_hist"] = (
        b["macd"]
        -
        b["macd_signal"]
    )

    # --------------------------------------------------------
    # Williams %R
    # --------------------------------------------------------

    highest = (
        high
        .rolling(
            8,
            min_periods=8
        )
        .max()
    )

    lowest = (
        low
        .rolling(
            8,
            min_periods=8
        )
        .min()
    )

    b["willr"] = (
        -100
        *
        safe_div(
            highest - close,
            highest - lowest
        )
    )

    # --------------------------------------------------------
    # RSI
    # --------------------------------------------------------

    b["rsi"] = rsi(
        close,
        7
    )

    # --------------------------------------------------------
    # Heikin Ashi
    # --------------------------------------------------------

    ha_close = (
        b["open"]
        + high
        + low
        + close
    ) / 4

    ha_open = pd.Series(
        index=b.index,
        dtype=float
    )

    if len(b) > 0:

        ha_open.iloc[0] = (
            b["open"].iloc[0]
            + close.iloc[0]
        ) / 2

        for i in range(
            1,
            len(b)
        ):

            ha_open.iloc[i] = (
                ha_open.iloc[i - 1]
                + ha_close.iloc[i - 1]
            ) / 2

    b["ha_open"] = ha_open

    b["ha_close"] = ha_close

    b["ha_green"] = (
        ha_close > ha_open
    )

    return b


# ============================================================
# STRATEGIES
# ============================================================

def mountain_stream(x):

    if len(x) < 3:

        return 0, ""

    r = x.iloc[-1]

    p = x.iloc[-2]

    buy = (

        r.close > r.wma5

        and
        r.plus_di > r.minus_di

        and
        r.plus_di > p.plus_di

        and
        r.minus_di < p.minus_di

        and
        r.adx > 15
    )

    sell = (

        r.close < r.wma5

        and
        r.minus_di > r.plus_di

        and
        r.minus_di > p.minus_di

        and
        r.plus_di < p.plus_di

        and
        r.adx > 15
    )

    if buy:

        return (
            1,
            "WMA5 +DI rising / -DI falling"
        )

    if sell:

        return (
            -1,
            "WMA5 -DI rising / +DI falling"
        )

    return 0, ""


def ema_stochastic(x):

    r = x.iloc[-1]

    buy = (

        r.close > r.ema_fast

        and
        r.ema_fast > r.ema_slow

        and
        r.stoch_k < 30

        and
        r.stoch_k > r.stoch_d
    )

    sell = (

        r.close < r.ema_fast

        and
        r.ema_fast < r.ema_slow

        and
        r.stoch_k > 70

        and
        r.stoch_k < r.stoch_d
    )

    if buy:

        return (
            1,
            "EMA bullish trend + stochastic recovery"
        )

    if sell:

        return (
            -1,
            "EMA bearish trend + stochastic rejection"
        )

    return 0, ""


def bulls_bears_psar(x):

    if len(x) < 2:

        return 0, ""

    r = x.iloc[-1]

    p = x.iloc[-2]

    buy = (

        r.close > r.psar

        and
        r.bulls > 0

        and
        r.bears > 0

        and
        r.bulls > p.bulls

        and
        r.bears > p.bears
    )

    sell = (

        r.close < r.psar

        and
        r.bulls < 0

        and
        r.bears < 0

        and
        r.bulls < p.bulls

        and
        r.bears < p.bears
    )

    if buy:

        return (
            1,
            "PSAR bullish + Bulls/Bears rising"
        )

    if sell:

        return (
            -1,
            "PSAR bearish + Bulls/Bears falling"
        )

    return 0, ""


def supertrend_signal(x):

    if len(x) < 2:

        return 0, ""

    r = x.iloc[-1]

    p = x.iloc[-2]

    if (
        r.super_dir == 1
        and
        p.super_dir == -1
    ):

        return (
            1,
            "Supertrend bullish flip"
        )

    if (
        r.super_dir == -1
        and
        p.super_dir == 1
    ):

        return (
            -1,
            "Supertrend bearish flip"
        )

    if (
        r.super_dir == 1
        and
        r.ret_5s > 0
    ):

        return (
            1,
            "Supertrend bullish + momentum"
        )

    if (
        r.super_dir == -1
        and
        r.ret_5s < 0
    ):

        return (
            -1,
            "Supertrend bearish + momentum"
        )

    return 0, ""


def alligator_ao(x):

    if len(x) < 2:

        return 0, ""

    r = x.iloc[-1]

    p = x.iloc[-2]

    buy = (

        r.lips > r.teeth > r.jaw

        and
        r.ao > 0

        and
        r.ao > p.ao
    )

    sell = (

        r.lips < r.teeth < r.jaw

        and
        r.ao < 0

        and
        r.ao < p.ao
    )

    if buy:

        return (
            1,
            "Alligator bullish alignment + AO"
        )

    if sell:

        return (
            -1,
            "Alligator bearish alignment + AO"
        )

    return 0, ""


def safari(x):

    if len(x) < 2:

        return 0, ""

    r = x.iloc[-1]

    p = x.iloc[-2]

    buy = (

        r.willr > -50

        and
        r.willr > p.willr

        and
        r.macd > 0

        and
        r.macd_hist > 0

        and
        r.macd_hist > p.macd_hist
    )

    sell = (

        r.willr < -50

        and
        r.willr < p.willr

        and
        r.macd < 0

        and
        r.macd_hist < 0

        and
        r.macd_hist < p.macd_hist
    )

    if buy:

        return (
            1,
            "Williams bullish + MACD strengthening"
        )

    if sell:

        return (
            -1,
            "Williams bearish + MACD weakening"
        )

    return 0, ""


def heikin_stoch_macd(x):

    if len(x) < 3:

        return 0, ""

    r = x.iloc[-1]

    p = x.iloc[-2]

    buy = (

        r.ha_green

        and
        not p.ha_green

        and
        r.stoch_k > 20

        and
        p.stoch_k <= 20

        and
        r.macd > 0

        and
        p.macd <= 0
    )

    sell = (

        not r.ha_green

        and
        p.ha_green

        and
        r.stoch_k < 80

        and
        p.stoch_k >= 80

        and
        r.macd < 0

        and
        p.macd >= 0
    )

    if buy:

        return (
            1,
            "Heikin reversal + stochastic + MACD"
        )

    if sell:

        return (
            -1,
            "Heikin reversal + stochastic + MACD"
        )

    return 0, ""


def microstructure(x):

    r = x.iloc[-1]

    bullish = (

        r.ret_1s > 0

        and
        r.ret_3s > 0

        and
        r.ret_5s > 0

        and
        r.acceleration >= 0

        and
        r.rsi >= 50
    )

    bearish = (

        r.ret_1s < 0

        and
        r.ret_3s < 0

        and
        r.ret_5s < 0

        and
        r.acceleration <= 0

        and
        r.rsi <= 50
    )

    if bullish:

        return (
            1,
            "Short-horizon bullish momentum"
        )

    if bearish:

        return (
            -1,
            "Short-horizon bearish momentum"
        )

    return 0, ""


# ============================================================
# STRATEGY LIST
# ============================================================

STRATEGIES = [

    (
        "Mountain Stream",
        mountain_stream
    ),

    (
        "EMA + Stochastic",
        ema_stochastic
    ),

    (
        "Bulls/Bears + PSAR",
        bulls_bears_psar
    ),

    (
        "Supertrend",
        supertrend_signal
    ),

    (
        "Alligator + AO",
        alligator_ao
    ),

    (
        "Safari",
        safari
    ),

    (
        "Heikin + Stochastic + MACD",
        heikin_stoch_macd
    ),

    (
        "Microstructure",
        microstructure
    ),
]


# ============================================================
# GET ALL STRATEGY VOTES
# ============================================================

def get_strategy_votes(history):

    votes = {}

    for name, function in STRATEGIES:

        try:

            direction, reason = (
                function(history)
            )

        except Exception:

            direction = 0
            reason = ""

        if direction == 1:

            vote = "BUY"

        elif direction == -1:

            vote = "SELL"

        else:

            vote = "NONE"

        votes[name] = {
            "direction": direction,
            "vote": vote,
            "reason": reason
        }

    return votes


# ============================================================
# CHOOSE MAIN TRADE
# ============================================================

def choose_main_trade(
    history
):

    votes = get_strategy_votes(
        history
    )

    buy_strategies = []

    sell_strategies = []

    for name, data in votes.items():

        if data["direction"] == 1:

            buy_strategies.append(
                name
            )

        elif data["direction"] == -1:

            sell_strategies.append(
                name
            )

    buy_count = len(
        buy_strategies
    )

    sell_count = len(
        sell_strategies
    )

    if (
        buy_count >= MIN_AGREEMENT
        and
        buy_count > sell_count
    ):

        return (
            1,
            votes,
            buy_strategies
        )

    if (
        sell_count >= MIN_AGREEMENT
        and
        sell_count > buy_count
    ):

        return (
            -1,
            votes,
            sell_strategies
        )

    return (
        None,
        votes,
        []
    )


# ============================================================
# PRICE BEFORE TIME
# ============================================================

def price_before(
    quotes,
    target
):

    for q in reversed(quotes):

        if (
            q["timestamp"]
            <= target
        ):

            return q["price"]

    return None


# ============================================================
# MOMENTUM
# ============================================================

def momentum(
    quotes,
    now,
    window
):

    if not quotes:

        return None

    current_price = (
        quotes[-1]["price"]
    )

    old_price = price_before(
        quotes,
        now - window
    )

    if old_price is None:

        return None

    return (
        current_price
        - old_price
    )


# ============================================================
# DIRECTION CONSISTENCY
# ============================================================

def direction_consistency(
    quotes,
    direction,
    now
):

    recent = [

        q for q in quotes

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

    total = (
        positive
        + negative
    )

    if total == 0:

        return 0.0

    if direction == 1:

        return (
            positive
            / total
        )

    return (
        negative
        / total
    )


# ============================================================
# SHORT TERM VOLATILITY
# ============================================================

def quote_volatility(
    quotes
):

    recent = list(
        quotes
    )[-30:]

    if len(recent) < 5:

        return None

    changes = []

    for i in range(
        1,
        len(recent)
    ):

        changes.append(
            abs(
                recent[i]["price"]
                -
                recent[i - 1]["price"]
            )
        )

    if not changes:

        return None

    return (
        sum(changes)
        /
        len(changes)
    )


# ============================================================
# MAIN SIGNAL DIAGNOSTICS
# ============================================================

def calculate_diagnostics(
    quotes
):

    if len(quotes) < 10:

        return {
            "m1": None,
            "m3": None,
            "m5": None,
            "m10": None,
            "acceleration": None,
            "volatility": None,
            "consistency": None
        }

    now = quotes[-1]["timestamp"]

    m1 = momentum(
        quotes,
        now,
        1
    )

    m3 = momentum(
        quotes,
        now,
        3
    )

    m5 = momentum(
        quotes,
        now,
        5
    )

    m10 = momentum(
        quotes,
        now,
        10
    )

    acceleration = None

    if (
        m1 is not None
        and
        m3 is not None
    ):

        acceleration = (
            m1
            -
            m3 / 3.0
        )

    volatility = quote_volatility(
        quotes
    )

    return {
        "m1": m1,
        "m3": m3,
        "m5": m5,
        "m10": m10,
        "acceleration": acceleration,
        "volatility": volatility,
        "consistency": None
    }


# ============================================================
# COUNTER SAFETY
# ============================================================

def counter_is_allowed(
    quotes,
    original_direction,
    entry_price,
    current_price
):

    if len(quotes) < 10:

        return (
            False,
            "insufficient counter history"
        )

    # --------------------------------------------------------
    # ORIGINAL TRADE MUST ACTUALLY BE LOSING
    # --------------------------------------------------------

    if original_direction == 1:

        losing = (
            current_price
            <= entry_price
        )

    else:

        losing = (
            current_price
            >= entry_price
        )

    if not losing:

        return (
            False,
            "original trade is not losing"
        )

    # --------------------------------------------------------
    # ADVERSE MOVEMENT
    # --------------------------------------------------------

    adverse_fraction = (
        abs(
            current_price
            -
            entry_price
        )
        /
        max(
            abs(entry_price),
            1e-12
        )
    )

    if (
        adverse_fraction
        <
        COUNTER_MIN_ADVERSE_MOVE
    ):

        return (
            False,
            "adverse movement too small"
        )

    # --------------------------------------------------------
    # VOLATILITY
    # --------------------------------------------------------

    volatility = quote_volatility(
        quotes
    )

    if volatility is None:

        return (
            False,
            "volatility unavailable"
        )

    # Convert price volatility to a
    # percentage-like measure relative
    # to current price.

    normalized_volatility = (
        volatility
        /
        max(
            abs(current_price),
            1e-12
        )
    )

    if (
        normalized_volatility
        >
        COUNTER_MAX_VOLATILITY
    ):

        return (
            False,
            "market too volatile"
        )

    # --------------------------------------------------------
    # DIRECTION CONSISTENCY
    # --------------------------------------------------------

    consistency = direction_consistency(
        quotes,
        -original_direction,
        quotes[-1]["timestamp"]
    )

    if consistency is None:

        return (
            False,
            "counter consistency unavailable"
        )

    if (
        consistency
        <
        COUNTER_MIN_DIRECTION_CONSISTENCY
    ):

        return (
            False,
            "counter movement not consistent"
        )

    return (
        True,
        "counter conditions acceptable"
    )


# ============================================================
# CSV LOGGER
# ============================================================

class CSVLogger:

    def __init__(self):

        self.file = open(
            CSV_PATH,
            "w",
            newline="",
            encoding="utf-8"
        )

        self.writer = csv.DictWriter(
            self.file,
            fieldnames=CSV_COLUMNS
        )

        self.writer.writeheader()

        self.file.flush()

    def write(
        self,
        row
    ):

        output = {}

        for column in CSV_COLUMNS:

            output[column] = (
                row.get(
                    column,
                    ""
                )
            )

        self.writer.writerow(
            output
        )

        self.file.flush()

    def close(self):

        self.file.flush()

        self.file.close()


# ============================================================
# TRADER
# ============================================================

class PaperTraderV3:

    def __init__(self):

        self.quotes = deque()

        self.bars = deque(
            maxlen=120
        )

        self.active_trade = None

        self.counter_trade = None

        self.trade_id = 0

        # ----------------------------------------------------
        # Statistics
        # ----------------------------------------------------

        self.main_trades = 0

        self.main_wins = 0

        self.main_losses = 0

        self.main_ties = 0

        self.main_pnl = 0.0

        self.counter_trades = 0

        self.counter_wins = 0

        self.counter_losses = 0

        self.counter_pnl = 0.0

        self.combined_pnl = 0.0

        self.signal_count = 0

        # Agreement statistics

        self.agreement_stats = {

            4: {
                "trades": 0,
                "wins": 0,
                "losses": 0,
                "pnl": 0.0
            },

            5: {
                "trades": 0,
                "wins": 0,
                "losses": 0,
                "pnl": 0.0
            },

            6: {
                "trades": 0,
                "wins": 0,
                "losses": 0,
                "pnl": 0.0
            },

            7: {
                "trades": 0,
                "wins": 0,
                "losses": 0,
                "pnl": 0.0
            },

            8: {
                "trades": 0,
                "wins": 0,
                "losses": 0,
                "pnl": 0.0
            },
        }

        # ----------------------------------------------------
        # Strategy combination statistics
        # ----------------------------------------------------

        self.combination_stats = {}

        # ----------------------------------------------------
        # Logger
        # ----------------------------------------------------

        self.logger = CSVLogger()

    # ========================================================
    # ADD QUOTE
    # ========================================================

    def process_quote(
        self,
        timestamp,
        price
    ):

        self.quotes.append({

            "timestamp": timestamp,

            "price": price

        })

        cutoff = (
            timestamp
            -
            MAX_QUOTES_KEPT
        )

        while (

            self.quotes

            and

            self.quotes[0]["timestamp"]
            <
            cutoff

        ):

            self.quotes.popleft()

        # ----------------------------------------------------
        # Build bars
        # ----------------------------------------------------

        self.update_bars()

        # ----------------------------------------------------
        # Complete main trade
        # ----------------------------------------------------

        if self.active_trade:

            if (
                timestamp
                >=
                self.active_trade[
                    "expiry_timestamp"
                ]
            ):

                self.complete_main_trade(
                    price,
                    timestamp
                )

                # Counter normally expires
                # at exactly the same time.

                if self.counter_trade:

                    self.complete_counter_trade(
                        price,
                        timestamp
                    )

                return

            # ------------------------------------------------
            # Counter check at t+10
            # ------------------------------------------------

            if (
                COUNTER_ENABLED
                and
                self.counter_trade is None
                and
                not self.active_trade[
                    "counter_checked"
                ]
            ):

                counter_target = (
                    self.active_trade[
                        "entry_timestamp"
                    ]
                    +
                    COUNTER_TRIGGER_SECOND
                )

                if timestamp >= counter_target:

                    self.active_trade[
                        "counter_checked"
                    ] = True

                    self.try_counter(
                        timestamp,
                        price
                    )

            return

        # ----------------------------------------------------
        # No active trade
        # ----------------------------------------------------

        self.try_main_signal()

    # ========================================================
    # UPDATE BARS
    # ========================================================

    def update_bars(self):

        bars = build_bars(
            self.quotes
        )

        if bars.empty:

            return

        self.bars.clear()

        for row in bars.tail(90).itertuples():

            self.bars.append({

                "timestamp":
                    row.datetime,

                "open":
                    float(row.open),

                "high":
                    float(row.high),

                "low":
                    float(row.low),

                "close":
                    float(row.close),

            })

    # ========================================================
    # GET INDICATOR HISTORY
    # ========================================================

    def indicator_history(self):

        if (
            len(self.bars)
            <
            MIN_BARS_FOR_SIGNAL
        ):

            return None

        df = pd.DataFrame(
            list(self.bars)
        )

        df = add_indicators(
            df
        )

        return df

    # ========================================================
    # MAIN SIGNAL
    # ========================================================

    def try_main_signal(self):

        history = (
            self.indicator_history()
        )

        if history is None:

            return

        direction, votes, selected = (
            choose_main_trade(
                history
            )
        )

        if direction is None:

            return

        score = len(
            selected
        )

        if score < MIN_AGREEMENT:

            return

        # ----------------------------------------------------
        # Diagnostics
        # ----------------------------------------------------

        diagnostics = (
            calculate_diagnostics(
                list(self.quotes)
            )
        )

        if direction == 1:

            diagnostics["consistency"] = (
                direction_consistency(
                    self.quotes,
                    1,
                    self.quotes[-1][
                        "timestamp"
                    ]
                )
            )

        else:

            diagnostics["consistency"] = (
                direction_consistency(
                    self.quotes,
                    -1,
                    self.quotes[-1][
                        "timestamp"
                    ]
                )
            )

        self.start_main_trade(
            direction,
            votes,
            selected,
            diagnostics
        )

    # ========================================================
    # START MAIN TRADE
    # ========================================================

    def start_main_trade(
        self,
        direction,
        votes,
        selected,
        diagnostics
    ):

        self.trade_id += 1

        self.signal_count += 1

        timestamp = (
            self.quotes[-1]["timestamp"]
        )

        price = (
            self.quotes[-1]["price"]
        )

        expiry = (
            timestamp
            +
            TRADE_DURATION
        )

        direction_text = (
            "BUY"
            if direction == 1
            else
            "SELL"
        )

        strategy_string = (
            "|".join(selected)
        )

        reasons = []

        for name in selected:

            reason = (
                votes[name]["reason"]
            )

            if reason:

                reasons.append(
                    reason
                )

        reason_string = (
            " | ".join(reasons)
        )

        # ----------------------------------------------------
        # Record combination for diagnostics
        # ----------------------------------------------------

        combination_key = (
            direction_text
            +
            ":"
            +
            strategy_string
        )

        if (
            combination_key
            not in
            self.combination_stats
        ):

            self.combination_stats[
                combination_key
            ] = {

                "trades": 0,

                "wins": 0,

                "losses": 0,

                "pnl": 0.0
            }

        self.combination_stats[
            combination_key
        ]["trades"] += 1

        # ----------------------------------------------------
        # Active trade
        # ----------------------------------------------------

        self.active_trade = {

            "trade_id":
                self.trade_id,

            "direction":
                direction,

            "direction_text":
                direction_text,

            "entry_timestamp":
                timestamp,

            "entry_price":
                price,

            "expiry_timestamp":
                expiry,

            "strategy_count":
                len(selected),

            "strategies":
                strategy_string,

            "reasons":
                reason_string,

            "votes":
                votes,

            "counter_checked":
                False,

            "counter_triggered":
                False,

            "counter_id":
                None,

            "diagnostics":
                diagnostics
        }

        print()

        print("=" * 70)

        print(
            f"[MAIN TRADE #{self.trade_id}] "
            f"{direction_text}"
        )

        print(
            f"Entry:       {price:.6f}"
        )

        print(
            f"Expiry:      {expiry:.3f}"
        )

        print(
            f"Agreement:   {len(selected)}/8"
        )

        print(
            f"Strategies:  {strategy_string}"
        )

        print(
            f"M1:          "
            f"{diagnostics['m1']:+.6f}"
        )

        print(
            f"M3:          "
            f"{diagnostics['m3']:+.6f}"
        )

        print(
            f"M5:          "
            f"{diagnostics['m5']:+.6f}"
        )

        print(
            f"M10:         "
            f"{diagnostics['m10']:+.6f}"
        )

        print(
            f"Acceleration:"
            f" {diagnostics['acceleration']:+.6f}"
        )

        print(
            f"Volatility:  "
            f"{diagnostics['volatility']:.8f}"
        )

        print(
            f"Consistency: "
            f"{diagnostics['consistency']:.2%}"
        )

        print(
            "[PAPER ONLY]"
        )

        print("=" * 70)

    # ========================================================
    # TRY COUNTER
    # ========================================================

    def try_counter(
        self,
        timestamp,
        price
    ):

        trade = (
            self.active_trade
        )

        if trade is None:

            return

        original_direction = (
            trade["direction"]
        )

        entry_price = (
            trade["entry_price"]
        )

        # ----------------------------------------------------
        # VERY IMPORTANT:
        #
        # Counter is NOT based on 4 strategies.
        #
        # It exists ONLY because the original trade is losing.
        # ----------------------------------------------------

        allowed, reason = (
            counter_is_allowed(
                self.quotes,
                original_direction,
                entry_price,
                price
            )
        )

        print()

        print(
            f"[COUNTER CHECK #{trade['trade_id']}]"
        )

        print(
            f"Original: "
            f"{trade['direction_text']}"
        )

        print(
            f"Entry:    "
            f"{entry_price:.6f}"
        )

        print(
            f"t+10:     "
            f"{price:.6f}"
        )

        print(
            f"Status:   "
            f"{'LOSING' if allowed else 'NOT ELIGIBLE'}"
        )

        print(
            f"Reason:   {reason}"
        )

        if not allowed:

            return

        counter_direction = (
            -original_direction
        )

        counter_text = (
            "BUY"
            if counter_direction == 1
            else
            "SELL"
        )

        counter_expiry = (
            timestamp
            +
            COUNTER_DURATION
        )

        self.trade_id += 1

        counter_id = (
            self.trade_id
        )

        self.counter_trade = {

            "trade_id":
                counter_id,

            "parent_trade_id":
                trade["trade_id"],

            "direction":
                counter_direction,

            "direction_text":
                counter_text,

            "entry_timestamp":
                timestamp,

            "entry_price":
                price,

            "expiry_timestamp":
                counter_expiry
        }

        trade["counter_triggered"] = True

        trade["counter_id"] = (
            counter_id
        )

        self.counter_trades += 1

        print()

        print(
            f"[COUNTER #{counter_id}] "
            f"{counter_text}"
        )

        print(
            f"Entry:    {price:.6f}"
        )

        print(
            f"Expiry:   {counter_expiry:.3f}"
        )

        print(
            f"Parent:   #{trade['trade_id']}"
        )

        print(
            "[PAPER ONLY]"
        )

    # ========================================================
    # SETTLE MAIN
    # ========================================================

    def complete_main_trade(
        self,
        exit_price,
        exit_timestamp
    ):

        trade = (
            self.active_trade
        )

        if trade is None:

            return

        entry = (
            trade["entry_price"]
        )

        direction = (
            trade["direction"]
        )

        if direction == 1:

            if exit_price > entry:

                result = "WIN"

            elif exit_price < entry:

                result = "LOSS"

            else:

                result = "TIE"

        else:

            if exit_price < entry:

                result = "WIN"

            elif exit_price > entry:

                result = "LOSS"

            else:

                result = "TIE"

        if result == "WIN":

            pnl = PAYOUT

            self.main_wins += 1

        elif result == "LOSS":

            pnl = -1.0

            self.main_losses += 1

        else:

            pnl = 0.0

            self.main_ties += 1

        self.main_trades += 1

        self.main_pnl += pnl

        score = (
            trade["strategy_count"]
        )

        if score in self.agreement_stats:

            stats = (
                self.agreement_stats[score]
            )

            stats["trades"] += 1

            if result == "WIN":

                stats["wins"] += 1

            elif result == "LOSS":

                stats["losses"] += 1

            stats["pnl"] += pnl

        combination_key = (

            trade["direction_text"]
            +
            ":"
            +
            trade["strategies"]
        )

        if (
            combination_key
            in
            self.combination_stats
        ):

            stats = (
                self.combination_stats[
                    combination_key
                ]
            )

            if result == "WIN":

                stats["wins"] += 1

            elif result == "LOSS":

                stats["losses"] += 1

            stats["pnl"] += pnl

        # ----------------------------------------------------
        # Don't destroy active_trade yet.
        #
        # We need it to link counter information.
        # ----------------------------------------------------

        print()

        print(
            f"[MAIN RESULT #{trade['trade_id']}] "
            f"{result} "
            f"{pnl:+.2f}"
        )

        print(
            f"Entry: {entry:.6f}"
        )

        print(
            f"Exit:  {exit_price:.6f}"
        )

        print(
            f"Main P/L: "
            f"{self.main_pnl:+.2f}"
        )

        # ----------------------------------------------------
        # If there is NO counter, log now.
        #
        # If there IS a counter, the counter will be settled
        # at the same t+15 point and then this row is logged.
        # ----------------------------------------------------

        if self.counter_trade is None:

            self.write_main_row(
                trade,
                exit_price,
                exit_timestamp,
                result,
                pnl
            )

            self.combined_pnl += pnl

            self.active_trade = None

    # ========================================================
    # COMPLETE COUNTER
    # ========================================================

    def complete_counter_trade(
        self,
        exit_price,
        exit_timestamp
    ):

        counter = (
            self.counter_trade
        )

        trade = (
            self.active_trade
        )

        if counter is None:

            return

        entry = (
            counter["entry_price"]
        )

        direction = (
            counter["direction"]
        )

        if direction == 1:

            if exit_price > entry:

                result = "WIN"

            elif exit_price < entry:

                result = "LOSS"

            else:

                result = "TIE"

        else:

            if exit_price < entry:

                result = "WIN"

            elif exit_price > entry:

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

        self.counter_pnl += pnl

        # ----------------------------------------------------
        # Main result must already exist in local calculation.
        # Recalculate for combined P/L.
        # ----------------------------------------------------

        main_entry = (
            trade["entry_price"]
        )

        main_direction = (
            trade["direction"]
        )

        if main_direction == 1:

            if exit_price > main_entry:

                main_result = "WIN"

                main_pnl = PAYOUT

            elif exit_price < main_entry:

                main_result = "LOSS"

                main_pnl = -1.0

            else:

                main_result = "TIE"

                main_pnl = 0.0

        else:

            if exit_price < main_entry:

                main_result = "WIN"

                main_pnl = PAYOUT

            elif exit_price > main_entry:

                main_result = "LOSS"

                main_pnl = -1.0

            else:

                main_result = "TIE"

                main_pnl = 0.0

        combined = (
            main_pnl
            +
            pnl
        )

        self.combined_pnl += combined

        # ----------------------------------------------------
        # Write main row
        # ----------------------------------------------------

        self.write_main_row(
            trade,
            exit_price,
            exit_timestamp,
            main_result,
            main_pnl,
            counter=counter,
            counter_result=result,
            counter_pnl=pnl,
            combined_pnl=combined
        )

        # ----------------------------------------------------
        # Write counter row
        # ----------------------------------------------------

        self.write_counter_row(
            trade,
            counter,
            exit_price,
            exit_timestamp,
            result,
            pnl,
            combined
        )

        print()

        print(
            f"[COUNTER RESULT #{counter['trade_id']}] "
            f"{result} "
            f"{pnl:+.2f}"
        )

        print(
            f"Counter entry: "
            f"{entry:.6f}"
        )

        print(
            f"Counter exit:  "
            f"{exit_price:.6f}"
        )

        print(
            f"Combined P/L:  "
            f"{combined:+.2f}"
        )

        print("-" * 70)

        self.counter_trade = None

        self.active_trade = None

    # ========================================================
    # WRITE MAIN CSV ROW
    # ========================================================

    def write_main_row(
        self,
        trade,
        exit_price,
        exit_timestamp,
        result,
        pnl,
        counter=None,
        counter_result="",
        counter_pnl="",
        combined_pnl=None
    ):

        diagnostics = (
            trade["diagnostics"]
        )

        votes = (
            trade["votes"]
        )

        row = {

            "trade_id":
                trade["trade_id"],

            "trade_type":
                "MAIN",

            "parent_trade_id":
                "",

            "direction":
                trade["direction_text"],

            "entry_timestamp":
                f"{trade['entry_timestamp']:.3f}",

            "entry_price":
                f"{trade['entry_price']:.6f}",

            "expiry_timestamp":
                f"{trade['expiry_timestamp']:.3f}",

            "expiry_price":
                f"{exit_price:.6f}",

            "result":
                result,

            "pnl":
                f"{pnl:.2f}",

            "strategy_count":
                trade["strategy_count"],

            "strategies":
                trade["strategies"],

            "reasons":
                trade["reasons"],

            "mountain_stream":
                votes["Mountain Stream"]["vote"],

            "ema_stochastic":
                votes["EMA + Stochastic"]["vote"],

            "bulls_bears_psar":
                votes["Bulls/Bears + PSAR"]["vote"],

            "supertrend":
                votes["Supertrend"]["vote"],

            "alligator_ao":
                votes["Alligator + AO"]["vote"],

            "safari":
                votes["Safari"]["vote"],

            "heikin_stoch_macd":
                votes[
                    "Heikin + Stochastic + MACD"
                ]["vote"],

            "microstructure":
                votes["Microstructure"]["vote"],

            "counter_triggered":
                "YES"
                if counter is not None
                else "NO",

            "counter_entry_price":
                (
                    f"{counter['entry_price']:.6f}"
                    if counter
                    else ""
                ),

            "counter_exit_price":
                (
                    f"{exit_price:.6f}"
                    if counter
                    else ""
                ),

            "counter_result":
                counter_result,

            "counter_pnl":
                (
                    f"{counter_pnl:.2f}"
                    if counter is not None
                    else ""
                ),

            "combined_pnl":
                (
                    f"{combined_pnl:.2f}"
                    if combined_pnl is not None
                    else f"{pnl:.2f}"
                ),

            "m1":
                diagnostics["m1"],

            "m3":
                diagnostics["m3"],

            "m5":
                diagnostics["m5"],

            "m10":
                diagnostics["m10"],

            "acceleration":
                diagnostics["acceleration"],

            "volatility":
                diagnostics["volatility"],

            "consistency":
                diagnostics["consistency"],
        }

        self.logger.write(
            row
        )

    # ========================================================
    # WRITE COUNTER ROW
    # ========================================================

    def write_counter_row(
        self,
        trade,
        counter,
        exit_price,
        exit_timestamp,
        result,
        pnl,
        combined
    ):

        votes = (
            trade["votes"]
        )

        diagnostics = (
            trade["diagnostics"]
        )

        row = {

            "trade_id":
                counter["trade_id"],

            "trade_type":
                "COUNTER",

            "parent_trade_id":
                trade["trade_id"],

            "direction":
                counter["direction_text"],

            "entry_timestamp":
                f"{counter['entry_timestamp']:.3f}",

            "entry_price":
                f"{counter['entry_price']:.6f}",

            "expiry_timestamp":
                f"{counter['expiry_timestamp']:.3f}",

            "expiry_price":
                f"{exit_price:.6f}",

            "result":
                result,

            "pnl":
                f"{pnl:.2f}",

            "strategy_count":
                0,

            "strategies":
                "LOSS-REDUCTION COUNTER",

            "reasons":
                "Original 15s trade was losing at t+10",

            "mountain_stream":
                votes["Mountain Stream"]["vote"],

            "ema_stochastic":
                votes["EMA + Stochastic"]["vote"],

            "bulls_bears_psar":
                votes["Bulls/Bears + PSAR"]["vote"],

            "supertrend":
                votes["Supertrend"]["vote"],

            "alligator_ao":
                votes["Alligator + AO"]["vote"],

            "safari":
                votes["Safari"]["vote"],

            "heikin_stoch_macd":
                votes[
                    "Heikin + Stochastic + MACD"
                ]["vote"],

            "microstructure":
                votes["Microstructure"]["vote"],

            "counter_triggered":
                "YES",

            "counter_entry_price":
                f"{counter['entry_price']:.6f}",

            "counter_exit_price":
                f"{exit_price:.6f}",

            "counter_result":
                result,

            "counter_pnl":
                f"{pnl:.2f}",

            "combined_pnl":
                f"{combined:.2f}",

            "m1":
                diagnostics["m1"],

            "m3":
                diagnostics["m3"],

            "m5":
                diagnostics["m5"],

            "m10":
                diagnostics["m10"],

            "acceleration":
                diagnostics["acceleration"],

            "volatility":
                diagnostics["volatility"],

            "consistency":
                diagnostics["consistency"],
        }

        self.logger.write(
            row
        )

    # ========================================================
    # SUMMARY
    # ========================================================

    def summary(self):

        print()

        print("=" * 70)

        print(
            "PAPER TRADER V3 SUMMARY"
        )

        print("=" * 70)

        print()

        print(
            f"Pair:              {PAIR}"
        )

        print(
            f"Main trades:       {self.main_trades}"
        )

        print(
            f"Main wins:         {self.main_wins}"
        )

        print(
            f"Main losses:       {self.main_losses}"
        )

        print(
            f"Main ties:         {self.main_ties}"
        )

        decided = (
            self.main_wins
            +
            self.main_losses
        )

        if decided:

            win_rate = (
                self.main_wins
                /
                decided
            )

        else:

            win_rate = 0.0

        print(
            f"Main win rate:     "
            f"{win_rate:.2%}"
        )

        print(
            f"Main P/L:          "
            f"{self.main_pnl:+.2f}"
        )

        print()

        print(
            "COUNTERS"
        )

        print("-" * 70)

        print(
            f"Counter trades:    "
            f"{self.counter_trades}"
        )

        print(
            f"Counter wins:      "
            f"{self.counter_wins}"
        )

        print(
            f"Counter losses:    "
            f"{self.counter_losses}"
        )

        print(
            f"Counter P/L:       "
            f"{self.counter_pnl:+.2f}"
        )

        print()

        print(
            f"COMBINED P/L:      "
            f"{self.combined_pnl:+.2f}"
        )

        print()

        print(
            "PERFORMANCE BY AGREEMENT"
        )

        print("-" * 70)

        for count in range(
            4,
            9
        ):

            stats = (
                self.agreement_stats[
                    count
                ]
            )

            trades = (
                stats["trades"]
            )

            if trades:

                decided_count = (
                    stats["wins"]
                    +
                    stats["losses"]
                )

                rate = (

                    stats["wins"]
                    /
                    decided_count

                    if decided_count

                    else 0.0
                )

                print(

                    f"{count}/8 agreement: "
                    f"{trades:4d} trades | "
                    f"WR={rate:.2%} | "
                    f"P/L={stats['pnl']:+.2f}"
                )

        print()

        print(
            "STRATEGY COMBINATIONS"
        )

        print("-" * 70)

        ranked = sorted(

            self.combination_stats.items(),

            key=lambda item:
                item[1]["pnl"],

            reverse=True
        )

        for combination, stats in ranked:

            if stats["trades"] == 0:

                continue

            decided_combo = (
                stats["wins"]
                +
                stats["losses"]
            )

            rate = (

                stats["wins"]
                /
                decided_combo

                if decided_combo

                else 0.0
            )

            print()

            print(
                combination
            )

            print(
                f"    Trades: "
                f"{stats['trades']}"
            )

            print(
                f"    Wins:   "
                f"{stats['wins']}"
            )

            print(
                f"    Losses: "
                f"{stats['losses']}"
            )

            print(
                f"    Win rate: "
                f"{rate:.2%}"
            )

            print(
                f"    P/L: "
                f"{stats['pnl']:+.2f}"
            )

        print()

        print(
            "Break-even win rate: 54.05%"
        )

        print()

        print(
            f"CSV: {CSV_PATH.resolve()}"
        )

        print()

        print("=" * 70)


# ============================================================
# MAIN
# ============================================================

def main():

    trader = PaperTraderV3()

    print()

    print("=" * 70)

    print(
        "15-SECOND LIVE PORTAL PAPER TRADER V3"
    )

    print("=" * 70)

    print()

    print(
        f"Pair:               {PAIR}"
    )

    print(
        f"Main expiry:        {TRADE_DURATION}s"
    )

    print(
        f"Minimum agreement:  {MIN_AGREEMENT}/8"
    )

    print(
        f"Counter trigger:    t+{COUNTER_TRIGGER_SECOND}s"
    )

    print(
        f"Counter expiry:     {COUNTER_DURATION}s"
    )

    print()

    print(
        "STRATEGIES"
    )

    print("-" * 70)

    for i, name in enumerate(
        STRATEGY_NAMES,
        start=1
    ):

        print(
            f"{i}. {name}"
        )

    print()

    print(
        "COUNTER:"
    )

    print(
        "  NOT a strategy"
    )

    print(
        "  NOT included in 4/8 agreement"
    )

    print(
        "  Only checked when original trade is losing at t+10"
    )

    print()

    print(
        "LIVE EXECUTION: DISABLED"
    )

    print(
        "PAPER TRADING ONLY"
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
                headless=False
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
            "Waiting for indicator warm-up..."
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

            trader.logger.close()

            context.close()

    print()

    print("=" * 70)

    print(
        "PAPER TRADING COMPLETE"
    )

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