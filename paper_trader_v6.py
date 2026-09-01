"""
paper_trader_v6.py

LIVE PORTAL PAPER TRADER (v6)
------------------------------

Paper trading only. NO broker/order API is used.

Pipeline:

    OlympTrade WebSocket
            |
            v
        Live ticks
            |
            v
       1-second bars   <-- now built continuously, even while a
            |              trade is active or in cooldown (v5 bug fix)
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
       V6 quality filter (adaptive volatility percentile)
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
    nothing     Counter checks (ATR-relative adverse threshold)
                     |
                  5s counter

Counter is NOT a voting strategy.

PAPER TRADING ONLY.

CHANGES FROM v5
----------------
1. CRITICAL FIX: bar_engine.process() is now called on every quote,
   regardless of trade/cooldown state. In v5, no bars were built for
   the ~16s/cycle a trade was active or cooling down, which silently
   corrupted every rolling indicator (EMA, ADX, ATR, momentum, vol)
   with multi-second gaps.
2. Volatility filter replaced with a rolling percentile rank instead
   of fixed epsilon thresholds that were effectively no-ops.
3. Counter's "adverse movement" threshold is now ATR-relative instead
   of a fixed price fraction, so it self-calibrates to the instrument.
4. COUNTER_REQUIRE_LOSING config flag is now actually wired in.
5. wma(), Heikin-Ashi, and Supertrend are vectorized / numpy-based
   instead of slow pandas .apply()/.iloc[i] loops.
6. WebSocket/page disconnect detection + reconnect with backoff, and
   a stall watchdog that reloads the page if quotes stop arriving.
7. Proper logging (console + rotating file) instead of print().
8. RiskManager: pauses trading after N consecutive losses or a
   session loss limit, independent of signal quality.
9. Graceful SIGTERM handling in addition to KeyboardInterrupt.
"""

import csv
import json
import logging
import logging.handlers
import signal
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from collections import deque
from typing import Optional

import numpy as np
import pandas as pd

from playwright.sync_api import sync_playwright, Error as PlaywrightError


# ============================================================
# LOGGING
# ============================================================

LOG_DIR = Path("logs")
LOG_DIR.mkdir(exist_ok=True)

logger = logging.getLogger("paper_trader")
logger.setLevel(logging.INFO)

_console = logging.StreamHandler()
_console.setFormatter(logging.Formatter("%(asctime)s | %(levelname)-7s | %(message)s", "%H:%M:%S"))

_file = logging.handlers.RotatingFileHandler(
    LOG_DIR / "paper_trader.log", maxBytes=5_000_000, backupCount=5, encoding="utf-8"
)
_file.setFormatter(logging.Formatter("%(asctime)s | %(levelname)-7s | %(message)s"))

logger.addHandler(_console)
logger.addHandler(_file)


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

MIN_AGREEMENT = 4
MIN_VOTE_ADVANTAGE = 2

# --- Adaptive volatility filter -----------------------------
# v5 used fixed epsilon thresholds (0.000001 / 0.0015) that were
# effectively no-ops for most real price scales. v6 instead ranks
# current volatility against its own recent history and requires it
# to sit in a "normal" band -- not dead-quiet, not blown out.
VOLATILITY_LOOKBACK = 120          # bars used to build the percentile ranking
MIN_VOLATILITY_PERCENTILE = 0.15   # reject the quietest 15% of regimes
MAX_VOLATILITY_PERCENTILE = 0.95   # reject the wildest 5% of regimes

MIN_MOMENTUM_SCORE = 0.15
MIN_DIRECTION_CONSISTENCY = 0.60
MAX_SINGLE_MOVE = 0.0015

COOLDOWN = 1.0


# ============================================================
# COUNTER CONFIGURATION
# ============================================================

COUNTER_ENABLED = True

# Original trade must be genuinely losing at t=10 for a counter to
# even be considered. Now actually enforced via this flag (v5 had
# this hardcoded and the flag was dead).
COUNTER_REQUIRE_LOSING = True

# --- ATR-relative adverse-movement threshold ----------------
# v5 compared adverse move to entry price as a raw fraction
# (0.000005), which only makes sense for a specific price scale.
# v6 expresses it in units of the instrument's own ATR instead,
# so it self-calibrates regardless of what ASIA_X actually trades at.
COUNTER_MIN_ADVERSE_ATR = 0.25

COUNTER_MAX_VOLATILITY_PERCENTILE = 0.95
COUNTER_MIN_CONSISTENCY = 0.60
COUNTER_MIN_AGREEMENT = 2


# ============================================================
# RISK MANAGEMENT
# ============================================================

MAX_CONSECUTIVE_LOSSES = 5     # pause trading after this many losses in a row
SESSION_LOSS_LIMIT = -12.0     # pause trading if combined session P/L drops to this
MAX_TRADES_PER_SESSION: Optional[int] = None   # e.g. 200, or None for unlimited

# Reconnect behavior
MAX_RECONNECT_ATTEMPTS = 5
STALL_TIMEOUT_SECONDS = 30     # reload page if no quotes arrive for this long


# ============================================================
# SESSION CSV
# ============================================================

SESSION_TIME = datetime.now().strftime("%Y%m%d_%H%M%S")
CSV_PATH = DATA_DIR / f"paper_trades_v6_{PAIR}_{SESSION_TIME}.csv"


# ============================================================
# CONFIG SANITY CHECKS
# ============================================================

def validate_config():
    problems = []

    if not (0 <= MIN_VOLATILITY_PERCENTILE < MAX_VOLATILITY_PERCENTILE <= 1):
        problems.append("volatility percentile bounds are invalid")

    if MIN_AGREEMENT < 1:
        problems.append("MIN_AGREEMENT must be >= 1")

    if TRADE_DURATION <= COUNTER_TRIGGER:
        problems.append("COUNTER_TRIGGER must be before TRADE_DURATION")

    if COUNTER_TRIGGER + COUNTER_DURATION > TRADE_DURATION + 1e-9:
        problems.append("counter window extends past the original trade's expiry")

    if not (0 < PAYOUT < 1):
        problems.append("PAYOUT must be between 0 and 1")

    if problems:
        for p in problems:
            logger.error("CONFIG PROBLEM: %s", p)
        raise SystemExit("Refusing to start with invalid configuration.")


# ============================================================
# DATA STRUCTURES
# ============================================================

@dataclass
class Signal:
    strategy: str
    direction: int  # +1 BUY, -1 SELL, 0 NONE
    reason: str


# ============================================================
# QUOTE PARSER
# ============================================================

def parse_quote(payload):
    try:
        if isinstance(payload, bytes):
            payload = payload.decode("utf-8", errors="replace")

        data = json.loads(payload)

        if not isinstance(data, list):
            data = [data]

        for event in data:
            if not isinstance(event, dict) or event.get("e") != 1:
                continue

            data_field = event.get("d")
            if not isinstance(data_field, list):
                continue

            for item in data_field:
                if not isinstance(item, dict) or item.get("p") != PAIR:
                    continue

                timestamp = item.get("t")
                price = item.get("q")

                if timestamp is None or price is None:
                    continue

                return float(timestamp), float(price)

    except Exception:
        logger.debug("Failed to parse quote payload", exc_info=True)

    return None


# ============================================================
# INDICATOR HELPERS
# ============================================================

def safe_div(a, b):
    if isinstance(a, pd.Series):
        b = pd.Series(b, index=a.index)
        return (
            a.astype(float)
            .div(b.where(b.abs() > 1e-12))
            .replace([np.inf, -np.inf], np.nan)
            .fillna(0)
        )

    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    return np.divide(a, b, out=np.zeros_like(a), where=np.abs(b) > 1e-12)


def ema(series, period):
    return series.ewm(span=period, adjust=False, min_periods=period).mean()


def sma(series, period):
    return series.rolling(period, min_periods=period).mean()


def wma(series, period):
    """Vectorized weighted moving average (replaces slow rolling().apply())."""
    weights = np.arange(1, period + 1, dtype=float)
    weights /= weights.sum()

    values = series.to_numpy(dtype=float)
    result = np.full(len(values), np.nan)

    if len(values) >= period:
        conv = np.convolve(values, weights[::-1], mode="valid")
        result[period - 1:] = conv

    return pd.Series(result, index=series.index)


def rsi(series, period=14):
    delta = series.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)

    avg_gain = gain.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
    avg_loss = loss.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()

    rs = safe_div(avg_gain, avg_loss)
    return (100 - 100 / (1 + rs)).fillna(50)


def stochastic(high, low, close, period=8):
    lowest = low.rolling(period, min_periods=period).min()
    highest = high.rolling(period, min_periods=period).max()

    k = 100 * safe_div(close - lowest, highest - lowest)
    d = k.rolling(3, min_periods=3).mean()
    return k, d


def true_range(df):
    prev_close = df["close"].shift(1)
    return pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)


def atr(df, period=7):
    return true_range(df).rolling(period, min_periods=period).mean()


def adx(df, period=7):
    high = df["high"]
    low = df["low"]

    up_move = high.diff()
    down_move = -low.diff()

    plus_dm = pd.Series(
        np.where((up_move > down_move) & (up_move > 0), up_move, 0.0), index=df.index
    )
    minus_dm = pd.Series(
        np.where((down_move > up_move) & (down_move > 0), down_move, 0.0), index=df.index
    )

    tr = true_range(df)
    atr_value = tr.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()

    plus_smoothed = plus_dm.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
    minus_smoothed = minus_dm.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()

    plus_di = 100 * safe_div(plus_smoothed, atr_value)
    minus_di = 100 * safe_div(minus_smoothed, atr_value)

    denom = plus_di + minus_di
    dx = pd.Series(
        np.where(denom > 1e-12, 100 * (plus_di - minus_di).abs() / denom, 0), index=df.index
    )

    adx_value = dx.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
    return adx_value, plus_di, minus_di


def parabolic_sar(df, step=0.02, max_step=0.2):
    high = df["high"].to_numpy(dtype=float)
    low = df["low"].to_numpy(dtype=float)

    n = len(df)
    psar = np.zeros(n, dtype=float)

    if n == 0:
        return pd.Series(psar, index=df.index)

    bullish = True
    acceleration = step
    extreme = high[0]
    psar[0] = low[0]

    for i in range(1, n):
        prev = psar[i - 1]
        psar[i] = prev + acceleration * (extreme - prev)

        if bullish:
            if i >= 2:
                psar[i] = min(psar[i], low[i - 1], low[i - 2])
            else:
                psar[i] = min(psar[i], low[i - 1])

            if low[i] < psar[i]:
                bullish = False
                psar[i] = extreme
                extreme = low[i]
                acceleration = step
            elif high[i] > extreme:
                extreme = high[i]
                acceleration = min(max_step, acceleration + step)
        else:
            if i >= 2:
                psar[i] = max(psar[i], high[i - 1], high[i - 2])
            else:
                psar[i] = max(psar[i], high[i - 1])

            if high[i] > psar[i]:
                bullish = True
                psar[i] = extreme
                extreme = high[i]
                acceleration = step
            elif low[i] < extreme:
                extreme = low[i]
                acceleration = min(max_step, acceleration + step)

    return pd.Series(psar, index=df.index)


def supertrend(df, period=7, multiplier=2.0):
    """Numpy-based (was pandas .iloc[i] assignment in a loop -- slow)."""
    atr_value = atr(df, period).to_numpy(dtype=float)

    high = df["high"].to_numpy(dtype=float)
    low = df["low"].to_numpy(dtype=float)
    close = df["close"].to_numpy(dtype=float)

    n = len(df)
    hl2 = (high + low) / 2.0

    upper = hl2 + multiplier * atr_value
    lower = hl2 - multiplier * atr_value

    final_upper = upper.copy()
    final_lower = lower.copy()

    direction = np.zeros(n, dtype=int)
    result = np.full(n, np.nan)

    for i in range(1, n):
        if not np.isnan(final_upper[i - 1]):
            if upper[i] < final_upper[i - 1] or close[i - 1] > final_upper[i - 1]:
                final_upper[i] = upper[i]
            else:
                final_upper[i] = final_upper[i - 1]

        if not np.isnan(final_lower[i - 1]):
            if lower[i] > final_lower[i - 1] or close[i - 1] < final_lower[i - 1]:
                final_lower[i] = lower[i]
            else:
                final_lower[i] = final_lower[i - 1]

        if direction[i - 1] <= 0:
            direction[i] = 1 if close[i] > final_upper[i] else -1
        else:
            direction[i] = -1 if close[i] < final_lower[i] else 1

        result[i] = final_lower[i] if direction[i] == 1 else final_upper[i]

    return pd.Series(result, index=df.index), pd.Series(direction, index=df.index)


def heikin_ashi(df):
    """Numpy-based (was pandas .iloc[i] assignment in a loop -- slow)."""
    o = df["open"].to_numpy(dtype=float)
    h = df["high"].to_numpy(dtype=float)
    l = df["low"].to_numpy(dtype=float)
    c = df["close"].to_numpy(dtype=float)

    ha_close = (o + h + l + c) / 4.0
    ha_open = np.empty(len(df), dtype=float)

    if len(df):
        ha_open[0] = (o[0] + c[0]) / 2.0
        for i in range(1, len(df)):
            ha_open[i] = (ha_open[i - 1] + ha_close[i - 1]) / 2.0

    ha_green = ha_close > ha_open

    return (
        pd.Series(ha_open, index=df.index),
        pd.Series(ha_close, index=df.index),
        pd.Series(ha_green, index=df.index),
    )


def volatility_percentile(vol_series, lookback):
    """Rank each volatility reading against its own recent history (0-1).

    Replaces v5's fixed epsilon thresholds, which were too small to
    reject anything on most real price scales.
    """
    def _pct_rank(window):
        if window.isna().all():
            return np.nan
        current = window.iloc[-1]
        valid = window.dropna()
        if len(valid) < 5:
            return np.nan
        return float((valid <= current).mean())

    return vol_series.rolling(lookback, min_periods=5).apply(_pct_rank, raw=False)


# ============================================================
# INDICATOR ENGINE
# ============================================================

def calculate_indicators(bars):
    df = bars.copy()

    close = df["close"]
    high = df["high"]
    low = df["low"]

    for n in [1, 2, 3, 5, 10]:
        df[f"ret_{n}"] = close.pct_change(n)

    df["acceleration"] = df["ret_1"] - df["ret_3"] / 3.0
    df["volatility"] = df["ret_1"].rolling(10, min_periods=5).std()
    df["volatility_pctl"] = volatility_percentile(df["volatility"], VOLATILITY_LOOKBACK)

    df["wma5"] = wma(close, 5)
    df["wma20"] = wma(close, 20)

    df["adx"], df["plus_di"], df["minus_di"] = adx(df, 7)

    df["ema_fast"] = ema(close, 12)
    df["ema_slow"] = ema(close, 24)

    df["stoch_k"], df["stoch_d"] = stochastic(high, low, close, 8)

    ema11 = ema(close, 11)
    df["bulls"] = high - ema11
    df["bears"] = low - ema11

    df["psar"] = parabolic_sar(df)
    df["atr"] = atr(df, 7)
    df["supertrend"], df["super_dir"] = supertrend(df, 7, 2.0)

    df["jaw"] = sma(close, 13).shift(8)
    df["teeth"] = sma(close, 8).shift(5)
    df["lips"] = sma(close, 5).shift(3)

    median = (high + low) / 2
    df["ao"] = sma(median, 5) - sma(median, 13)

    df["macd_fast"] = ema(close, 6)
    df["macd_slow"] = ema(close, 13)
    df["macd"] = df["macd_fast"] - df["macd_slow"]
    df["macd_signal"] = ema(df["macd"], 4)
    df["macd_hist"] = df["macd"] - df["macd_signal"]

    hh = high.rolling(8, min_periods=8).max()
    ll = low.rolling(8, min_periods=8).min()
    df["willr"] = -100 * safe_div(hh - close, hh - ll)

    df["rsi"] = rsi(close, 7)

    df["ha_open"], df["ha_close"], df["ha_green"] = heikin_ashi(df)

    return df


# ============================================================
# STRATEGIES (unchanged logic from v5 -- these are fine as-is)
# ============================================================

def strategy_mountain(df):
    if len(df) < 3:
        return 0, ""

    r = df.iloc[-1]
    p = df.iloc[-2]

    buy = (
        r.close > r.wma5
        and r.plus_di > r.minus_di
        and r.plus_di > p.plus_di
        and r.minus_di < p.minus_di
        and r.adx > 15
    )
    sell = (
        r.close < r.wma5
        and r.minus_di > r.plus_di
        and r.minus_di > p.minus_di
        and r.plus_di < p.plus_di
        and r.adx > 15
    )

    if buy:
        return 1, "WMA +DI/-DI bullish"
    if sell:
        return -1, "WMA +DI/-DI bearish"
    return 0, ""


def strategy_ema_stoch(df):
    r = df.iloc[-1]

    buy = (
        r.close > r.ema_fast
        and r.ema_fast > r.ema_slow
        and r.stoch_k < 35
        and r.stoch_k > r.stoch_d
    )
    sell = (
        r.close < r.ema_fast
        and r.ema_fast < r.ema_slow
        and r.stoch_k > 65
        and r.stoch_k < r.stoch_d
    )

    if buy:
        return 1, "EMA bullish + stochastic recovery"
    if sell:
        return -1, "EMA bearish + stochastic rejection"
    return 0, ""


def strategy_psar(df):
    if len(df) < 2:
        return 0, ""

    r = df.iloc[-1]
    p = df.iloc[-2]

    buy = (
        r.close > r.psar
        and r.bulls > 0 and r.bears > 0
        and r.bulls > p.bulls and r.bears > p.bears
    )
    sell = (
        r.close < r.psar
        and r.bulls < 0 and r.bears < 0
        and r.bulls < p.bulls and r.bears < p.bears
    )

    if buy:
        return 1, "PSAR + Bulls/Bears bullish"
    if sell:
        return -1, "PSAR + Bulls/Bears bearish"
    return 0, ""


def strategy_supertrend(df):
    if len(df) < 2:
        return 0, ""

    r = df.iloc[-1]
    p = df.iloc[-2]

    if r.super_dir == 1 and p.super_dir == -1:
        return 1, "Supertrend bullish flip"
    if r.super_dir == -1 and p.super_dir == 1:
        return -1, "Supertrend bearish flip"
    if r.super_dir == 1 and r.ret_5 > 0:
        return 1, "Supertrend bullish momentum"
    if r.super_dir == -1 and r.ret_5 < 0:
        return -1, "Supertrend bearish momentum"
    return 0, ""


def strategy_alligator(df):
    if len(df) < 2:
        return 0, ""

    r = df.iloc[-1]
    p = df.iloc[-2]

    buy = r.lips > r.teeth > r.jaw and r.ao > 0 and r.ao > p.ao
    sell = r.lips < r.teeth < r.jaw and r.ao < 0 and r.ao < p.ao

    if buy:
        return 1, "Alligator bullish + AO"
    if sell:
        return -1, "Alligator bearish + AO"
    return 0, ""


def strategy_safari(df):
    if len(df) < 2:
        return 0, ""

    r = df.iloc[-1]
    p = df.iloc[-2]

    buy = (
        r.willr > -50 and r.willr > p.willr
        and r.macd > 0 and r.macd_hist > 0 and r.macd_hist > p.macd_hist
    )
    sell = (
        r.willr < -50 and r.willr < p.willr
        and r.macd < 0 and r.macd_hist < 0 and r.macd_hist < p.macd_hist
    )

    if buy:
        return 1, "Williams + MACD bullish"
    if sell:
        return -1, "Williams + MACD bearish"
    return 0, ""


def strategy_heikin(df):
    if len(df) < 3:
        return 0, ""

    r = df.iloc[-1]
    p = df.iloc[-2]

    buy = (
        r.ha_green and not p.ha_green
        and r.stoch_k > 20 and p.stoch_k <= 20
        and r.macd > 0 and p.macd <= 0
    )
    sell = (
        not r.ha_green and p.ha_green
        and r.stoch_k < 80 and p.stoch_k >= 80
        and r.macd < 0 and p.macd >= 0
    )

    if buy:
        return 1, "Heikin + stochastic + MACD bullish"
    if sell:
        return -1, "Heikin + stochastic + MACD bearish"
    return 0, ""


def strategy_microstructure(df):
    r = df.iloc[-1]

    bullish = (
        r.ret_1 > 0 and r.ret_3 > 0 and r.ret_5 > 0
        and r.acceleration >= 0 and r.rsi >= 50
    )
    bearish = (
        r.ret_1 < 0 and r.ret_3 < 0 and r.ret_5 < 0
        and r.acceleration <= 0 and r.rsi <= 50
    )

    if bullish:
        return 1, "short-term bullish momentum"
    if bearish:
        return -1, "short-term bearish momentum"
    return 0, ""


STRATEGIES = [
    ("mountain_stream", strategy_mountain),
    ("ema_stochastic", strategy_ema_stoch),
    ("bulls_bears_psar", strategy_psar),
    ("supertrend", strategy_supertrend),
    # "alligator_ao" (strategy_alligator) removed from the active vote as of
    # v6.1: across 3 live paper sessions (70 decided trades) it scored a
    # 22.2% win rate over 18 appearances, well below every other strategy
    # and far below breakeven. Function kept below in case you want to
    # re-test it in isolation later -- just don't re-add it to this list
    # without fresh evidence it's actually contributing.
    ("safari", strategy_safari),
    ("heikin_stoch_macd", strategy_heikin),
    ("microstructure", strategy_microstructure),
]

# Disabled strategies -- kept for reference/re-testing, not in the active vote.
DISABLED_STRATEGIES = [
    ("alligator_ao", strategy_alligator),
]


def get_strategy_votes(df):
    signals = []
    for name, function in STRATEGIES:
        try:
            direction, reason = function(df)
        except Exception:
            logger.debug("Strategy %s raised an exception", name, exc_info=True)
            direction, reason = 0, ""

        if direction != 0:
            signals.append(Signal(strategy=name, direction=direction, reason=reason))

    return signals


def get_full_vote_snapshot(df):
    """Directions for every active strategy, including 0 (no signal).

    v5/v6.0 only logged the names of strategies that agreed with the
    winning direction, so post-hoc analysis could never answer "what
    would agreement have looked like without strategy X" -- that
    information just wasn't recorded. This snapshot fixes that going
    forward: every trade's CSV row now carries a complete picture of
    what all active strategies were saying at signal time.
    """
    parts = []
    for name, function in STRATEGIES:
        try:
            direction, _ = function(df)
        except Exception:
            direction = 0
        parts.append(f"{name}:{direction:+d}")
    return "|".join(parts)


def calculate_consistency(df, direction):
    if len(df) < 6:
        return 0.0

    recent = df["ret_1"].tail(8).dropna()
    if len(recent) < 5:
        return 0.0

    if direction == 1:
        return float((recent > 0).mean())
    return float((recent < 0).mean())


# ============================================================
# V6 QUALITY FILTER
# ============================================================

def evaluate_quality(df, direction, signals):
    if len(df) < 30:
        return False, "not enough history"

    r = df.iloc[-1]

    buy_votes = sum(s.direction == 1 for s in signals)
    sell_votes = sum(s.direction == -1 for s in signals)

    score = buy_votes if direction == 1 else sell_votes
    opposite = sell_votes if direction == 1 else buy_votes

    if score < MIN_AGREEMENT:
        return False, "less than minimum agreeing strategies"

    if score - opposite < MIN_VOTE_ADVANTAGE:
        return False, "weak vote advantage"

    vol_pctl = r.volatility_pctl
    if pd.isna(vol_pctl):
        return False, "insufficient volatility history"
    if vol_pctl < MIN_VOLATILITY_PERCENTILE:
        return False, "market too quiet (low volatility percentile)"
    if vol_pctl > MAX_VOLATILITY_PERCENTILE:
        return False, "market too unstable (high volatility percentile)"

    consistency = calculate_consistency(df, direction)
    if consistency < MIN_DIRECTION_CONSISTENCY:
        return False, "poor direction consistency"

    ret5 = r.ret_5
    if pd.isna(ret5):
        return False, "5s momentum unavailable"

    momentum_score = abs(ret5) / max(r.volatility, 1e-12)
    if momentum_score < MIN_MOMENTUM_SCORE:
        return False, "weak normalized momentum"

    if direction == 1 and ret5 <= 0:
        return False, "votes bullish but momentum bearish"
    if direction == -1 and ret5 >= 0:
        return False, "votes bearish but momentum bullish"

    if abs(r.ret_1) > MAX_SINGLE_MOVE:
        return False, "single tick/bar movement too large"

    return True, "V6 quality passed"


def generate_signal(df):
    signals = get_strategy_votes(df)
    if not signals:
        return None

    buy_votes = sum(s.direction == 1 for s in signals)
    sell_votes = sum(s.direction == -1 for s in signals)

    if buy_votes >= MIN_AGREEMENT and buy_votes > sell_votes:
        direction = 1
    elif sell_votes >= MIN_AGREEMENT and sell_votes > buy_votes:
        direction = -1
    else:
        return None

    passed, reason = evaluate_quality(df, direction, signals)
    if not passed:
        return None

    r = df.iloc[-1]

    return {
        "direction": direction,
        "timestamp": float(r.timestamp),
        "price": float(r.close),
        "signals": signals,
        "buy_votes": buy_votes,
        "sell_votes": sell_votes,
        "consistency": calculate_consistency(df, direction),
        "volatility": float(r.volatility),
        "volatility_pctl": float(r.volatility_pctl),
        "momentum": float(r.ret_5),
        "reason": reason,
        "all_votes": get_full_vote_snapshot(df),
    }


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
        self.bars = deque(maxlen=120)

    def process(self, timestamp, price):
        second = int(timestamp)
        completed = None

        if self.current_second is not None and second != self.current_second:
            completed = {
                "timestamp": float(self.current_second + 1),
                "open": self.open,
                "high": self.high,
                "low": self.low,
                "close": self.close,
            }
            self.bars.append(completed)
            self.open = self.high = self.low = self.close = None

        if self.current_second != second:
            self.current_second = second
            self.open = self.high = self.low = self.close = price
        else:
            self.high = max(self.high, price)
            self.low = min(self.low, price)
            self.close = price

        return completed

    def dataframe(self):
        if not self.bars:
            return pd.DataFrame()
        return pd.DataFrame(list(self.bars))


# ============================================================
# RISK MANAGER
# ============================================================

@dataclass
class RiskManager:
    max_consecutive_losses: int = MAX_CONSECUTIVE_LOSSES
    session_loss_limit: float = SESSION_LOSS_LIMIT
    max_trades_per_session: Optional[int] = MAX_TRADES_PER_SESSION

    consecutive_losses: int = 0
    session_trades: int = 0
    session_pnl: float = 0.0
    paused: bool = False
    pause_reason: str = ""

    def record_result(self, combined_pnl: float):
        self.session_trades += 1
        self.session_pnl += combined_pnl

        if combined_pnl < 0:
            self.consecutive_losses += 1
        else:
            self.consecutive_losses = 0

        self._check_limits()

    def _check_limits(self):
        if self.paused:
            return

        if self.consecutive_losses >= self.max_consecutive_losses:
            self.paused = True
            self.pause_reason = f"{self.consecutive_losses} consecutive losses"

        elif self.session_pnl <= self.session_loss_limit:
            self.paused = True
            self.pause_reason = f"session loss limit reached ({self.session_pnl:.2f})"

        elif self.max_trades_per_session and self.session_trades >= self.max_trades_per_session:
            self.paused = True
            self.pause_reason = "session trade cap reached"

        if self.paused:
            logger.warning("RISK MANAGER PAUSED TRADING: %s", self.pause_reason)

    def trading_allowed(self) -> bool:
        return not self.paused


# ============================================================
# PAPER TRADER
# ============================================================

class PaperTrader:
    def __init__(self):
        self.quotes = deque(maxlen=5000)
        self.bar_engine = BarEngine()
        self.active_trade = None
        self.trade_id = 0
        self.cooldown_until = 0.0
        self.risk_manager = RiskManager()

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

        self.file = open(CSV_PATH, "w", newline="", encoding="utf-8")
        self.writer = csv.writer(self.file)
        self.writer.writerow(
            [
                "trade_id", "trade_type", "parent_trade_id", "direction",
                "entry_timestamp", "entry_price", "expiry_timestamp", "expiry_price",
                "result", "pnl", "buy_votes", "sell_votes", "strategy_score",
                "strategies", "consistency", "volatility", "volatility_pctl",
                "momentum", "counter_triggered", "original_entry",
                "original_price_at_10s", "combined_pnl",
                "all_votes_at_entry", "all_votes_at_counter",
            ]
        )
        self.file.flush()

    # ========================================================
    # QUOTE HANDLING
    # ========================================================

    def process_quote(self, timestamp, price):
        self.quotes.append({"timestamp": timestamp, "price": price})

        # --------------------------------------------------
        # CRITICAL FIX (v6): always feed the bar engine, even
        # while a trade is active or in cooldown. v5 skipped
        # this, silently creating multi-second gaps in the bar
        # series every single trade cycle.
        # --------------------------------------------------
        completed = self.bar_engine.process(timestamp, price)

        if self.active_trade:
            if timestamp >= self.active_trade["expiry_timestamp"]:
                self.complete_trade(timestamp, price)
                return

            if (
                COUNTER_ENABLED
                and not self.active_trade["counter_checked"]
                and timestamp >= self.active_trade["counter_timestamp"]
            ):
                self.active_trade["counter_checked"] = True
                self.evaluate_counter(timestamp, price)

            return

        if timestamp < self.cooldown_until:
            return

        if not self.risk_manager.trading_allowed():
            return

        if completed is None:
            return

        bars = self.bar_engine.dataframe()
        if len(bars) < 35:
            return

        bars = calculate_indicators(bars)
        signal = generate_signal(bars)

        if signal is None:
            return

        self.start_trade(signal)

    # ========================================================
    # START ORIGINAL TRADE
    # ========================================================

    def start_trade(self, signal):
        self.trade_id += 1
        self.signals += 1

        direction = signal["direction"]
        direction_name = "BUY" if direction == 1 else "SELL"

        strategies = [s.strategy for s in signal["signals"] if s.direction == direction]

        self.active_trade = {
            "trade_id": self.trade_id,
            "direction": direction,
            "entry_timestamp": signal["timestamp"],
            "entry_price": signal["price"],
            "expiry_timestamp": signal["timestamp"] + TRADE_DURATION,
            "counter_timestamp": signal["timestamp"] + COUNTER_TRIGGER,
            "counter_checked": False,
            "counter_triggered": False,
            "buy_votes": signal["buy_votes"],
            "sell_votes": signal["sell_votes"],
            "strategy_score": len(strategies),
            "strategies": "|".join(strategies),
            "consistency": signal["consistency"],
            "volatility": signal["volatility"],
            "volatility_pctl": signal["volatility_pctl"],
            "momentum": signal["momentum"],
            "all_votes": signal["all_votes"],
        }

        logger.info(
            "[TRADE #%d] %s entry=%.6f votes=BUY%d/SELL%d agreement=%d "
            "momentum=%+.8f vol_pctl=%.2f consistency=%.2f%% expiry=+%.0fs [PAPER ONLY]",
            self.trade_id,
            direction_name,
            signal["price"],
            signal["buy_votes"],
            signal["sell_votes"],
            len(strategies),
            signal["momentum"],
            signal["volatility_pctl"],
            signal["consistency"] * 100,
            TRADE_DURATION,
        )

    # ========================================================
    # COUNTER
    # ========================================================

    def evaluate_counter(self, timestamp, current_price):
        trade = self.active_trade
        if trade is None:
            return

        original_direction = trade["direction"]
        entry_price = trade["entry_price"]

        if original_direction == 1:
            losing = current_price < entry_price
        else:
            losing = current_price > entry_price

        logger.info(
            "[COUNTER CHECK #%d] entry=%.6f price@10s=%.6f",
            trade["trade_id"], entry_price, current_price,
        )

        if COUNTER_REQUIRE_LOSING and not losing:
            logger.info("NO COUNTER: original trade is not losing.")
            return

        bars = self.bar_engine.dataframe()
        if len(bars) < 35:
            logger.info("NO COUNTER: insufficient history.")
            return

        bars = calculate_indicators(bars)
        r = bars.iloc[-1]

        current_atr = r.atr
        if pd.isna(current_atr) or current_atr <= 1e-12:
            logger.info("NO COUNTER: ATR unavailable.")
            return

        adverse_atr_units = abs(current_price - entry_price) / current_atr
        if adverse_atr_units < COUNTER_MIN_ADVERSE_ATR:
            logger.info(
                "NO COUNTER: adverse movement too small (%.2f ATR).", adverse_atr_units
            )
            return

        vol_pctl = r.volatility_pctl
        if pd.isna(vol_pctl):
            logger.info("NO COUNTER: volatility percentile unavailable.")
            return
        if vol_pctl > COUNTER_MAX_VOLATILITY_PERCENTILE:
            logger.info("NO COUNTER: market too unstable (vol_pctl=%.2f).", vol_pctl)
            return

        counter_direction = -original_direction
        consistency = calculate_consistency(bars, counter_direction)
        if consistency < COUNTER_MIN_CONSISTENCY:
            logger.info("NO COUNTER: consistency=%.2f%%.", consistency * 100)
            return

        signals = get_strategy_votes(bars)
        counter_votes = [s for s in signals if s.direction == counter_direction]
        counter_score = len(counter_votes)

        if counter_score < COUNTER_MIN_AGREEMENT:
            logger.info("NO COUNTER: only %d opposite votes.", counter_score)
            return

        counter_direction_name = "BUY" if counter_direction == 1 else "SELL"
        counter_expiry = timestamp + COUNTER_DURATION

        trade["counter_triggered"] = True
        self.counter_count += 1

        logger.info(
            "[COUNTER #%d] %s entry=%.6f votes=%d consistency=%.2f%% "
            "adverse=%.2f ATR expiry=+%.0fs [PAPER ONLY]",
            trade["trade_id"], counter_direction_name, current_price,
            counter_score, consistency * 100, adverse_atr_units, COUNTER_DURATION,
        )

        trade["counter"] = {
            "direction": counter_direction,
            "entry_timestamp": timestamp,
            "entry_price": current_price,
            "expiry_timestamp": counter_expiry,
            "score": counter_score,
            "consistency": consistency,
            "volatility_pctl": vol_pctl,
            "strategies": "|".join(s.strategy for s in counter_votes),
            "all_votes": get_full_vote_snapshot(bars),
        }

    # ========================================================
    # COMPLETE ORIGINAL + COUNTER
    # ========================================================

    def complete_trade(self, timestamp, expiry_price):
        trade = self.active_trade
        if trade is None:
            return

        entry_price = trade["entry_price"]
        direction = trade["direction"]

        if direction == 1:
            result = "WIN" if expiry_price > entry_price else ("LOSS" if expiry_price < entry_price else "TIE")
        else:
            result = "WIN" if expiry_price < entry_price else ("LOSS" if expiry_price > entry_price else "TIE")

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

        counter_pnl = 0.0
        counter_result = ""
        counter = trade.get("counter")

        if counter:
            counter_entry = counter["entry_price"]
            counter_direction = counter["direction"]

            if counter_direction == 1:
                counter_result = "WIN" if expiry_price > counter_entry else ("LOSS" if expiry_price < counter_entry else "TIE")
            else:
                counter_result = "WIN" if expiry_price < counter_entry else ("LOSS" if expiry_price > counter_entry else "TIE")

            if counter_result == "WIN":
                counter_pnl = PAYOUT
                self.counter_wins += 1
            elif counter_result == "LOSS":
                counter_pnl = -1.0
                self.counter_losses += 1

            self.counter_pnl += counter_pnl

        combined_pnl = pnl + counter_pnl

        self.writer.writerow(
            [
                trade["trade_id"], "ORIGINAL", "",
                "BUY" if direction == 1 else "SELL",
                f"{trade['entry_timestamp']:.3f}", f"{entry_price:.6f}",
                f"{trade['expiry_timestamp']:.3f}", f"{expiry_price:.6f}",
                result, f"{pnl:.2f}",
                trade["buy_votes"], trade["sell_votes"], trade["strategy_score"],
                trade["strategies"], f"{trade['consistency']:.4f}",
                f"{trade['volatility']:.8f}", f"{trade['volatility_pctl']:.4f}",
                f"{trade['momentum']:.8f}",
                "YES" if counter else "NO",
                f"{entry_price:.6f}",
                f"{counter['entry_price']:.6f}" if counter else "",
                f"{combined_pnl:.2f}",
                trade.get("all_votes", ""),
                counter.get("all_votes", "") if counter else "",
            ]
        )
        self.file.flush()

        logger.info(
            "[RESULT #%d] %s %+.2f entry=%.6f exit=%.6f%s combined=%+.2f total=%+.2f",
            trade["trade_id"], result, pnl, entry_price, expiry_price,
            f" counter={counter_result}{counter_pnl:+.2f}" if counter else "",
            combined_pnl, self.total_pnl + self.counter_pnl,
        )

        self.risk_manager.record_result(combined_pnl)

        self.cooldown_until = timestamp + COOLDOWN
        self.active_trade = None

    # ========================================================
    # SUMMARY / CLOSE
    # ========================================================

    def summary(self):
        decided = self.wins + self.losses
        win_rate = self.wins / decided if decided else 0.0

        counter_decided = self.counter_wins + self.counter_losses
        counter_rate = self.counter_wins / counter_decided if counter_decided else 0.0

        combined = self.total_pnl + self.counter_pnl

        logger.info("=" * 70)
        logger.info("PAPER TRADER V6 SUMMARY")
        logger.info("=" * 70)
        logger.info("Signals:             %d", self.signals)
        logger.info("Original trades:     %d", self.trades)
        logger.info("Original wins:       %d", self.wins)
        logger.info("Original losses:     %d", self.losses)
        logger.info("Original ties:       %d", self.ties)
        logger.info("Original win rate:   %.2f%%", win_rate * 100)
        logger.info("Counters:            %d", self.counter_count)
        logger.info("Counter wins:        %d", self.counter_wins)
        logger.info("Counter losses:      %d", self.counter_losses)
        logger.info("Counter win rate:    %.2f%%", counter_rate * 100)
        logger.info("Original P/L:        %+.2f", self.total_pnl)
        logger.info("Counter P/L:         %+.2f", self.counter_pnl)
        logger.info("Combined P/L:        %+.2f", combined)
        logger.info("Break-even win rate: %.2f%%", BREAK_EVEN * 100)
        logger.info("Status:              %s break-even", "ABOVE" if win_rate >= BREAK_EVEN else "BELOW")
        if self.risk_manager.paused:
            logger.info("Risk manager:        PAUSED (%s)", self.risk_manager.pause_reason)
        logger.info("CSV:                 %s", CSV_PATH)
        logger.info("=" * 70)

    def close(self):
        try:
            self.file.flush()
            self.file.close()
        except Exception:
            logger.debug("Error closing CSV file", exc_info=True)


# ============================================================
# LIVE SESSION (with reconnect / stall handling)
# ============================================================

class StopRequested(Exception):
    """Raised to unwind out of the reconnect loop on a clean shutdown."""


def run_session(trader: PaperTrader, stop_flag):
    connection_state = {"connected": False, "last_quote_time": time.time()}

    with sync_playwright() as p:
        context = p.chromium.launch_persistent_context(user_data_dir=PROFILE_DIR, headless=False)
        page = context.pages[0] if context.pages else context.new_page()

        def websocket_handler(ws):
            connection_state["connected"] = True
            logger.info("WebSocket connected: %s", ws.url)

            def frame_handler(payload):
                result = parse_quote(payload)
                if result is None:
                    return
                connection_state["last_quote_time"] = time.time()
                ts, price = result
                trader.process_quote(ts, price)

            def close_handler():
                connection_state["connected"] = False
                logger.warning("WebSocket closed")

            ws.on("framereceived", frame_handler)
            ws.on("close", close_handler)

        page.on("websocket", websocket_handler)
        page.on("close", lambda: connection_state.update(connected=False))

        logger.info("Opening platform: %s", PLATFORM_URL)
        page.goto(PLATFORM_URL, wait_until="domcontentloaded")
        logger.info("Page title: %s", page.title())
        logger.info("Listening for live quotes. Paper trading only.")

        try:
            while True:
                if stop_flag():
                    raise StopRequested()

                page.wait_for_timeout(100)

                idle_for = time.time() - connection_state["last_quote_time"]
                if idle_for > STALL_TIMEOUT_SECONDS:
                    logger.warning(
                        "No quotes received for %.0fs, reloading page.", idle_for
                    )
                    page.reload(wait_until="domcontentloaded")
                    connection_state["last_quote_time"] = time.time()

        except KeyboardInterrupt:
            logger.info("Stopping (keyboard interrupt).")
            raise StopRequested()

        finally:
            context.close()


def main():
    validate_config()

    trader = PaperTrader()

    logger.info("=" * 70)
    logger.info("15-SECOND V6 LIVE PAPER TRADER")
    logger.info("=" * 70)
    logger.info("Pair:                 %s", PAIR)
    logger.info("Main expiry:          %.0fs", TRADE_DURATION)
    logger.info("Counter trigger:      +%.0fs", COUNTER_TRIGGER)
    logger.info("Counter expiry:       %.0fs", COUNTER_DURATION)
    logger.info("Payout:               %.2f (break-even win rate %.2f%%)", PAYOUT, BREAK_EVEN * 100)
    logger.info("Min agreement:        %d", MIN_AGREEMENT)
    logger.info("Vote advantage:       %d", MIN_VOTE_ADVANTAGE)
    logger.info("Risk: max consecutive losses=%d, session loss limit=%.2f",
                 MAX_CONSECUTIVE_LOSSES, SESSION_LOSS_LIMIT)
    logger.info("LIVE EXECUTION:       DISABLED (paper trading only)")
    logger.info("CSV:                  %s", CSV_PATH)
    logger.info("=" * 70)

    stop = {"flag": False}

    def handle_signal(signum, frame):
        logger.info("Received signal %s, shutting down gracefully.", signum)
        stop["flag"] = True

    signal.signal(signal.SIGINT, handle_signal)
    signal.signal(signal.SIGTERM, handle_signal)

    attempt = 0
    try:
        while attempt <= MAX_RECONNECT_ATTEMPTS and not stop["flag"]:
            try:
                run_session(trader, stop_flag=lambda: stop["flag"])
                break  # StopRequested is the only clean exit path from run_session

            except StopRequested:
                break

            except PlaywrightError as exc:
                attempt += 1
                backoff = min(30, 2 ** attempt)
                logger.error(
                    "Playwright/browser error (%s). Reconnect attempt %d/%d in %ds.",
                    exc, attempt, MAX_RECONNECT_ATTEMPTS, backoff,
                )
                time.sleep(backoff)

            except Exception:
                logger.exception("Unexpected error, stopping.")
                break

        if attempt > MAX_RECONNECT_ATTEMPTS:
            logger.error("Max reconnect attempts exceeded. Giving up.")

    finally:
        trader.summary()
        trader.close()

    logger.info("=" * 70)
    logger.info("V6 PAPER TRADING COMPLETE")
    logger.info("Dataset: %s", CSV_PATH)
    logger.info("=" * 70)


if __name__ == "__main__":
    main()