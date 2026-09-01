"""
Momentum Paper Trader — Research Edition (SIMULATION ONLY)
=============================================================

This tool listens to OlympTrade's live price feed (while you have the
platform open in a browser) and PAPER-TRADES a 15-second momentum
strategy. It never clicks a real trade button and never risks real money.

WHY THIS TOOL DOES NOT PROMISE "EVERY TRADE WINS"
---------------------------------------------------
No strategy can guarantee a win on every trade against a live, randomly
moving price feed -- and binary options in particular are built with a
structural house edge. With an 85% payout:

    win  -> +0.85 * stake
    lose -> -1.00 * stake
    breakeven win rate = 1 / (1 + payout) = 54.05%

That means a *coin flip* strategy (50% right) loses money on average, and
even a strategy that's "usually right" can still be below break-even.
Anything claiming a 100% win rate on a real market is either lying,
overfit to the past, or (rarely) exploiting a bug in the broker -- none of
which this tool will do. What this tool CAN do is measure, honestly,
whether a given signal has any real edge at all, and stop you from
mistaking a lucky streak for one.

WHAT'S DIFFERENT FROM A NAIVE VERSION
----------------------------------------
1. No martingale "counter trades." Doubling stake after a loss doesn't fix
   a losing edge -- it delays the damage and makes the eventual loss
   bigger. Replaced with real risk controls (below).
2. Warm-up period: the first WARMUP_TRADES trades are logged but excluded
   from the "verdict" so early noise isn't mistaken for an edge.
3. Wilson confidence interval on the win rate, so small samples are
   correctly shown as statistically meaningless.
4. A running paper bankroll with:
     - fixed-fractional stake sizing (not martingale)
     - a consecutive-loss circuit breaker (pause, don't chase)
     - a session max-drawdown stop
5. A persistent sessions_summary.csv that accumulates one row per run, so
   you can see whether an edge holds up over time instead of judging a
   strategy from a single sitting.
6. Live order execution is still NOT implemented, on purpose.
"""

import csv
import json
import math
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

# --- Trade parameters ---------------------------------------
TRADE_DURATION = 15.0                       # seconds
PAYOUT = 0.85                                # win pays 0.85x stake
BREAKEVEN_WIN_RATE = 1.0 / (1.0 + PAYOUT)    # 0.5405...

# --- Momentum windows -----------------------------------------
WINDOW_1S, WINDOW_3S, WINDOW_5S, WINDOW_10S = 1.0, 3.0, 5.0, 10.0

# --- Signal thresholds ------------------------------------------
# Tune these only against out-of-sample data (a previous session's
# CSV), never against the run you're currently judging -- otherwise
# you're just curve-fitting to noise.
MIN_MOMENTUM_3S = 0.03
MIN_MOMENTUM_5S = 0.04
MAX_MOMENTUM_3S = 0.30          # don't chase huge spikes
MIN_VOLATILITY = 0.005
MAX_VOLATILITY = 0.30
MIN_CONSISTENCY = 0.70
COOLDOWN = 1.0

# --- Statistical honesty ------------------------------------------
WARMUP_TRADES = 30              # excluded from the verdict, still logged
MIN_TRADES_FOR_VERDICT = 100    # below this, we refuse to call an edge real

# --- Risk management (paper bankroll, in "units") ------------------
STARTING_BANKROLL = 100.0
BASE_STAKE_FRACTION = 0.01              # 1% of current bankroll per trade
MAX_CONSECUTIVE_LOSSES = 4              # pause after this many in a row
LOSS_PAUSE_TRADES = 10                  # signals skipped once paused
SESSION_MAX_DRAWDOWN_FRACTION = 0.20    # stop the session at -20% DD

# --- Files -----------------------------------------------------------
SESSION_TIME = datetime.now().strftime("%Y%m%d_%H%M%S")
TRADE_CSV_PATH = DATA_DIR / f"paper_trades_{PAIR}_{SESSION_TIME}.csv"
SESSION_SUMMARY_CSV_PATH = DATA_DIR / "sessions_summary.csv"


# ============================================================
# QUOTE PARSER  (unchanged wire format from the original tool)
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

                timestamp, price = item.get("t"), item.get("q")
                if timestamp is None or price is None:
                    continue

                return float(timestamp), float(price)

    except Exception:
        pass

    return None


# ============================================================
# STATS HELPERS
# ============================================================

def wilson_interval(wins, total, z=1.96):
    """Wilson score confidence interval for a win rate.

    A raw win rate on a small sample is close to meaningless -- 4/6 wins
    "looks like" 67%, but the true rate could easily be 30% or 90%. This
    gives the honest range instead of a single flattering number.
    """
    if total == 0:
        return (0.0, 1.0)

    phat = wins / total
    denom = 1 + z * z / total
    centre = phat + z * z / (2 * total)
    margin = z * math.sqrt((phat * (1 - phat) + z * z / (4 * total)) / total)

    low = (centre - margin) / denom
    high = (centre + margin) / denom
    return (max(0.0, low), min(1.0, high))


# ============================================================
# PAPER TRADER
# ============================================================

class MomentumTrader:

    def __init__(self):
        self.quotes = deque()
        self.active_trade = None
        self.trade_id = 0

        # Outcome counters, split by warm-up vs validated
        self.warmup_wins = 0
        self.warmup_losses = 0
        self.wins = 0
        self.losses = 0
        self.signal_count = 0

        # Risk state
        self.bankroll = STARTING_BANKROLL
        self.peak_bankroll = STARTING_BANKROLL
        self.consecutive_losses = 0
        self.pause_remaining = 0
        self.halted = False
        self.halt_reason = None
        self.max_drawdown = 0.0

        # Per-trade CSV
        self.file = open(TRADE_CSV_PATH, "w", newline="", encoding="utf-8")
        self.writer = csv.writer(self.file)
        self.writer.writerow([
            "trade_id", "phase", "direction",
            "entry_timestamp", "entry_price",
            "expiry_timestamp", "expiry_price",
            "result", "stake", "pnl", "bankroll_after", "drawdown",
            "momentum_1s", "momentum_3s", "momentum_5s", "momentum_10s",
            "acceleration", "volatility", "direction_consistency",
        ])
        self.file.flush()

    # --------------------------------------------------------
    # Price lookups / features (same math as the original tool)
    # --------------------------------------------------------

    def price_before(self, target_timestamp):
        for q in reversed(self.quotes):
            if q["timestamp"] <= target_timestamp:
                return q["price"]
        return None

    def momentum(self, now, window):
        current_price = self.quotes[-1]["price"]
        old_price = self.price_before(now - window)
        if old_price is None:
            return None
        return current_price - old_price

    def direction_consistency(self, direction, now):
        current_window = [q for q in self.quotes if now - 5.0 <= q["timestamp"] <= now]
        if len(current_window) < 3:
            return None

        positive = negative = 0
        prev_price = current_window[0]["price"]
        for q in current_window[1:]:
            change = q["price"] - prev_price
            if change > 0:
                positive += 1
            elif change < 0:
                negative += 1
            prev_price = q["price"]

        total = positive + negative
        if total == 0:
            return 0.0
        return (positive if direction == "BUY" else negative) / total

    def volatility(self):
        if len(self.quotes) < 5:
            return None
        recent = list(self.quotes)[-30:]
        changes = [abs(recent[i]["price"] - recent[i - 1]["price"]) for i in range(1, len(recent))]
        if not changes:
            return None
        return sum(changes) / len(changes)

    # --------------------------------------------------------
    # Signal generation
    # --------------------------------------------------------

    def generate_signal(self):
        if len(self.quotes) < 10:
            return None

        now = self.quotes[-1]["timestamp"]
        current_price = self.quotes[-1]["price"]

        m1 = self.momentum(now, WINDOW_1S)
        m3 = self.momentum(now, WINDOW_3S)
        m5 = self.momentum(now, WINDOW_5S)
        m10 = self.momentum(now, WINDOW_10S)
        if None in (m1, m3, m5, m10):
            return None

        acceleration = m1 - (m3 / 3.0)

        volatility = self.volatility()
        if volatility is None or not (MIN_VOLATILITY <= volatility <= MAX_VOLATILITY):
            return None

        if m3 >= MIN_MOMENTUM_3S and m5 >= MIN_MOMENTUM_5S and m1 > 0 and m10 > 0:
            direction = "BUY"
        elif m3 <= -MIN_MOMENTUM_3S and m5 <= -MIN_MOMENTUM_5S and m1 < 0 and m10 < 0:
            direction = "SELL"
        else:
            return None

        if abs(m3) > MAX_MOMENTUM_3S:
            return None  # don't chase spikes

        if (direction == "BUY" and acceleration <= 0) or (direction == "SELL" and acceleration >= 0):
            return None

        consistency = self.direction_consistency(direction, now)
        if consistency is None or consistency < MIN_CONSISTENCY:
            return None

        return {
            "direction": direction, "timestamp": now, "price": current_price,
            "m1": m1, "m3": m3, "m5": m5, "m10": m10,
            "acceleration": acceleration, "volatility": volatility,
            "consistency": consistency,
        }

    # --------------------------------------------------------
    # Risk management
    # --------------------------------------------------------

    def current_stake(self):
        return round(self.bankroll * BASE_STAKE_FRACTION, 4)

    def _check_drawdown_halt(self):
        self.peak_bankroll = max(self.peak_bankroll, self.bankroll)
        drawdown = (self.peak_bankroll - self.bankroll) / self.peak_bankroll if self.peak_bankroll > 0 else 0.0
        self.max_drawdown = max(self.max_drawdown, drawdown)
        if drawdown >= SESSION_MAX_DRAWDOWN_FRACTION:
            self.halted = True
            self.halt_reason = f"session drawdown hit {drawdown:.1%} (limit {SESSION_MAX_DRAWDOWN_FRACTION:.0%})"
        return drawdown

    # --------------------------------------------------------
    # Trade lifecycle
    # --------------------------------------------------------

    def start_trade(self, signal):
        self.trade_id += 1
        self.signal_count += 1
        stake = self.current_stake()

        self.active_trade = {
            "trade_id": self.trade_id,
            "direction": signal["direction"],
            "entry_timestamp": signal["timestamp"],
            "entry_price": signal["price"],
            "expiry_timestamp": signal["timestamp"] + TRADE_DURATION,
            "stake": stake,
            "phase": "warmup" if self.trade_id <= WARMUP_TRADES else "validated",
            **{k: signal[k] for k in ("m1", "m3", "m5", "m10", "acceleration", "volatility", "consistency")},
        }

        print(f"\n[TRADE #{self.trade_id}] ({self.active_trade['phase']}) {signal['direction']}  "
              f"stake={stake:.2f}  entry={signal['price']:.4f}  "
              f"m3={signal['m3']:+.4f} m5={signal['m5']:+.4f} "
              f"consistency={signal['consistency']:.0%}")
        print("[PAPER ONLY] No button clicked.")

    def complete_trade(self, expiry_price):
        trade = self.active_trade
        if trade is None:
            return

        entry_price, direction, stake = trade["entry_price"], trade["direction"], trade["stake"]
        won = (expiry_price > entry_price) if direction == "BUY" else (expiry_price < entry_price)

        if won:
            result, pnl = "WIN", stake * PAYOUT
            self.consecutive_losses = 0
        else:
            result, pnl = "LOSS", -stake
            self.consecutive_losses += 1

        self.bankroll += pnl
        drawdown = self._check_drawdown_halt()

        if trade["phase"] == "warmup":
            self.warmup_wins += 1 if won else 0
            self.warmup_losses += 0 if won else 1
        else:
            self.wins += 1 if won else 0
            self.losses += 0 if won else 1

        if self.consecutive_losses >= MAX_CONSECUTIVE_LOSSES:
            self.pause_remaining = LOSS_PAUSE_TRADES
            self.consecutive_losses = 0
            print(f"[RISK] {MAX_CONSECUTIVE_LOSSES} losses in a row -- "
                  f"pausing new trades for the next {LOSS_PAUSE_TRADES} signals.")

        self.writer.writerow([
            trade["trade_id"], trade["phase"], direction,
            f"{trade['entry_timestamp']:.3f}", f"{entry_price:.4f}",
            f"{trade['expiry_timestamp']:.3f}", f"{expiry_price:.4f}",
            result, f"{stake:.4f}", f"{pnl:+.4f}", f"{self.bankroll:.4f}", f"{drawdown:.4f}",
            f"{trade['m1']:.5f}", f"{trade['m3']:.5f}", f"{trade['m5']:.5f}", f"{trade['m10']:.5f}",
            f"{trade['acceleration']:.5f}", f"{trade['volatility']:.5f}", f"{trade['consistency']:.4f}",
        ])
        self.file.flush()

        print(f"[RESULT #{trade['trade_id']}] {result} {pnl:+.2f}  "
              f"bankroll={self.bankroll:.2f}  drawdown={drawdown:.1%}")
        print("-" * 70)

        self.active_trade = None

        if self.halted:
            print(f"[HALT] {self.halt_reason}. No further trades this session.")

    # --------------------------------------------------------
    # Quote processing
    # --------------------------------------------------------

    def process_quote(self, timestamp, price):
        self.quotes.append({"timestamp": timestamp, "price": price})

        cutoff = timestamp - 20.0
        while self.quotes and self.quotes[0]["timestamp"] < cutoff:
            self.quotes.popleft()

        if self.halted:
            return

        if self.active_trade:
            if timestamp >= self.active_trade["expiry_timestamp"]:
                self.complete_trade(price)
            return

        signal = self.generate_signal()
        if signal is None:
            return

        if self.pause_remaining > 0:
            self.pause_remaining -= 1
            print(f"[RISK] Skipping signal -- circuit breaker cooldown "
                  f"({self.pause_remaining} left).")
            return

        self.start_trade(signal)

    # --------------------------------------------------------
    # Summary + persistent session log
    # --------------------------------------------------------

    def summary(self):
        total = self.wins + self.losses
        win_rate = self.wins / total if total else 0.0
        low, high = wilson_interval(self.wins, total)
        roi = (self.bankroll - STARTING_BANKROLL) / STARTING_BANKROLL

        print("\n" + "=" * 70)
        print("MOMENTUM STRATEGY SUMMARY  (validated trades only, warm-up excluded)")
        print("=" * 70)
        print(f"Signals:              {self.signal_count}")
        print(f"Warm-up trades:       {self.warmup_wins + self.warmup_losses} "
              f"(excluded from verdict below)")
        print(f"Validated trades:     {total}")
        print(f"Wins / Losses:        {self.wins} / {self.losses}")
        print(f"Win rate:             {win_rate:.2%}")
        print(f"95% confidence range: {low:.2%} - {high:.2%}")
        print(f"Break-even win rate:  {BREAKEVEN_WIN_RATE:.2%}")
        print(f"Ending bankroll:      {self.bankroll:.2f}  (started {STARTING_BANKROLL:.2f})")
        print(f"Session ROI:          {roi:+.2%}")
        print(f"Max drawdown:         {self.max_drawdown:.1%}")

        if total < MIN_TRADES_FOR_VERDICT:
            print(f"\nStatus: NOT ENOUGH DATA -- fewer than {MIN_TRADES_FOR_VERDICT} "
                  f"validated trades. Any win rate here could easily be noise; "
                  f"run more sessions before trusting this number.")
            verdict = "insufficient_data"
        elif low > BREAKEVEN_WIN_RATE:
            print("\nStatus: Win rate confidence interval is ENTIRELY above break-even. "
                  "That's a real (if modest) signal -- still not a guarantee of future results.")
            verdict = "above_breakeven"
        elif high < BREAKEVEN_WIN_RATE:
            print("\nStatus: Win rate confidence interval is ENTIRELY below break-even. "
                  "This strategy is losing money on average; do not trade it live.")
            verdict = "below_breakeven"
        else:
            print("\nStatus: INCONCLUSIVE -- the confidence interval straddles break-even. "
                  "Could go either way; needs more validated trades.")
            verdict = "inconclusive"

        print("=" * 70)

        self._append_session_summary(total, win_rate, low, high, roi, verdict)

    def _append_session_summary(self, total, win_rate, low, high, roi, verdict):
        """Append one row per run so an edge can be judged across sessions,
        not just from whichever run you happen to be looking at."""
        is_new = not SESSION_SUMMARY_CSV_PATH.exists()
        with open(SESSION_SUMMARY_CSV_PATH, "a", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            if is_new:
                w.writerow([
                    "session_time", "pair", "validated_trades", "wins", "losses",
                    "win_rate", "ci_low", "ci_high", "breakeven", "roi",
                    "max_drawdown", "halted", "verdict", "trade_csv",
                ])
            w.writerow([
                SESSION_TIME, PAIR, total, self.wins, self.losses,
                f"{win_rate:.4f}", f"{low:.4f}", f"{high:.4f}", f"{BREAKEVEN_WIN_RATE:.4f}",
                f"{roi:.4f}", f"{self.max_drawdown:.4f}", self.halted, verdict,
                str(TRADE_CSV_PATH),
            ])


# ============================================================
# MAIN
# ============================================================

def main():
    trader = MomentumTrader()

    print("\n" + "=" * 70)
    print("15-SECOND MOMENTUM PAPER TRADER -- RESEARCH EDITION")
    print("=" * 70)
    print(f"Pair:                {PAIR}")
    print(f"Trade duration:      {TRADE_DURATION}s")
    print(f"Payout:              {PAYOUT:.0%}  (break-even win rate {BREAKEVEN_WIN_RATE:.2%})")
    print(f"Starting bankroll:   {STARTING_BANKROLL:.2f} units (paper)")
    print(f"Stake per trade:     {BASE_STAKE_FRACTION:.0%} of current bankroll")
    print(f"Circuit breaker:     pause {LOSS_PAUSE_TRADES} signals after "
          f"{MAX_CONSECUTIVE_LOSSES} losses in a row")
    print(f"Session DD stop:     {SESSION_MAX_DRAWDOWN_FRACTION:.0%}")
    print(f"Warm-up trades:      first {WARMUP_TRADES} (logged, excluded from verdict)")
    print("\nCOUNTER TRADES (martingale):  REMOVED -- see file docstring for why")
    print("LIVE EXECUTION:               DISABLED -- this tool never places real orders")
    print(f"\nTrade CSV:   {TRADE_CSV_PATH}")
    print(f"Session log: {SESSION_SUMMARY_CSV_PATH}")
    print("=" * 70)

    with sync_playwright() as p:
        context = p.chromium.launch_persistent_context(user_data_dir=PROFILE_DIR, headless=False)
        page = context.pages[0] if context.pages else context.new_page()

        def websocket_handler(ws):
            def frame_handler(payload):
                result = parse_quote(payload)
                if result is None:
                    return
                timestamp, price = result
                trader.process_quote(timestamp, price)
            ws.on("framereceived", frame_handler)

        page.on("websocket", websocket_handler)

        print("\nOpening platform...")
        page.goto(PLATFORM_URL, wait_until="domcontentloaded")
        print(f"TITLE: {page.title()}")
        print("\nListening for live quotes. Press Ctrl+C to stop.")

        try:
            while not trader.halted:
                page.wait_for_timeout(100)
            print("\nSession halted by risk controls -- see reason above.")
            page.wait_for_timeout(500)
        except KeyboardInterrupt:
            print("\nStopping paper trader...")
        finally:
            trader.summary()
            trader.file.flush()
            trader.file.close()
            context.close()

    print("\n" + "=" * 70)
    print("PAPER TRADING COMPLETE")
    print(f"Trade-level data:   {TRADE_CSV_PATH}")
    print(f"Cross-session data: {SESSION_SUMMARY_CSV_PATH}")
    print("=" * 70)


if __name__ == "__main__":
    main()