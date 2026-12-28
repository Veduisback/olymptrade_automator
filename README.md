# OlympTrade Automator

LinkedIn Post: https://lnkd.in/p/dek34ece

A Python-based research and paper-trading project for studying short-horizon price movement on the ASIA_X instrument using live quote data, technical indicators, ensemble strategies, and historical backtesting.

> **Current status:** Research / paper trading only. The strategies developed so far have **not demonstrated a stable, repeatable positive P/L**. This repository is intended for experimentation, analysis, and reproducibility.

## Project Overview

The project started as an experiment to determine whether short-term ASIA_X quote data could be used to generate directional signals over horizons such as 5–15 seconds.

Over multiple iterations, the project evolved from simple market-data collection into:

* Live quote collection
* Feature engineering
* Technical-indicator strategies
* Multi-strategy voting
* 5-second and 15-second paper trading
* Counter-trade experiments
* Historical simulation
* Walk-forward validation
* Machine-learning experiments
* Strategy-condition analysis
* Per-quote and per-trade logging

## Repository Structure

```text
olymptrade_automator/
│
├── browser/
│   └── test_browser.py
│
├── data/
│   └── ASIA_X_*.csv
│
├── market/
│   ├── collector.py
│   ├── features.py
│   ├── features_v2.py
│   ├── simulator.py
│   ├── paper_trader.py
│   ├── paper_trader_v2.py
│   ├── analyze/
│   └── validate/
│
├── models/
│   ├── agent.py
│   ├── baseline.py
│   ├── dqn_model.py
│   └── config.json
│
├── paper_trader_v3.py
├── paper_trader_v4.py
├── paper_trader_v5.py
├── paper_trader_v6.py
├── paper_trader_v7.py
├── paper_trader_v8.py
├── paper_trader_v8_1.py
├── paper_trader_v8_2.py
├── paper_trader_v9.py
├── paper_trader_v10.py
│
├── paper_trades/
├── inspect_buttons.py
├── run.py
├── requirements.txt
└── .gitignore
```

## Strategy Evolution

### V3–V6

Early versions focused on building the paper-trading infrastructure, technical indicators, signal generation, and trade settlement.

### V7

Introduced:

* 15-second primary trades
* 5-second counter trades
* Multi-strategy agreement
* Market consistency
* Volatility regime filtering

### V8

Experimented with stricter signal confirmation and counter-trade logic.

A major issue was discovered in the counter-trade settlement/logging path, which could cause repeated errors and incorrect counter accounting.

### V9

V9 was designed as a cleaner baseline:

* 15-second original trades
* 4/8 minimum strategy agreement
* Counter trades disabled
* Hard consistency filter removed
* Hard volatility filter removed
* Every quote logged independently

Each session produces two CSV files:

```text
paper_trades_v9_*.csv
quotes_ASIA_X_*.csv
```

The separate quote log allows the raw live stream to be analyzed independently of the trading decisions.

### V10

V10 introduced evidence-based filtering around previously observed strategy combinations.

The purpose was to avoid repeatedly trading combinations that historical paper-trading data had already shown to be below the approximate break-even win rate.

## Data

The project contains ASIA_X quote sessions collected during different periods.

Each raw quote record follows the general format:

```text
timestamp,price,pair
```

Example:

```text
1786511362.235,6095.9863,ASIA_X
```

The sessions are continuous within each individual file, allowing chronological analysis and walk-forward experiments.

## Paper Trading

Paper trading uses an approximate payout model:

```text
Winning trade: +0.85
Losing trade:  -1.00
```

At an 85% payout, the theoretical break-even win rate is:

```text
1 / (1 + 0.85) ≈ 54.05%
```

Therefore, a strategy operating around 50% directional accuracy is expected to have negative expectancy.

## Research Findings So Far

Several iterations have been tested, but no version has produced a stable and convincing positive out-of-sample result.

One V9 dataset contained:

```text
Trades:      346
Wins:        173
Losses:      173
Win rate:    50.00%
```

This reinforced an important research conclusion:

> Adding more indicators or stricter voting rules does not automatically create predictive edge.

The current goal is therefore **not to optimize a strategy until one historical sample becomes profitable**.

Instead, the project is moving toward:

1. Combining all available quote sessions.
2. Generating future-price targets.
3. Testing multiple horizons.
4. Measuring individual strategy performance.
5. Measuring strategy-combination performance.
6. Performing chronological / walk-forward validation.
7. Separating training, validation, and genuinely unseen test periods.
8. Evaluating payout-adjusted expectancy rather than accuracy alone.

## Reproducibility

Create and activate a virtual environment:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Install dependencies:

```powershell
pip install -r requirements.txt
```

Run an individual paper-trader version, for example:

```powershell
python paper_trader_v10.py
```

Stop a running paper trader with:

```text
Ctrl+C
```

## Environment Variables

Sensitive configuration should be stored in `.env`.

The `.env` file is intentionally excluded from Git through `.gitignore`.

Never commit:

* API keys
* authentication tokens
* passwords
* browser session credentials
* other private credentials

## Important Disclaimer

This repository is a **research and educational project**.

The experiments do not establish that ASIA_X prices can be reliably predicted at a 5–15 second horizon.

Historical or paper-trading profitability does not guarantee future performance.

The repository should not be interpreted as financial advice or as evidence that an automated trading strategy is profitable.

## Next Research Direction

The next major phase is expected to use the larger collection of continuous ASIA_X quote sessions to determine whether a statistically robust predictive signal exists at all.

The focus will be on:

```text
Raw quotes
    ↓
Cleaning
    ↓
Target generation
    ↓
Feature extraction
    ↓
Walk-forward validation
    ↓
Cross-session testing
    ↓
Payout-adjusted expectancy
    ↓
Only then: strategy development
```

The objective is simple:

> **Find a repeatable edge first. Build the trader second.**
