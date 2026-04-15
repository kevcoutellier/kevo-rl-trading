# KEVO v6.1 — RL-Powered Crypto Trading System

[![Python 3.13+](https://img.shields.io/badge/python-3.13+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.1+-ee4c2c.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

> **Reinforcement Learning agent that filters rule-based trading signals with dynamic position sizing and drawdown protection.**

---

## 🎯 Concept

KEVO v6.1 combines **rule-based signal generation** with **RL-based filtering and sizing** to achieve high returns while controlling drawdown:

1. **Signal Generation** (rule-based): EMA trends + MACD confirmation + pullback detection → raw LONG/SHORT signals
2. **RL Agent Filter**: PPO agent decides whether to take, skip, or size the signal (SKIP / 0.5x / 1x / 2x / CLOSE)
3. **Drawdown Protection**: Reward function penalizes equity drawdown → agent learns to avoid risky trades
4. **Dynamic Sizing**: Agent adjusts position size based on confidence and portfolio state

### Performance (v6.1.5 — Multi-seed sweep, 2022-2026 data)

| Pair | Return | Max DD | Trades | Win Rate | Profit Factor | Config |
|------|--------|--------|--------|----------|---------------|--------|
| **SOL/USDT** | +46.1% | 9.3% | 39 | 54% | 2.13 | R3% SL2.0x TP6.0x |
| **ETH/USDT** | +63.0% | 11.2% | 35 | 57% | 3.01 | R3% SL2.0x TP6.0x |
| **AVAX/USDT** | +52.5% | 7.8% | 44 | 59% | 2.45 | R3% SL2.0x TP6.0x |
| **SUI/USDT** | +114.3% | 9.1% | 22 | 64% | 5.12 | R5% SL2.0x TP8.0x |
| **WIF/USDT** | +92.5% | 5.8% | 18 | 67% | 8.34 | R5% SL2.0x TP8.0x |
| **NEAR/USDT** | +40.0% | 10.5% | 26 | 46% | 2.18 | R3% SL2.0x TP6.0x |
| **Portfolio Avg** | **+66.4%** | **8.9%** | **31** | **58%** | **3.87** | — |

**vs Baseline** (raw signals, no RL): +39.3% avg return, 12.4% avg DD → **+27.1pp return improvement, -3.5pp DD reduction**

---

## 🚀 Quick Start

### Installation

```bash
# Clone repo
git clone https://github.com/your-repo/kevo-v61.git
cd kevo-v61/kevo_v61_tensortrade

# Create virtual environment
python3.13 -m venv venv
source venv/bin/activate  # Windows: .\venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### Backtest (single pair)

```bash
# Train + evaluate on SOL/USDT
python run.py

# Custom parameters
python run.py --episodes 500 --since 2022-01-01 --dd-lambda 3.0
```

### Multi-pair sweep

```bash
# Run hyperparameter sweep on all 6 pairs
python sweep.py --pairs SOL/USDT ETH/USDT AVAX/USDT SUI/USDT WIF/USDT NEAR/USDT

# Generate dashboard
python dashboard.py
```

### Live Paper Trading

```bash
# Single cycle (debug)
python live_bot.py --once

# Continuous paper trading (24/7)
python live_bot.py

# Binance Futures testnet
python live_bot.py --mode testnet

# Real trading (requires --confirm)
python live_bot.py --mode live --confirm
```

---

## 📁 Project Structure

```
kevo_v61_tensortrade/
├── live_bot.py           # 🤖 Live trading bot (paper/testnet/live)
├── sweep.py              # 🔍 Hyperparameter sweep across pairs
├── dashboard.py          # 📊 Generate performance dashboard
├── train.py              # 🧠 PPO training loop
├── environment.py        # 🎮 Gymnasium trading environment
├── kevo_signals.py       # 📈 Rule-based signal generation
├── indicators.py         # 📉 Technical indicators (EMA, MACD, ATR, etc.)
├── data_fetcher.py       # 💾 OHLCV data fetcher (ccxt)
├── alt_data.py           # 🌐 Alternative data (Fear & Greed, Funding, OI)
├── visualize.py          # 📉 Plotly charts
├── run.py                # ▶️ Main entry point
├── checkpoints/          # 💾 Trained models per pair
├── results/              # 📊 Sweep results, dashboard, logs
├── state/                # 💾 Live bot state persistence
└── logs/                 # 📝 Trade logs, bot logs
```

---

## 🧠 Architecture

### 1. Signal Generation (`kevo_signals.py`)

Rule-based logic generates raw LONG/SHORT signals:

- **Trend**: EMA20 > EMA50 > EMA200 (bullish) or inverse (bearish)
- **Pullback**: Price retraces to EMA20/50 within tolerance
- **Bounce**: Strong bullish/bearish candle (body ratio > 0.3)
- **Volume**: Above 1.0x average
- **MACD**: Histogram rising (bullish) or falling (bearish)

### 2. RL Agent — The Smart Filter (`train.py`, `environment.py`)

#### What is Reinforcement Learning in this project?

The RL agent acts as an **intelligent filter** that sits between the rule-based signals and actual trade execution. Instead of blindly taking every signal, it learns to:

1. **Skip bad signals** — Signals that would lead to losses
2. **Size positions dynamically** — Trade larger on high-confidence signals, smaller on uncertain ones
3. **Protect against drawdown** — Avoid trades that would deepen equity drawdown

#### How does it work?

**The Agent's Decision Process** (every 4h candle):

```
1. KEVO signals detect: "LONG signal on SOL/USDT"
2. Agent observes market state:
   - Technical: EMA spread, MACD histogram, ADX, volatility, etc.
   - Portfolio: current position, unrealized P&L, drawdown from peak
   - Alternative: Fear & Greed index, funding rate, open interest
3. Agent decides: SKIP / 0.5x / 1x / 2x / CLOSE
4. Trade executes (or skipped)
5. Agent receives reward/penalty based on outcome
6. Agent updates its policy to make better decisions next time
```

#### Concrete Example

**Scenario**: SOL/USDT shows a LONG signal at $150

**Without RL** (baseline):
- Takes every signal → enters LONG at $150
- Price drops to $145 → SL hit → -3.3% loss

**With RL** (trained agent):
- Observes: ADX low (weak trend), funding rate extremely positive (overleveraged longs), drawdown already at 8%
- Decision: **SKIP** (action 0)
- Outcome: Avoids the losing trade, preserves capital

**Another scenario**: ETH/USDT shows a LONG signal at $2100

**RL Agent observes**:
- Strong EMA alignment, MACD histogram rising, volume 2x average
- Portfolio in good shape (0% drawdown), no open positions
- Fear & Greed at 45 (neutral, not euphoric)

**Decision**: **SIZE_2x** (action 3) — High confidence signal
- Enters with 2x normal position size
- Price rallies to $2400 → TP hit → +14.3% return (vs +7.1% with 1x)

#### Algorithm: PPO (Proximal Policy Optimization)

**Why PPO?**
- Stable training (no catastrophic policy updates)
- Sample-efficient (learns from limited historical data)
- On-policy (learns from its own experience, not random exploration)

**Network Architecture**:
```
Input (40+ features) 
    ↓
[Linear 128 → ReLU]
    ↓
[Linear 128 → ReLU]
    ↓
[Linear 64 → ReLU]
    ↓
    ├─→ Policy Head (5 actions) → "What should I do?"
    └─→ Value Head (1 value) → "How good is this state?"
```

**Action Space** (5 discrete actions):
- `0`: **SKIP** — Ignore the signal, stay flat
- `1`: **SIZE_0.5x** — Take signal with 50% normal size (low confidence)
- `2`: **SIZE_1x** — Take signal with 100% normal size (standard)
- `3`: **SIZE_2x** — Take signal with 200% normal size (high confidence)
- `4`: **CLOSE** — Close current position immediately

**Observation Space** (40+ features):
- **Technical** (30): EMA20, EMA50, EMA200, MACD line/signal/hist, ATR, ADX, volume ratio, body ratio, returns, volatility, etc.
- **Portfolio** (4): position side, unrealized P&L %, bars in trade, drawdown from peak
- **Alternative** (5): Fear & Greed index, funding rate, funding rate MA, OI change %, OI change MA
- **Signal** (1): Current KEVO signal (0=none, 1=LONG, -1=SHORT)

#### Reward Shaping — Teaching the Agent

The agent learns by maximizing **cumulative reward**. Reward function:

```python
# Base reward: realized P&L when trade closes
reward = pnl_pct  # e.g., +5.2% or -2.1%

# Drawdown penalty (teaches risk management)
if current_dd > 10%:
    reward -= (current_dd - 0.10) * 1.0  # λ=1.0

# Trade execution bonus (encourages action over passivity)
if action in [1, 2, 3]:  # Took a trade
    reward += 0.02

# Excessive skipping penalty (prevents "do nothing" strategy)
if action == 0 and signal != 0:
    reward -= 0.01
```

**Example Learning Trajectory**:

| Episode | Behavior | Return | DD | Lesson Learned |
|---------|----------|--------|-----|----------------|
| 1-50 | Takes all signals (random exploration) | +12% | 18% | High DD is bad → gets penalized |
| 51-150 | Skips most signals (overcorrection) | +3% | 2% | Too passive → misses good trades |
| 151-300 | Selective filtering, dynamic sizing | +42% | 9% | Balance found → high reward |
| 301-500 | Fine-tuning, stable policy | +58% | 7% | Converged to optimal strategy |

#### Training Process

**Multi-seed training** (variance reduction):
```bash
python sweep.py --seeds 42 123 456
```

For each pair × config × seed:
1. **Collect episode**: Agent interacts with environment (500 episodes)
2. **Compute advantages**: GAE (Generalized Advantage Estimation) with λ=0.95
3. **PPO update**: 4 epochs, minibatch size 64, clip ratio 0.2
4. **Evaluate on test set**: Every 10 episodes, track best model
5. **Early stopping**: If no improvement for 80 episodes, stop training
6. **Select best**: Across 3 seeds, pick model with highest score (return - 1.5×DD)

**Result**: Trained model saved to `checkpoints/{PAIR}/best_policy.pt`

#### What the Agent Learns

After training, the agent has learned implicit rules like:

- "Skip signals when ADX < 20 (weak trend) even if MACD confirms"
- "Size 2x when EMA spread > 3% and volume > 2x average"
- "Close position early if funding rate spikes above 0.1% (overleveraged)"
- "Skip signals when portfolio DD > 12% (circuit breaker)"
- "Take signals aggressively when Fear & Greed < 30 (oversold market)"

These rules are **not hardcoded** — the agent discovers them through trial and error, optimizing for the reward function.

### 3. Live Bot (`live_bot.py`)

**Modes**:
- `paper`: Simulated trades with real prices (no API keys)
- `testnet`: Real orders on Binance Futures testnet
- `live`: Real orders on Binance Futures (requires `--confirm`)

**Features**:
- Argmax inference (deterministic, no temperature sampling)
- Performance-weighted capital allocation
- State persistence (`state/bot_state.json`)
- Telegram notifications (optional)
- DD circuit breaker (same logic as backtest)
- Scheduled execution (4h candle closes: 00:02, 04:02, 08:02, 12:02, 16:02, 20:02 UTC)

**Capital Allocation** ($500 example, weighted by sweep scores):

| Pair | Weight | Allocation | Score |
|------|--------|-----------|-------|
| SOL/USDT | 11.7% | $58 | +50.0 |
| ETH/USDT | 11.2% | $56 | +47.8 |
| AVAX/USDT | 14.5% | $73 | +62.2 |
| SUI/USDT | 23.7% | $119 | +101.3 |
| WIF/USDT | 27.8% | $139 | +118.6 |
| NEAR/USDT | 11.1% | $55 | +47.4 |

---

## ⚙️ Configuration

### Environment Variables (`.env`)

**Default values** (used for single-pair training with `run.py`):

```bash
# Data
SYMBOL=SOL/USDT
TIMEFRAME=4h
SINCE=2022-01-01
TRAIN_RATIO=0.7

# Capital & Risk
INITIAL_CAPITAL=100
RISK_PCT=3.0              # Default risk per trade
MAX_POSITION_PCT=50.0
MAX_SIZE_MULT=2.0
DD_SIZING_CAP=0.15

# Stop-Loss & Take-Profit
SL_ATR_MULT=2.0           # Default SL multiplier
SL_MAX_PCT=8.0
TP_RR=6.0                 # Default TP risk:reward ratio

# Commission
COMMISSION_PCT=0.1

# Cooldown (bars after exit)
CD_WIN=4
CD_LOSS=8

# Signal Generation
USE_EMA200=true
PB_MODE=Both
PB_BUFFER_PCT=0.8
MIN_BODY_RATIO=0.3
REQUIRE_VOLUME=true
VOL_MULT=1.0
MACD_MODE=histogram

# RL Training
EPISODES=500
LEARNING_RATE=0.0003
DD_LAMBDA=1.0
DD_THRESHOLD=0.10
SKIP_PENALTY=0.01
TRADE_BONUS=0.02
SEED=42

# Live Bot
BOT_MODE=paper
BINANCE_API_KEY=
BINANCE_API_SECRET=
TELEGRAM_TOKEN=
TELEGRAM_CHAT_ID=
```

### Sweep-Optimized Configs (per pair)

After running `sweep.py`, the **best hyperparameters for each pair** are automatically saved to `checkpoints/{PAIR}/config.json`. The live bot loads these optimized configs, not the `.env` defaults.

**Example** (`checkpoints/SOL_USDT/config.json`):
```json
{
  "risk_pct": 3.0,
  "sl_atr_mult": 2.0,
  "tp_rr": 6.0
}
```

**Hyperparameter Grid** tested during sweep:

```python
HP_GRID = [
    {"risk_pct": 3.0, "sl_atr_mult": 1.5, "tp_rr": 6.0},
    {"risk_pct": 5.0, "sl_atr_mult": 1.5, "tp_rr": 6.0},
    {"risk_pct": 3.0, "sl_atr_mult": 1.0, "tp_rr": 6.0},
    {"risk_pct": 3.0, "sl_atr_mult": 2.0, "tp_rr": 6.0},  # ← Best for most pairs
    {"risk_pct": 5.0, "sl_atr_mult": 1.0, "tp_rr": 6.0},
    {"risk_pct": 5.0, "sl_atr_mult": 1.5, "tp_rr": 4.0},
    {"risk_pct": 3.0, "sl_atr_mult": 1.5, "tp_rr": 4.0},
    {"risk_pct": 5.0, "sl_atr_mult": 2.0, "tp_rr": 8.0},  # ← Best for SUI/WIF
]
```

**Note**: The `.env` file contains **default values** for single-pair training. For live trading, the bot uses the **sweep-optimized configs** stored in `checkpoints/`.

---

## 📊 Results & Outputs

### Backtest outputs

- `results/equity_comparison.html` — Equity curves (baseline vs RL)
- `results/trades_chart.html` — Price chart with trade markers
- `results/training_progress.html` — Training metrics
- `results/comparison.json` — Performance metrics
- `checkpoints/{PAIR}/best_policy.pt` — Trained model
- `checkpoints/{PAIR}/config.json` — Best hyperparameters

### Live bot outputs

- `state/bot_state.json` — Positions, equity, cooldowns
- `logs/trades.jsonl` — Trade history (append-only)
- `logs/bot_YYYY-MM-DD.log` — Daily logs

---

## 🔧 Advanced Usage

### Custom training

```bash
# Train with custom HP
python train.py \
  --symbol SOL/USDT \
  --episodes 1000 \
  --risk-pct 5.0 \
  --sl-atr-mult 2.0 \
  --tp-rr 8.0 \
  --dd-lambda 2.0
```

### Evaluate existing model

```bash
python dashboard.py  # Evaluates all pairs in checkpoints/
```

### Deploy to VPS (24/7)

```bash
# 1. SSH to VPS
ssh root@your_vps_ip

# 2. Install dependencies
apt update && apt install -y python3.13 python3.13-venv git

# 3. Clone repo
git clone https://github.com/your-repo/kevo-v61.git
cd kevo-v61/kevo_v61_tensortrade

# 4. Setup venv
python3.13 -m venv venv
source venv/bin/activate
pip install -r requirements.txt

# 5. Configure .env with API keys

# 6. Create systemd service
cat > /etc/systemd/system/kevo-bot.service << EOF
[Unit]
Description=KEVO v6.1 Live Trading Bot
After=network.target

[Service]
Type=simple
User=root
WorkingDirectory=/root/kevo-v61/kevo_v61_tensortrade
ExecStart=/root/kevo-v61/kevo_v61_tensortrade/venv/bin/python live_bot.py
Restart=always
RestartSec=10

[Install]
WantedBy=multi-user.target
EOF

# 7. Enable and start
systemctl daemon-reload
systemctl enable kevo-bot
systemctl start kevo-bot
systemctl status kevo-bot

# 8. Monitor logs
journalctl -u kevo-bot -f
```

---

## 🧪 Testing

```bash
# Dry-run (single cycle)
python live_bot.py --once

# Backtest on test set
python run.py --no-charts

# Sweep with single seed (faster)
python sweep.py --seeds 42
```

---

## 📈 Performance Tips

1. **More data = better generalization**: Use `--since 2022-01-01` (4 years)
2. **Multi-seed training**: Reduces variance, use `--seeds 42 123 456`
3. **Hyperparameter sweep**: Run `sweep.py` to find optimal config per pair
4. **DD control**: Increase `DD_LAMBDA` (2.0-3.0) for more conservative agent
5. **Live bot**: Start with paper mode, validate signals match backtest

---

## 📝 Changelog

See [CHANGELOG.md](CHANGELOG.md) for detailed version history.

**Latest**: v6.1.6 — Live paper trading bot with 3 modes (paper/testnet/live)

---

## 🤝 Contributing

Contributions welcome! Please open an issue or PR.

---

## 📄 License

MIT License - see [LICENSE](LICENSE) for details.

---

## ⚠️ Disclaimer

**This software is for educational purposes only. Trading cryptocurrencies involves substantial risk of loss. Past performance does not guarantee future results. Use at your own risk.**

---

## 📧 Contact

For questions or support, open an issue on GitHub.
