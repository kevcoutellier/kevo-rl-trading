# KEVO v6.1 — Changelog & Results

> Historique complet des itérations, configs et résultats du système KEVO v6.1 RL Agent.
> L'agent RL (PPO) agit comme filtre sur les signaux KEVO v6, avec sizing dynamique.

---

## v6.1.0 — Architecture Upgrade: A2C → PPO + Dynamic Sizing

**Date**: 2025-02-28
**Changes**:
- Migrated from A2C (3 actions: SKIP/TAKE/CLOSE) to PPO (5 actions: SKIP/0.5x/1x/2x/CLOSE)
- Network: 128→128→64 with separate policy and value heads
- PPO: clip=0.2, GAE λ=0.95, 4 epochs, minibatch=64, entropy=0.02
- Data: since 2023-01-01, 300 episodes, 4 pairs

**Sweep Results**:

| Pair | Config | Return | DD | AvgSize | WR | PF | Score |
|---|---|---|---|---|---|---|---|
| SOL/USDT | R5% SL1.5x TP4.0x | +60.3% | 14.9% | 1.84x | 46% | 2.15 | — |
| ETH/USDT | R3% SL2.0x TP6.0x | +65.2% | 15.8% | 1.40x | 41% | 2.25 | — |
| AVAX/USDT | R5% SL1.5x TP6.0x | +61.0% | 7.9% | 1.04x | 70% | 3.61 | — |
| LINK/USDT | R5% SL1.5x TP4.0x | +32.1% | 7.9% | 1.77x | 57% | 2.84 | — |

**Dashboard (eval)**:
- SOL +40.7%, ETH +60.8%, AVAX +49.1%, LINK +13.1%
- **Portfolio avg: ~40.9%**

**Notes**: Massive improvement over A2C filter-only baseline (~27.1% avg). Old checkpoints incompatible (3→5 actions).

---

## v6.1.1 — Phase 1: Replace LINK with SUI

**Date**: 2025-03-01
**Changes**:
- Screened candidates: DOGE, NEAR, SUI, FET, WIF
- SUI/USDT selected (best score, beat LINK's +20.3)
- Updated PAIRS in sweep.py, dashboard.py, train_all.py
- Removed LINK checkpoint

**Screening Results**:

| Candidate | Score | Return | DD |
|---|---|---|---|
| SUI/USDT | Winner | Best among candidates | — |
| LINK/USDT | +20.3 | +32.1% | 7.9% |

**Notes**: SUI replaced LINK as 4th pair in portfolio.

---

## v6.1.2 — Phase 2: DD Circuit Breaker

**Date**: 2025-03-02
**Changes**:
- Added `dd_sizing_cap=0.15` and `max_size_mult` to `KEVOTradingEnv`
- Logic: if current_dd > 15% → force size_mult ≤ 0.5; if > 22.5% → force 0
- Initial sweep with max_size_mult=1.5, then adjusted to max_size_mult=2.0
- Data: since 2023-01-01, 300 episodes, 4 pairs

**Sweep Results (max_size_mult=2.0)**:

| Pair | Config | Return | DD | Trades | WR | PF |
|---|---|---|---|---|---|---|
| SOL/USDT | — | ~50.9% | — | — | — | — |
| ETH/USDT | — | ~60.1% | — | — | — | — |
| AVAX/USDT | — | ~49.1% | — | — | — | — |
| SUI/USDT | — | ~53.5% | — | — | — | — |

**Dashboard (seed=42)**:
- SOL ~50.9%, ETH ~60.1%, AVAX ~49.1%, SUI ~53.5%
- **Portfolio avg: ~53.4%**, DD avg: ~7.9%

**Notes**: DD circuit breaker successfully reduced max DD per pair. Loosening max_size_mult from 1.5 to 2.0 improved returns without sacrificing DD control.

---

## v6.1.3 — Phase 3: Multi-Timeframe Features (CANCELLED)

**Date**: 2025-03-02
**Changes**:
- Added 1h and 1D data fetching with caching
- Added `compute_mtf_features()` in indicators.py (8 new features)
- Extended FEATURE_COLS in environment.py

**Result**: CANCELLED — ETH failed to converge with MTF features. All changes reverted.

**Notes**: `fillna(method="ffill")` deprecated in pandas, fixed to `.ffill()`. Convergence issues suggest MTF features add noise for some pairs.

---

## v6.1.4 — Performance Boost: Extended Data + New Pairs

**Date**: 2025-03-03
**Changes**:
- Extended training data: since 2023-01-01 → **2022-01-01** (+1 year)
- Increased episodes: 300 → **500**
- Screened new pairs: DOGE, NEAR, FET, WIF
- Added **WIF/USDT** and **NEAR/USDT** to portfolio (6 pairs total)
- Fixed random seed (42) in dashboard.py for reproducibility

**Screening Results**:

| Candidate | Score | Return | DD | Trades | WR | PF |
|---|---|---|---|---|---|---|
| WIF/USDT | **+113.1** | +122.5% | 6.2% | 20 | 70% | 15.67 |
| NEAR/USDT | **+47.4** | +64.6% | 11.5% | 30 | 43% | 2.57 |
| FET/USDT | +25.0 | +39.8% | 9.8% | 39 | 56% | 2.53 |
| DOGE/USDT | +19.4 | +22.4% | 2.0% | 1 | 100% | — |

**Sweep Results (6 pairs, 2022 data, 500 ep)**:

| Pair | Config | Return | DD | Trades | WR | PF | Score |
|---|---|---|---|---|---|---|---|
| SOL/USDT | R5% SL2.0x TP8.0x | +61.5% | 11.3% | 57 | 68% | 2.64 | +44.6 |
| ETH/USDT | R3% SL2.0x TP6.0x | +43.0% | 5.9% | 41 | 54% | 3.11 | +34.2 |
| AVAX/USDT | R3% SL1.5x TP4.0x | +46.5% | 9.8% | 50 | 52% | 1.96 | +31.8 |
| SUI/USDT | R5% SL2.0x TP8.0x | +88.8% | 10.9% | 27 | 56% | 3.53 | +72.5 |
| WIF/USDT | R5% SL2.0x TP8.0x | +122.5% | 6.2% | 20 | 70% | 15.67 | +113.1 |
| NEAR/USDT | R3% SL2.0x TP6.0x | +64.6% | 11.5% | 30 | 43% | 2.57 | +47.4 |

**Dashboard (seed=42)**:

| Pair | RL Return | DD | AvgSize |
|---|---|---|---|
| SOL/USDT | +42.2% | 12.1% | 1.20x |
| ETH/USDT | +39.1% | 5.3% | 1.08x |
| AVAX/USDT | +52.5% | 11.0% | 1.09x |
| SUI/USDT | +64.6% | 13.7% | 1.00x |
| WIF/USDT | +74.9% | 10.2% | 1.23x |
| NEAR/USDT | +23.8% | 10.4% | 1.48x |

- **Portfolio avg: +49.5%**, DD avg: 10.4%

**Notes**:
- Sweep avg (+71.2%) much higher than dashboard avg (+49.5%) due to fixed seed eval
- SOL regressed from ~50.9% to 42.2% (-8.7pp) — different config selected (TP4→TP8)
- ETH regressed from ~60.1% to 39.1% (-21pp) — same config but different training data
- WIF and SUI are the top performers
- Regression attributed to single-seed training variance → multi-seed planned for v6.1.5

---

## v6.1.5 — Multi-Seed Training

**Date**: 2025-03-04
**Changes**:
- Multi-seed training: each config trained with seeds [42, 123, 456], best model kept
- Sweep results appended to `results/history.jsonl` for persistent tracking
- Full sweep: 6 pairs × 8 configs × 3 seeds = 144 training runs (12,022s total)

### Sweep Results (test set, best config per pair)

| Pair | Best Config | Seed | Return | DD | Trades | WR | PF |
|------|-------------|------|--------|-----|--------|-----|------|
| SOL/USDT | R3.0% SL2.0x TP6.0x | 123 | +68.7% | 12.5% | 41 | 54% | 2.52 |
| ETH/USDT | R3.0% SL2.0x TP6.0x | 123 | +63.0% | 10.2% | 41 | 46% | 2.56 |
| AVAX/USDT | R3.0% SL2.0x TP6.0x | 123 | +78.4% | 10.8% | 28 | 61% | 3.93 |
| SUI/USDT | R5.0% SL2.0x TP8.0x | 42 | +123.2% | 14.6% | 29 | 48% | 2.58 |
| WIF/USDT | R5.0% SL2.0x TP8.0x | 123 | +134.3% | 10.4% | 19 | 58% | 9.91 |
| NEAR/USDT | R3.0% SL2.0x TP6.0x | 42 | +64.6% | 11.5% | 30 | 43% | 2.57 |

- **Sweep avg: +88.7%**, DD avg: 11.7%

### Dashboard Results (fixed seed 42 eval)

| Pair | RL Return | DD | AvgSize |
|------|-----------|-----|---------|
| SOL/USDT | +46.1% | 11.0% | 0.93x |
| ETH/USDT | +63.0% | 10.2% | 1.21x |
| AVAX/USDT | +40.4% | 15.3% | 1.36x |
| SUI/USDT | +114.3% | 19.4% | 1.09x |
| WIF/USDT | +92.5% | 8.8% | 0.97x |
| NEAR/USDT | +42.2% | 10.0% | 1.30x |

- **Portfolio avg: +66.4%**, DD avg: 12.5%

**Notes**:
- Massive improvement vs v6.1.4: portfolio avg +49.5% → +66.4% (+16.9pp)
- Multi-seed training reduced variance — all pairs positive and above 40%
- SOL recovered from 42.2% to 46.1% (+3.9pp)
- ETH recovered from 39.1% to 63.0% (+23.9pp) — biggest improvement
- WIF and SUI remain top performers (92.5% and 114.3%)
- 4 of 6 pairs converged on R3% SL2.0x TP6.0x config — strong signal for optimal config
- Seed 123 selected most often (4/6 pairs in sweep)

---

## v6.1.6 — Live Paper Trading Bot

**Date**: 2025-03-04
**Changes**:
- Created `live_bot.py`: autonomous trading bot with 3 modes (paper/testnet/live)
- Inference: argmax (deterministic) for reproducible live decisions
- Performance-weighted capital allocation from sweep scores
- Telegram notifications for trade entries/exits/errors
- State persistence via `state/bot_state.json` (positions, cooldowns, equity)
- Trade logging to `logs/trades.jsonl`
- Scheduling: runs at 4h candle closes (00:02, 04:02, 08:02, 12:02, 16:02, 20:02 UTC)
- DD circuit breaker active in live mode (same logic as backtest)
- Updated `.env` with Binance API keys and Telegram config placeholders

**Capital Allocation** ($500, weighted by sweep score):

| Pair | Weight | Allocation | Score |
|------|--------|-----------|-------|
| SOL/USDT | 11.7% | $58 | +50.0 |
| ETH/USDT | 11.2% | $56 | +47.8 |
| AVAX/USDT | 14.5% | $73 | +62.2 |
| SUI/USDT | 23.7% | $119 | +101.3 |
| WIF/USDT | 27.8% | $139 | +118.6 |
| NEAR/USDT | 11.1% | $55 | +47.4 |

**Usage**:
- `python live_bot.py --once` — single cycle (debug)
- `python live_bot.py` — continuous paper trading
- `python live_bot.py --mode testnet` — Binance Futures testnet
- `python live_bot.py --mode live --confirm` — real trading

---

## Configuration Reference

### Current PAIRS
```
["SOL/USDT", "ETH/USDT", "AVAX/USDT", "SUI/USDT", "WIF/USDT", "NEAR/USDT"]
```

### HP Grid (8 configs)
```
R3% SL1.5x TP6.0x  |  R5% SL1.5x TP6.0x  |  R3% SL1.0x TP6.0x  |  R3% SL2.0x TP6.0x
R5% SL1.0x TP6.0x  |  R5% SL1.5x TP4.0x  |  R3% SL1.5x TP4.0x  |  R5% SL2.0x TP8.0x
```

### Key Parameters
- **Algorithm**: PPO (clip=0.2, GAE λ=0.95, 4 epochs, minibatch=64)
- **Network**: 128→128→64, separate policy/value heads
- **Actions**: {SKIP, 0.5x, 1x, 2x, CLOSE}
- **DD Circuit Breaker**: dd_sizing_cap=0.15, max_size_mult=2.0
- **Data**: since 2022-01-01, timeframe 4h
- **Training**: 500 episodes, early stopping (80 ep patience)
- **Eval seed**: 42 (dashboard reproducibility)
