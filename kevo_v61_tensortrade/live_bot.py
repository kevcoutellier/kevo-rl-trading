"""
KEVO v6.1 — Live Paper Trading Bot
Executes the RL-filtered KEVO strategy on Binance Futures.

Modes:
    paper   — Fetch real prices, simulate trades locally (default)
    testnet — Place real orders on Binance Futures testnet
    live    — Place real orders on Binance Futures (requires --confirm)

Usage:
    python live_bot.py                        # paper mode, continuous
    python live_bot.py --once                 # single cycle then exit
    python live_bot.py --mode testnet         # Binance testnet
    python live_bot.py --mode live --confirm  # real trading
"""

import os
import sys
import json
import time
import logging
import argparse
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import ccxt
import requests
from datetime import datetime, timezone, timedelta
from pathlib import Path

# Add project root to path
sys.path.insert(0, os.path.dirname(__file__))

from indicators import compute_indicators
from kevo_signals import generate_signals
from alt_data import merge_alt_data
from environment import FEATURE_COLS, PORTFOLIO_FEATURES

# ────────────────────────────────────────────────────
# Constants
# ────────────────────────────────────────────────────

BASE_DIR = Path(__file__).parent
CHECKPOINT_DIR = BASE_DIR / "checkpoints"
STATE_DIR = BASE_DIR / "state"
LOG_DIR = BASE_DIR / "logs"
RESULTS_DIR = BASE_DIR / "results"

PAIRS = ["SOL/USDT", "ETH/USDT", "AVAX/USDT", "SUI/USDT", "WIF/USDT", "NEAR/USDT"]

# 4h candle close times (UTC hours)
CANDLE_HOURS = [0, 4, 8, 12, 16, 20]
CANDLE_BUFFER_MIN = 2  # wait N minutes after candle close

ACTION_NAMES = {0: "SKIP", 1: "SIZE_0.5x", 2: "SIZE_1x", 3: "SIZE_2x", 4: "CLOSE"}
SIZE_MULTS = {1: 0.5, 2: 1.0, 3: 2.0}

# DD circuit breaker thresholds (match environment.py)
DD_SIZING_CAP = 0.15
MAX_SIZE_MULT = 2.0


# ────────────────────────────────────────────────────
# Model Architecture (must match train.py)
# ────────────────────────────────────────────────────

class ActorCritic(nn.Module):
    def __init__(self, obs_dim, n_actions=5):
        super().__init__()
        self.shared = nn.Sequential(
            nn.Linear(obs_dim, 128), nn.ReLU(),
            nn.Linear(128, 128), nn.ReLU(),
            nn.Linear(128, 64), nn.ReLU(),
        )
        self.policy_head = nn.Linear(64, n_actions)
        self.value_head = nn.Linear(64, 1)

    def forward(self, x):
        h = self.shared(x)
        return self.policy_head(h), self.value_head(h).squeeze(-1)


# ────────────────────────────────────────────────────
# Telegram Notifications
# ────────────────────────────────────────────────────

class TelegramNotifier:
    def __init__(self, token: str = "", chat_id: str = ""):
        self.token = token
        self.chat_id = chat_id
        self.enabled = bool(token and chat_id)

    def send(self, message: str):
        if not self.enabled:
            return
        try:
            url = f"https://api.telegram.org/bot{self.token}/sendMessage"
            requests.post(
                url,
                json={"chat_id": self.chat_id, "text": message, "parse_mode": "HTML"},
                timeout=10,
            )
        except Exception as e:
            logging.warning(f"Telegram send failed: {e}")


# ────────────────────────────────────────────────────
# Bot State Persistence
# ────────────────────────────────────────────────────

class BotState:
    """Persists positions, equity, cooldowns across bot restarts."""

    def __init__(self, state_path: str, initial_capital: float = 500.0):
        self.path = state_path
        self.initial_capital = initial_capital
        self.data = self._load()

    def _load(self) -> dict:
        if os.path.exists(self.path):
            with open(self.path) as f:
                return json.load(f)
        return {
            "initial_capital": self.initial_capital,
            "equity": self.initial_capital,
            "peak_equity": self.initial_capital,
            "last_update": None,
            "positions": {},
            "cooldowns": {},
            "pair_equity": {},
            "trade_count": 0,
        }

    def save(self):
        self.data["last_update"] = datetime.now(timezone.utc).isoformat()
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        with open(self.path, "w") as f:
            json.dump(self.data, f, indent=2)

    # --- Equity ---
    @property
    def equity(self) -> float:
        return self.data["equity"]

    @equity.setter
    def equity(self, val: float):
        self.data["equity"] = round(val, 4)
        self.data["peak_equity"] = max(self.data["peak_equity"], val)

    @property
    def peak_equity(self) -> float:
        return self.data["peak_equity"]

    @property
    def dd_pct(self) -> float:
        peak = self.data["peak_equity"]
        return (peak - self.data["equity"]) / max(peak, 0.001)

    # --- Positions ---
    def get_position(self, symbol: str):
        return self.data["positions"].get(symbol)

    def set_position(self, symbol: str, pos: dict):
        self.data["positions"][symbol] = pos

    def clear_position(self, symbol: str):
        self.data["positions"].pop(symbol, None)

    # --- Cooldowns ---
    def get_cooldown(self, symbol: str):
        return self.data["cooldowns"].get(symbol)

    def set_cooldown(self, symbol: str, cd: dict):
        self.data["cooldowns"][symbol] = cd

    # --- Pair equity ---
    def get_pair_equity(self, symbol: str) -> float:
        return self.data["pair_equity"].get(symbol, 0.0)

    def set_pair_equity(self, symbol: str, val: float):
        self.data["pair_equity"][symbol] = round(val, 4)


# ────────────────────────────────────────────────────
# Pair Trader — data pipeline + RL inference
# ────────────────────────────────────────────────────

class PairTrader:
    """Handles data fetch, indicator computation, and RL inference for one pair."""

    def __init__(self, symbol: str, checkpoint_dir: Path):
        self.symbol = symbol
        pair_key = symbol.replace("/", "_")
        pair_dir = checkpoint_dir / pair_key

        # Load per-pair HP config from sweep
        config_path = pair_dir / "config.json"
        if config_path.exists():
            with open(config_path) as f:
                self.hp = json.load(f)
        else:
            raise FileNotFoundError(f"No config.json for {symbol} in {pair_dir}")

        # Load trained model
        model_path = pair_dir / "best_policy.pt"
        if not model_path.exists():
            raise FileNotFoundError(f"No best_policy.pt for {symbol} in {pair_dir}")

        obs_dim = len(FEATURE_COLS) + PORTFOLIO_FEATURES
        self.model = ActorCritic(obs_dim)
        self.model.load_state_dict(
            torch.load(str(model_path), weights_only=True, map_location="cpu")
        )
        self.model.eval()

        self.logger = logging.getLogger(f"bot.{pair_key}")

    def fetch_fresh_data(self) -> pd.DataFrame:
        """Fetch latest ~300 candles + compute indicators + signals + alt data."""
        exchange = ccxt.binance({"enableRateLimit": True})

        # Fetch last 60 days (~360 4h candles, enough for EMA200)
        since_dt = datetime.now(timezone.utc) - timedelta(days=60)
        since_ts = int(since_dt.timestamp() * 1000)

        all_ohlcv = []
        limit = 1000
        while True:
            ohlcv = exchange.fetch_ohlcv(
                self.symbol, "4h", since=since_ts, limit=limit
            )
            if not ohlcv:
                break
            all_ohlcv.extend(ohlcv)
            since_ts = ohlcv[-1][0] + 1
            if len(ohlcv) < limit:
                break

        df = pd.DataFrame(
            all_ohlcv, columns=["Date", "Open", "High", "Low", "Close", "Volume"]
        )
        df["Date"] = pd.to_datetime(df["Date"], unit="ms")
        df.set_index("Date", inplace=True)
        df = df[~df.index.duplicated(keep="first")]
        df.sort_index(inplace=True)

        # Drop the last candle if it's still in progress (not yet closed)
        now = datetime.now(timezone.utc)
        last_candle_time = df.index[-1].to_pydatetime().replace(tzinfo=timezone.utc)
        candle_close = last_candle_time + timedelta(hours=4)
        if now < candle_close:
            df = df.iloc[:-1]

        self.logger.info(f"Fetched {len(df)} candles ({df.index[0]} → {df.index[-1]})")

        # Compute indicators + signals + alt data
        df = compute_indicators(df)
        df = generate_signals(df)
        since_str = since_dt.strftime("%Y-%m-%d")
        df = merge_alt_data(df, since=since_str, symbol=self.symbol)

        return df

    def build_observation(
        self,
        df: pd.DataFrame,
        position: dict | None,
        pair_equity: float,
        peak_pair_equity: float,
    ) -> np.ndarray:
        """Build RL observation vector from latest bar + portfolio state."""
        row = df.iloc[-1]

        # Market features
        features = []
        for col in FEATURE_COLS:
            val = float(row[col]) if col in row.index else 0.0
            if np.isnan(val) or np.isinf(val):
                val = 0.0
            features.append(val)

        # Portfolio features
        position_side = 0.0
        unrealized_pnl_pct = 0.0
        bars_in_trade = 0.0
        dd_from_peak = 0.0

        if position:
            position_side = float(position["side"])
            price = float(row["Close"])
            if position["side"] == 1:
                unrealized_pnl_pct = (price - position["entry_price"]) / max(
                    position["entry_price"], 0.001
                )
            else:
                unrealized_pnl_pct = (position["entry_price"] - price) / max(
                    position["entry_price"], 0.001
                )
            entry_time = datetime.fromisoformat(position["entry_time"])
            if entry_time.tzinfo is None:
                entry_time = entry_time.replace(tzinfo=timezone.utc)
            hours_in = (
                datetime.now(timezone.utc) - entry_time
            ).total_seconds() / 3600
            bars_in_trade = hours_in / 400.0  # normalized same as environment.py

        if peak_pair_equity > 0:
            dd_from_peak = (peak_pair_equity - pair_equity) / peak_pair_equity

        features.extend([position_side, unrealized_pnl_pct, bars_in_trade, dd_from_peak])

        return np.array(features, dtype=np.float32)

    def predict_action(self, obs: np.ndarray) -> tuple[int, str, list]:
        """Run RL inference with argmax (deterministic)."""
        with torch.no_grad():
            obs_t = torch.FloatTensor(obs).unsqueeze(0)
            logits, value = self.model(obs_t)
            action = logits.argmax(dim=-1).item()

        return action, ACTION_NAMES[action], logits.squeeze().tolist()


# ────────────────────────────────────────────────────
# Live Bot — orchestration
# ────────────────────────────────────────────────────

class LiveBot:
    def __init__(self, mode: str = "paper", capital: float = 500.0):
        self.mode = mode
        self.capital = capital

        # Create directories
        STATE_DIR.mkdir(exist_ok=True)
        LOG_DIR.mkdir(exist_ok=True)

        # Setup logging
        log_file = LOG_DIR / f"bot_{datetime.now().strftime('%Y-%m-%d')}.log"
        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s [%(levelname)s] %(message)s",
            handlers=[
                logging.FileHandler(str(log_file), encoding="utf-8"),
                logging.StreamHandler(),
            ],
        )
        self.logger = logging.getLogger("bot")

        # Load .env
        try:
            from dotenv import load_dotenv

            load_dotenv(str(BASE_DIR / ".env"))
        except ImportError:
            pass

        # Telegram
        self.telegram = TelegramNotifier(
            token=os.environ.get("TELEGRAM_TOKEN", ""),
            chat_id=os.environ.get("TELEGRAM_CHAT_ID", ""),
        )

        # State
        self.state = BotState(
            str(STATE_DIR / "bot_state.json"), initial_capital=capital
        )

        # Exchange (testnet/live only)
        self.exchange = None
        if mode in ("testnet", "live"):
            self._init_exchange()

        # Weighted allocation from sweep results
        self._init_allocation()

        # Load pair traders (models)
        self.traders: dict[str, PairTrader] = {}
        for sym in PAIRS:
            try:
                trader = PairTrader(sym, CHECKPOINT_DIR)
                self.traders[sym] = trader
                hp = trader.hp
                self.logger.info(
                    f"  ✓ {sym}: R{hp['risk_pct']}% SL{hp['sl_atr_mult']}x TP{hp['tp_rr']}x"
                )
            except Exception as e:
                self.logger.error(f"  ✗ {sym}: {e}")

        # Track last cycle time to avoid double runs
        self._last_cycle_hour = -1

    def _init_exchange(self):
        """Initialize Binance Futures connection via ccxt."""
        api_key = os.environ.get("BINANCE_API_KEY", "")
        api_secret = os.environ.get("BINANCE_API_SECRET", "")
        if not api_key or not api_secret:
            self.logger.error(
                "BINANCE_API_KEY and BINANCE_API_SECRET required in .env for "
                f"{self.mode} mode"
            )
            sys.exit(1)

        self.exchange = ccxt.binance(
            {
                "apiKey": api_key,
                "secret": api_secret,
                "enableRateLimit": True,
                "options": {"defaultType": "future"},
            }
        )
        if self.mode == "testnet":
            self.exchange.set_sandbox_mode(True)
        self.logger.info(f"  Exchange connected ({self.mode})")

    def _init_allocation(self):
        """Compute performance-weighted capital allocation from sweep results."""
        # Only initialize if pair_equity is empty (first run)
        if self.state.data["pair_equity"]:
            self.logger.info("  Allocation already set (loaded from state)")
            for sym in PAIRS:
                eq = self.state.get_pair_equity(sym)
                if eq > 0:
                    self.logger.info(f"    {sym}: ${eq:.2f}")
            return

        results_path = RESULTS_DIR / "sweep_results.json"
        if results_path.exists():
            with open(results_path) as f:
                sweep = json.load(f)

            # Extract scores, floor at 1.0 to avoid negatives
            scores = {}
            for sym in PAIRS:
                if sym in sweep:
                    scores[sym] = max(sweep[sym]["best"]["score"], 1.0)
                else:
                    scores[sym] = 1.0

            total_score = sum(scores.values())
            self.logger.info("  Performance-weighted allocation:")
            for sym in PAIRS:
                weight = scores[sym] / total_score
                alloc = self.capital * weight
                self.state.set_pair_equity(sym, alloc)
                self.logger.info(
                    f"    {sym}: ${alloc:.0f} ({weight * 100:.1f}%) "
                    f"[score {scores[sym]:+.1f}]"
                )
        else:
            # Equal allocation fallback
            per_pair = self.capital / len(PAIRS)
            self.logger.info(f"  Equal allocation: ${per_pair:.0f}/pair")
            for sym in PAIRS:
                self.state.set_pair_equity(sym, per_pair)

        self.state.save()

    # ── Position Management ──

    def _calc_size(
        self, price: float, sl_dist: float, pair_equity: float, risk_pct: float
    ) -> float:
        """Calculate position size in coins."""
        risk_amt = pair_equity * risk_pct / 100.0
        coins = risk_amt / max(sl_dist, 0.001)
        max_coins = (pair_equity * 50.0 / 100.0) / max(price, 0.001)
        return max(min(coins, max_coins), 0.0001)

    def _check_exits(self, sym: str, df: pd.DataFrame, position: dict) -> tuple:
        """Check TP/SL/Trail on latest bar. Returns (reason, exit_price) or (None, 0)."""
        row = df.iloc[-1]
        high = float(row["High"])
        low = float(row["Low"])
        close = float(row["Close"])
        atr = float(row["atr"])

        side = position["side"]
        entry_price = position["entry_price"]
        entry_r = position["entry_r"]
        trail_sl = position["trail_sl"]
        tp = position["tp"]

        # Check TP first (same priority as environment.py)
        if side == 1 and high >= tp:
            return "tp", tp
        elif side == -1 and low <= tp:
            return "tp", tp

        # Check trail SL
        if side == 1 and low <= trail_sl:
            return "trail_sl", trail_sl
        elif side == -1 and high >= trail_sl:
            return "trail_sl", trail_sl

        # Update trailing stop (no exit, update for next cycle)
        if side == 1 and entry_r > 0:
            pnl_r = (close - entry_price) / entry_r
            if pnl_r >= 1.5:
                position["trail_sl"] = max(trail_sl, close - atr)
            elif pnl_r >= 1.0:
                position["trail_sl"] = max(trail_sl, entry_price)
        elif side == -1 and entry_r > 0:
            pnl_r = (entry_price - close) / entry_r
            if pnl_r >= 1.5:
                position["trail_sl"] = min(trail_sl, close + atr)
            elif pnl_r >= 1.0:
                position["trail_sl"] = min(trail_sl, entry_price)

        return None, 0.0

    def _execute_close(
        self, sym: str, position: dict, exit_price: float, reason: str
    ):
        """Close position, update state, log trade, notify."""
        side = position["side"]
        size = position["size"]
        entry_price = position["entry_price"]
        commission_pct = 0.1

        if side == 1:
            pnl = (exit_price - entry_price) * size
        else:
            pnl = (entry_price - exit_price) * size

        net_pnl = pnl - size * exit_price * commission_pct / 100.0

        # Update pair equity
        pair_eq = self.state.get_pair_equity(sym) + net_pnl
        self.state.set_pair_equity(sym, pair_eq)

        # Update total equity
        total_eq = sum(self.state.get_pair_equity(s) for s in PAIRS)
        self.state.equity = total_eq

        # Set cooldown
        self.state.set_cooldown(sym, {
            "last_exit": datetime.now(timezone.utc).isoformat(),
            "was_loss": net_pnl < 0,
        })

        # Clear position
        self.state.clear_position(sym)
        self.state.data["trade_count"] += 1

        # Log trade to JSONL
        trade_log = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "symbol": sym,
            "side": "LONG" if side == 1 else "SHORT",
            "entry_price": round(entry_price, 6),
            "exit_price": round(exit_price, 6),
            "size": round(size, 6),
            "size_mult": position.get("size_mult", 1.0),
            "pnl": round(net_pnl, 4),
            "reason": reason,
            "pair_equity": round(pair_eq, 2),
            "total_equity": round(total_eq, 2),
        }
        trades_path = LOG_DIR / "trades.jsonl"
        with open(str(trades_path), "a", encoding="utf-8") as f:
            f.write(json.dumps(trade_log) + "\n")

        side_str = "LONG" if side == 1 else "SHORT"
        pnl_sign = "+" if net_pnl >= 0 else ""
        msg = (
            f"CLOSE {sym} {side_str} @ ${exit_price:.4f} | "
            f"{reason} | PnL: {pnl_sign}${net_pnl:.2f} | "
            f"Equity: ${total_eq:.2f}"
        )
        self.logger.info(f"  [{sym}] {msg}")
        self.telegram.send(f"🔴 {msg}")

        # Exchange order (testnet/live)
        if self.exchange:
            try:
                order_side = "sell" if side == 1 else "buy"
                self.exchange.create_market_order(sym, order_side, size)
                self.exchange.cancel_all_orders(sym)
                self.logger.info(f"  [{sym}] Exchange: position closed")
            except Exception as e:
                self.logger.error(f"  [{sym}] Exchange close error: {e}")

    def _execute_open(
        self,
        sym: str,
        side: int,
        size_mult: float,
        df: pd.DataFrame,
        pair_equity: float,
    ):
        """Open a new position."""
        hp = self.traders[sym].hp
        row = df.iloc[-1]
        price = float(row["Close"])
        atr = float(row["atr"])

        sl_dist = min(atr * hp["sl_atr_mult"], price * 8.0 / 100.0)
        size = self._calc_size(price, sl_dist, pair_equity, hp["risk_pct"]) * size_mult

        if side == 1:
            sl = price - sl_dist
            tp = price + sl_dist * hp["tp_rr"]
        else:
            sl = price + sl_dist
            tp = price - sl_dist * hp["tp_rr"]

        commission = size * price * 0.1 / 100.0

        position = {
            "side": side,
            "entry_price": round(price, 6),
            "size": round(size, 6),
            "size_mult": size_mult,
            "sl": round(sl, 6),
            "trail_sl": round(sl, 6),
            "tp": round(tp, 6),
            "entry_r": round(sl_dist, 6),
            "entry_time": datetime.now(timezone.utc).isoformat(),
        }

        self.state.set_position(sym, position)

        # Deduct commission
        pair_eq = self.state.get_pair_equity(sym) - commission
        self.state.set_pair_equity(sym, pair_eq)

        side_str = "LONG" if side == 1 else "SHORT"
        msg = (
            f"OPEN {sym} {side_str} {size_mult}x @ ${price:.4f} | "
            f"SL ${sl:.4f} | TP ${tp:.4f} | Size: {size:.6f}"
        )
        self.logger.info(f"  [{sym}] {msg}")
        self.telegram.send(f"🟢 {msg}")

        # Exchange order (testnet/live)
        if self.exchange:
            try:
                order_side = "buy" if side == 1 else "sell"
                self.exchange.create_market_order(sym, order_side, size)
                # Set SL and TP on exchange
                sl_side = "sell" if side == 1 else "buy"
                self.exchange.create_order(
                    sym, "stop_market", sl_side, size, None, {"stopPrice": sl}
                )
                self.exchange.create_order(
                    sym, "take_profit_market", sl_side, size, None, {"stopPrice": tp}
                )
                self.logger.info(f"  [{sym}] Exchange: order placed with SL/TP")
            except Exception as e:
                self.logger.error(f"  [{sym}] Exchange open error: {e}")

    # ── Core Cycle ──

    def _process_pair(self, sym: str, trader: PairTrader):
        """Process a single pair: check exits → check signal → RL decision → execute."""
        self.logger.info(f"\n  [{sym}] Processing...")

        # Fetch fresh data
        try:
            df = trader.fetch_fresh_data()
        except Exception as e:
            self.logger.error(f"  [{sym}] Data fetch failed: {e}")
            return

        last_bar = df.iloc[-1]
        price = float(last_bar["Close"])
        signal = int(last_bar["signal"])
        self.logger.info(
            f"  [{sym}] Price: ${price:.4f} | Signal: {signal} | "
            f"Last bar: {df.index[-1]}"
        )

        position = self.state.get_position(sym)
        pair_equity = self.state.get_pair_equity(sym)

        # 1. Check exits on open position
        if position:
            reason, exit_price = self._check_exits(sym, df, position)
            if reason:
                self._execute_close(sym, position, exit_price, reason)
                position = None
                self.state.set_position(sym, position) if position else None
            else:
                # Display unrealized P&L
                if position["side"] == 1:
                    ur_pnl = (price - position["entry_price"]) * position["size"]
                else:
                    ur_pnl = (position["entry_price"] - price) * position["size"]
                self.logger.info(
                    f"  [{sym}] OPEN {'LONG' if position['side']==1 else 'SHORT'} | "
                    f"Unrealized: ${ur_pnl:+.2f} | "
                    f"Trail SL: ${position['trail_sl']:.4f}"
                )

        # 2. Check for new entry signal (only if flat)
        if signal != 0 and position is None:
            # Cooldown check
            cd = self.state.get_cooldown(sym)
            in_cooldown = False
            if cd:
                last_exit = datetime.fromisoformat(cd["last_exit"])
                if last_exit.tzinfo is None:
                    last_exit = last_exit.replace(tzinfo=timezone.utc)
                hours_since = (
                    datetime.now(timezone.utc) - last_exit
                ).total_seconds() / 3600
                # cd_loss=8 bars × 4h = 32h, cd_win=4 bars × 4h = 16h
                cd_hours = 32.0 if cd["was_loss"] else 16.0
                in_cooldown = hours_since < cd_hours

            if in_cooldown:
                self.logger.info(f"  [{sym}] Signal detected but in COOLDOWN")
                return

            # Build observation and run RL inference
            peak_pair_eq = pair_equity  # simplified — use current as peak for new state
            obs = trader.build_observation(df, position, pair_equity, peak_pair_eq)
            action, action_name, logits = trader.predict_action(obs)

            logits_str = " ".join(f"{l:+.2f}" for l in logits)
            self.logger.info(
                f"  [{sym}] RL: {action_name} | logits: [{logits_str}]"
            )

            if action in (1, 2, 3):
                raw_mult = SIZE_MULTS[action]

                # DD circuit breaker (portfolio-level)
                current_dd = self.state.dd_pct
                if current_dd > DD_SIZING_CAP * 1.5:
                    self.logger.info(
                        f"  [{sym}] DD CIRCUIT BREAKER: SKIP "
                        f"(DD {current_dd*100:.1f}% > {DD_SIZING_CAP*150:.0f}%)"
                    )
                elif current_dd > DD_SIZING_CAP:
                    raw_mult = min(raw_mult, 0.5)
                    self.logger.info(
                        f"  [{sym}] DD CIRCUIT BREAKER: clamped to 0.5x "
                        f"(DD {current_dd*100:.1f}%)"
                    )
                    self._execute_open(sym, signal, raw_mult, df, pair_equity)
                else:
                    clamped_mult = min(raw_mult, MAX_SIZE_MULT)
                    self._execute_open(sym, signal, clamped_mult, df, pair_equity)

            elif action == 4 and position:
                self._execute_close(sym, position, price, "agent_close")

            else:
                self.logger.info(f"  [{sym}] Signal SKIPPED by RL agent")
        elif signal == 0 and position is None:
            self.logger.info(f"  [{sym}] No signal, no position — idle")

    def run_cycle(self):
        """Run one full trading cycle across all pairs."""
        cycle_start = datetime.now(timezone.utc)
        self.logger.info(f"\n{'='*60}")
        self.logger.info(
            f"  CYCLE — {cycle_start.strftime('%Y-%m-%d %H:%M UTC')} | "
            f"Mode: {self.mode} | Equity: ${self.state.equity:.2f}"
        )
        self.logger.info(f"{'='*60}")

        for sym in PAIRS:
            if sym not in self.traders:
                continue
            try:
                self._process_pair(sym, self.traders[sym])
            except Exception as e:
                self.logger.error(f"  [{sym}] Error: {e}", exc_info=True)
                self.telegram.send(f"⚠️ Error on {sym}: {e}")

        # Update total equity
        total_eq = sum(self.state.get_pair_equity(s) for s in PAIRS)
        self.state.equity = total_eq
        self.state.save()

        n_positions = len(self.state.data["positions"])
        pnl_pct = (
            (total_eq - self.state.data["initial_capital"])
            / self.state.data["initial_capital"]
            * 100
        )
        dd_pct = self.state.dd_pct * 100

        summary = (
            f"CYCLE DONE | Equity: ${total_eq:.2f} ({pnl_pct:+.1f}%) | "
            f"DD: {dd_pct:.1f}% | Open: {n_positions} | "
            f"Trades: {self.state.data['trade_count']}"
        )
        self.logger.info(f"\n  {summary}")
        self.telegram.send(f"📊 {summary}")

    def _is_candle_time(self) -> bool:
        """Check if current UTC time is within buffer after a 4h candle close."""
        now = datetime.now(timezone.utc)
        hour = now.hour
        minute = now.minute

        if hour in CANDLE_HOURS and minute < CANDLE_BUFFER_MIN + 5:
            if hour != self._last_cycle_hour:
                return True
        return False

    def start(self, once: bool = False):
        """Start the trading bot."""
        self.logger.info(f"\n{'='*60}")
        self.logger.info(f"  KEVO v6.1 — Live Paper Trading Bot")
        self.logger.info(f"  Mode: {self.mode} | Capital: ${self.capital:.0f}")
        self.logger.info(f"  Pairs: {len(self.traders)}/{len(PAIRS)} loaded")
        self.logger.info(f"  Inference: argmax (deterministic)")
        self.logger.info(
            f"  Telegram: {'ON' if self.telegram.enabled else 'OFF'}"
        )
        self.logger.info(f"{'='*60}\n")

        startup_msg = (
            f"🤖 <b>KEVO Bot Started</b>\n"
            f"Mode: {self.mode}\n"
            f"Capital: ${self.capital:.0f}\n"
            f"Pairs: {', '.join(self.traders.keys())}"
        )
        self.telegram.send(startup_msg)

        if once:
            self.logger.info("  Running single cycle (--once)...\n")
            self.run_cycle()
            return

        # Continuous mode — check every 30s for candle close
        self.logger.info(
            f"  Scheduled: {', '.join(f'{h:02d}:{CANDLE_BUFFER_MIN:02d}' for h in CANDLE_HOURS)} UTC"
        )
        self.logger.info("  Waiting for next candle close...\n")

        while True:
            try:
                if self._is_candle_time():
                    now = datetime.now(timezone.utc)
                    self._last_cycle_hour = now.hour
                    # Wait for buffer after candle close
                    wait_sec = max(0, CANDLE_BUFFER_MIN * 60 - now.minute * 60 - now.second)
                    if wait_sec > 0:
                        self.logger.info(
                            f"  Candle closed. Waiting {wait_sec}s for data propagation..."
                        )
                        time.sleep(wait_sec)
                    self.run_cycle()
                time.sleep(30)
            except KeyboardInterrupt:
                self.logger.info("\n  Bot stopped by user.")
                self.telegram.send("🛑 KEVO Bot stopped")
                self.state.save()
                break
            except Exception as e:
                self.logger.error(f"  Unexpected error: {e}", exc_info=True)
                self.telegram.send(f"⚠️ Bot error: {e}")
                time.sleep(60)  # wait before retry


# ────────────────────────────────────────────────────
# Main
# ────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="KEVO v6.1 — Live Trading Bot")
    parser.add_argument(
        "--mode",
        choices=["paper", "testnet", "live"],
        default="paper",
        help="Trading mode (default: paper)",
    )
    parser.add_argument(
        "--capital", type=float, default=500.0, help="Starting capital in USD"
    )
    parser.add_argument(
        "--confirm", action="store_true", help="Required for live mode"
    )
    parser.add_argument(
        "--once", action="store_true", help="Run one cycle then exit (debug)"
    )
    args = parser.parse_args()

    if args.mode == "live" and not args.confirm:
        print("ERROR: Live mode requires --confirm flag for safety.")
        print("Usage: python live_bot.py --mode live --confirm")
        sys.exit(1)

    bot = LiveBot(mode=args.mode, capital=args.capital)
    bot.start(once=args.once)


if __name__ == "__main__":
    main()
