"""
KEVO v6.1 — Custom Gymnasium Trading Environment (Optimized)
The RL agent acts as a FILTER on top of KEVO v6 signals with dynamic sizing.

Actions:
    0 = SKIP (do nothing / skip signal)
    1 = SIZE 0.5x (enter with half position)
    2 = SIZE 1.0x (enter with normal position — same as baseline)
    3 = SIZE 2.0x (enter with double position — high conviction)
    4 = CLOSE POSITION (exit current trade early)

Observation space:
    Normalized technical indicators + portfolio state + KEVO signal info

Performance: all data pre-converted to numpy arrays at init — no df.iloc in step().
"""

import gymnasium as gym
from gymnasium import spaces
import numpy as np
import pandas as pd


# Feature columns the agent observes
FEATURE_COLS = [
    "ema_spread",
    "close_vs_ema20",
    "close_vs_ema50",
    "macd_hist",
    "macd_line",
    "adx",
    "di_plus",
    "di_minus",
    "atr",
    "vol_ratio",
    "body_ratio",
    "is_bull_candle",
    "is_bear_candle",
    "return_1",
    "return_4",
    "return_12",
    "volatility_20",
    "signal",  # 1=long, -1=short, 0=none from KEVO v6
    # Alt data features
    "fear_greed_norm",
    "funding_rate",
    "funding_rate_ma",
    "oi_change_pct",
    "oi_change_pct_ma",
]

# Portfolio state features added at runtime
PORTFOLIO_FEATURES = 4  # position_side, unrealized_pnl_pct, bars_in_trade, dd_from_peak


class KEVOTradingEnv(gym.Env):
    """
    Gymnasium environment for KEVO v6.1 RL signal filtering.
    All market data pre-loaded as numpy arrays for fast step() execution.
    """

    metadata = {"render_modes": ["human"]}

    def __init__(
        self,
        df: pd.DataFrame,
        initial_capital: float = 100.0,
        risk_pct: float = 3.0,
        sl_atr_mult: float = 1.5,
        sl_max_pct: float = 8.0,
        commission_pct: float = 0.1,
        max_position_pct: float = 50.0,
        dd_penalty_lambda: float = 2.0,
        dd_threshold: float = 0.10,
        skip_penalty: float = 0.01,
        trade_bonus: float = 0.02,
        min_trade_ratio: float = 0.20,
        cd_win: int = 4,
        cd_loss: int = 8,
        tp_rr: float = 3.0,
        max_size_mult: float = 2.0,
        dd_sizing_cap: float = 0.15,
    ):
        super().__init__()

        df = df.reset_index(drop=True)
        self.n_bars = len(df)
        self.initial_capital = initial_capital
        self.risk_pct = risk_pct
        self.sl_atr_mult = sl_atr_mult
        self.sl_max_pct = sl_max_pct
        self.commission_pct = commission_pct
        self.max_position_pct = max_position_pct
        self.dd_penalty_lambda = dd_penalty_lambda
        self.dd_threshold = dd_threshold
        self.skip_penalty = skip_penalty
        self.trade_bonus = trade_bonus
        self.min_trade_ratio = min_trade_ratio
        self.cd_win = cd_win
        self.cd_loss = cd_loss
        self.tp_rr = tp_rr
        self.max_size_mult = max_size_mult
        self.dd_sizing_cap = dd_sizing_cap

        # Validate features exist
        for col in FEATURE_COLS:
            assert col in df.columns, f"Missing column: {col}"

        # Pre-convert ALL data to numpy arrays (huge speed boost)
        self._features = np.nan_to_num(
            df[FEATURE_COLS].values.astype(np.float32), nan=0.0, posinf=10.0, neginf=-10.0
        )
        self._close = df["Close"].values.astype(np.float64)
        self._high = df["High"].values.astype(np.float64)
        self._low = df["Low"].values.astype(np.float64)
        self._atr = df["atr"].values.astype(np.float64)
        self._signal = df["signal"].values.astype(np.int32)

        n_obs = len(FEATURE_COLS) + PORTFOLIO_FEATURES
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(n_obs,), dtype=np.float32
        )

        # 0=skip, 1=size_0.5x, 2=size_1x, 3=size_2x, 4=close_position
        self.action_space = spaces.Discrete(5)
        self._SIZE_MULTS = {1: 0.5, 2: 1.0, 3: 2.0}  # action → sizing multiplier

        # Pre-allocate tracking arrays
        self._equity_buf = np.zeros(self.n_bars, dtype=np.float64)
        self._dd_buf = np.zeros(self.n_bars, dtype=np.float64)

        self._reset_state()

    def _reset_state(self):
        self.current_step = 0
        self.equity = self.initial_capital
        self.peak_equity = self.initial_capital
        self.cash = self.initial_capital
        self.position_side = 0  # 0=flat, 1=long, -1=short
        self.position_size = 0.0
        self.entry_price = 0.0
        self.entry_sl = 0.0
        self.entry_bar = 0
        self.trail_sl = 0.0
        self.entry_tp = 0.0
        self.entry_r = 0.0
        self._buf_idx = 0

        # Cooldown tracking (match Pine Script)
        self.last_exit_bar = -999
        self.last_was_loss = False

        # Tracking
        self.trades = []
        self.signals_seen = 0
        self.signals_taken = 0
        self.signals_skipped = 0

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self._reset_state()
        self._advance_to_decision()
        return self._get_obs(), {}

    def _get_obs(self) -> np.ndarray:
        i = self.current_step
        market = self._features[i]

        unrealized_pnl_pct = 0.0
        bars_in_trade = 0.0
        if self.position_side != 0:
            price = self._close[i]
            if self.position_side == 1:
                unrealized_pnl_pct = (price - self.entry_price) / max(self.entry_price, 0.001)
            else:
                unrealized_pnl_pct = (self.entry_price - price) / max(self.entry_price, 0.001)
            bars_in_trade = (i - self.entry_bar) / 100.0

        dd_from_peak = 0.0
        if self.peak_equity > 0:
            dd_from_peak = (self.peak_equity - self.equity) / self.peak_equity

        portfolio = np.array([
            self.position_side, unrealized_pnl_pct, bars_in_trade, dd_from_peak
        ], dtype=np.float32)

        return np.concatenate([market, portfolio])

    def _calc_size(self, price: float, sl_dist: float) -> float:
        risk_amt = self.equity * self.risk_pct / 100.0
        coins = risk_amt / max(sl_dist, 0.001)
        max_coins = (self.equity * self.max_position_pct / 100.0) / max(price, 0.001)
        return max(min(coins, max_coins), 0.001)

    def _open(self, side: int, size_mult: float = 1.0):
        i = self.current_step
        price = self._close[i]
        atr = self._atr[i]

        sl_dist = min(atr * self.sl_atr_mult, price * self.sl_max_pct / 100.0)

        self.position_side = side
        self.entry_price = price
        self.entry_r = sl_dist
        self.entry_bar = i
        self.entry_size_mult = size_mult
        self.position_size = self._calc_size(price, sl_dist) * size_mult
        self.cash -= self.position_size * price * self.commission_pct / 100.0

        sl = price - sl_dist if side == 1 else price + sl_dist
        self.entry_sl = sl
        self.trail_sl = sl
        self.entry_tp = price + sl_dist * self.tp_rr if side == 1 else price - sl_dist * self.tp_rr

    def _close_pos(self, reason: str = "agent", fill_price: float = 0.0):
        i = self.current_step
        exit_price = fill_price if fill_price > 0 else self._close[i]

        if self.position_side == 1:
            pnl = (exit_price - self.entry_price) * self.position_size
        else:
            pnl = (self.entry_price - exit_price) * self.position_size

        net_pnl = pnl - self.position_size * exit_price * self.commission_pct / 100.0
        self.cash += net_pnl
        self.equity = self.cash

        self.trades.append({
            "entry_bar": self.entry_bar,
            "exit_bar": i,
            "side": self.position_side,
            "entry_price": self.entry_price,
            "exit_price": exit_price,
            "size": self.position_size,
            "size_mult": getattr(self, 'entry_size_mult', 1.0),
            "pnl": net_pnl,
            "pnl_pct": net_pnl / self.initial_capital * 100,
            "reason": reason,
        })

        # Cooldown: record exit bar and loss status
        self.last_exit_bar = i
        self.last_was_loss = (net_pnl < 0)

        self.position_side = 0
        self.position_size = 0.0
        self.entry_price = 0.0
        self.trail_sl = 0.0
        self.entry_tp = 0.0
        self.entry_r = 0.0

    def _update_trail(self):
        i = self.current_step
        price = self._close[i]
        atr = self._atr[i]

        if self.position_side == 1 and self.entry_r > 0:
            pnl_r = (price - self.entry_price) / self.entry_r
            if pnl_r >= 1.0:
                self.trail_sl = max(self.trail_sl, self.entry_price)
            if pnl_r >= 1.5:
                self.trail_sl = max(self.trail_sl, price - atr)
        elif self.position_side == -1 and self.entry_r > 0:
            pnl_r = (self.entry_price - price) / self.entry_r
            if pnl_r >= 1.0:
                self.trail_sl = min(self.trail_sl, self.entry_price)
            if pnl_r >= 1.5:
                self.trail_sl = min(self.trail_sl, price + atr)

    def _check_tp(self) -> bool:
        """Check if TP is hit (Trail+TP mode). Checked BEFORE SL on same bar."""
        if self.tp_rr <= 0 or self.entry_tp == 0:
            return False
        i = self.current_step
        if self.position_side == 1 and self._high[i] >= self.entry_tp:
            self._close_pos("tp", fill_price=self.entry_tp)
            return True
        elif self.position_side == -1 and self._low[i] <= self.entry_tp:
            self._close_pos("tp", fill_price=self.entry_tp)
            return True
        return False

    def _check_sl(self) -> bool:
        i = self.current_step
        if self.position_side == 1 and self._low[i] <= self.trail_sl:
            self._close_pos("trail_sl", fill_price=self.trail_sl)
            return True
        elif self.position_side == -1 and self._high[i] >= self.trail_sl:
            self._close_pos("trail_sl", fill_price=self.trail_sl)
            return True
        return False

    def _advance_to_decision(self):
        """Fast-forward through bars where no decision is needed (flat + no signal).
        Updates equity tracking along the way. Returns True if episode ended."""
        while self.current_step < self.n_bars - 1:
            signal = self._signal[self.current_step]
            # Decision needed if: signal present OR position open
            if signal != 0 or self.position_side != 0:
                return False
            # Auto-advance: record equity (flat, no change)
            if self._buf_idx < len(self._equity_buf):
                self._equity_buf[self._buf_idx] = self.equity
                dd = (self.peak_equity - self.equity) / max(self.peak_equity, 0.001)
                self._dd_buf[self._buf_idx] = dd
                self._buf_idx += 1
            self.current_step += 1
        return self.current_step >= self.n_bars - 1

    def step(self, action: int):
        i = self.current_step
        signal = self._signal[i]
        prev_equity = self.equity

        # 1. TP check first (Pine: limit orders checked before stops)
        #    Then SL check (with PREVIOUS trail), then update trail for next bar
        exit_hit = False
        if self.position_side != 0:
            exit_hit = self._check_tp()
            if not exit_hit:
                exit_hit = self._check_sl()
            if not exit_hit:
                self._update_trail()

        # 2. Cooldown check (match Pine Script cd_win / cd_loss)
        cd_bars = self.cd_loss if self.last_was_loss else self.cd_win
        in_cooldown = (i - self.last_exit_bar) < cd_bars

        # 3. Process action (0=skip, 1=0.5x, 2=1x, 3=2x, 4=close)
        if not exit_hit:
            if action in (1, 2, 3) and signal != 0 and self.position_side == 0 and not in_cooldown:
                raw_mult = self._SIZE_MULTS[action]
                # DD circuit breaker: clamp sizing when in drawdown
                current_dd_pct = (self.peak_equity - self.equity) / max(self.peak_equity, 0.001)
                if current_dd_pct > self.dd_sizing_cap * 1.5:
                    # Severe DD: skip all new entries
                    self.signals_skipped += 1
                else:
                    if current_dd_pct > self.dd_sizing_cap:
                        # Moderate DD: force defensive sizing
                        raw_mult = min(raw_mult, 0.5)
                    # Apply hard cap
                    clamped_mult = min(raw_mult, self.max_size_mult)
                    self._open(signal, size_mult=clamped_mult)
                    self.signals_taken += 1
            elif action == 4 and self.position_side != 0:
                self._close_pos("agent_close")
            elif action == 0 and signal != 0 and self.position_side == 0 and not in_cooldown:
                self.signals_skipped += 1

        if signal != 0 and not in_cooldown:
            self.signals_seen += 1

        # 3. Update equity
        if self.position_side != 0:
            price = self._close[i]
            if self.position_side == 1:
                self.equity = self.cash + (price - self.entry_price) * self.position_size
            else:
                self.equity = self.cash + (self.entry_price - price) * self.position_size
        else:
            self.equity = self.cash

        self.peak_equity = max(self.peak_equity, self.equity)
        current_dd = (self.peak_equity - self.equity) / max(self.peak_equity, 0.001)

        # 4. Record
        if self._buf_idx < len(self._equity_buf):
            self._equity_buf[self._buf_idx] = self.equity
            self._dd_buf[self._buf_idx] = current_dd
            self._buf_idx += 1

        # 5. Reward
        equity_return = (self.equity - prev_equity) / max(prev_equity, 0.001)

        dd_penalty = 0.0
        if current_dd > self.dd_threshold:
            dd_penalty = self.dd_penalty_lambda * (current_dd - self.dd_threshold)

        skip_cost = self.skip_penalty if (action == 0 and signal != 0 and self.position_side == 0) else 0.0

        trade_reward = 0.0
        if exit_hit and self.trades:
            last_trade = self.trades[-1]
            last_pnl = last_trade["pnl"]
            size_mult = last_trade.get("size_mult", 1.0)
            if last_pnl > 0:
                # Bonus scales with sizing: reward conviction on winners
                trade_reward = self.trade_bonus * (last_pnl / max(self.initial_capital, 1)) * (1 + 0.5 * (size_mult - 1))
            elif last_pnl < 0 and size_mult > 1.0:
                # Extra penalty for oversizing on losers
                trade_reward = -self.trade_bonus * abs(last_pnl / max(self.initial_capital, 1)) * 0.5 * (size_mult - 1)

        reward = equity_return - dd_penalty - skip_cost + trade_reward

        # 6. Advance — skip non-decision bars
        self.current_step += 1
        episode_ended = self._advance_to_decision()
        terminated = episode_ended or self.current_step >= self.n_bars - 1
        truncated = self.equity <= 0

        if terminated or truncated:
            total_return = (self.equity - self.initial_capital) / self.initial_capital
            max_dd = self._dd_buf[:self._buf_idx].max() if self._buf_idx > 0 else 0

            if max_dd > 0:
                reward += 1.0 * (total_return / max(max_dd, 0.01))

            if self.signals_seen > 0:
                take_ratio = self.signals_taken / self.signals_seen
                if take_ratio < self.min_trade_ratio:
                    reward -= 1.0 * (self.min_trade_ratio - take_ratio)

            if total_return > 0:
                reward += 0.5 * total_return

        obs = self._get_obs() if not (terminated or truncated) else np.zeros(
            self.observation_space.shape, dtype=np.float32
        )

        info = {
            "equity": self.equity,
            "dd": current_dd,
            "n_trades": len(self.trades),
            "signals_taken": self.signals_taken,
        }

        return obs, reward, terminated, truncated, info

    def get_results(self) -> dict:
        """Get backtest results summary."""
        trades_df = pd.DataFrame(self.trades) if self.trades else pd.DataFrame()
        equity_arr = self._equity_buf[:self._buf_idx].copy()
        dd_arr = self._dd_buf[:self._buf_idx].copy()

        total_return = (self.equity - self.initial_capital) / self.initial_capital * 100
        max_dd = dd_arr.max() * 100 if len(dd_arr) > 0 else 0

        n_wins = n_losses = 0
        gross_profit = gross_loss = 0.0
        if len(trades_df) > 0:
            n_wins = int((trades_df["pnl"] > 0).sum())
            n_losses = int((trades_df["pnl"] <= 0).sum())
            gross_profit = trades_df.loc[trades_df["pnl"] > 0, "pnl"].sum()
            gross_loss = abs(trades_df.loc[trades_df["pnl"] <= 0, "pnl"].sum())

        win_rate = n_wins / max(n_wins + n_losses, 1) * 100
        profit_factor = gross_profit / max(gross_loss, 0.001)

        return {
            "total_return_pct": round(total_return, 2),
            "max_drawdown_pct": round(max_dd, 2),
            "n_trades": len(self.trades),
            "n_wins": n_wins,
            "n_losses": n_losses,
            "win_rate": round(win_rate, 1),
            "profit_factor": round(profit_factor, 2),
            "final_equity": round(self.equity, 2),
            "signals_seen": self.signals_seen,
            "signals_taken": self.signals_taken,
            "signals_skipped": self.signals_skipped,
            "filter_rate": round(
                self.signals_skipped / max(self.signals_seen, 1) * 100, 1
            ),
            "avg_size_mult": round(
                trades_df["size_mult"].mean(), 2
            ) if len(trades_df) > 0 and "size_mult" in trades_df.columns else 1.0,
            "trades": trades_df,
            "equity_curve": equity_arr,
            "dd_curve": dd_arr,
        }
