"""
KEVO v6.1 — Rule-Based Signal Generator
Replicates the KEVO v6 Pine Script logic in Python.
Produces raw LONG/SHORT signals that the RL agent will filter.
"""

import pandas as pd
import numpy as np


def generate_signals(
    df: pd.DataFrame,
    pb_buffer_pct: float = 0.8,
    min_body_ratio: float = 0.3,
    require_volume: bool = True,
    vol_mult: float = 1.0,
    macd_mode: str = "histogram",
    use_ema200: bool = True,
    pb_mode: str = "Both",
    cd_win: int = 4,
    cd_loss: int = 8,
) -> pd.DataFrame:
    """
    Generate KEVO v6 signals on an indicator-enriched DataFrame.

    Adds columns:
        trend_bull, trend_bear,
        pb_bull, pb_bear,
        bounce_bull, bounce_bear,
        macd_ok_bull, macd_ok_bear,
        vol_ok,
        signal_long, signal_short, signal (1=long, -1=short, 0=none)
    """
    out = df.copy()
    buf = pb_buffer_pct / 100.0

    # ── TREND (with EMA200 filter if enabled) ──
    if use_ema200:
        out["trend_bull"] = (out["ema20"] > out["ema50"]) & (out["ema50"] > out["ema200"])
        out["trend_bear"] = (out["ema20"] < out["ema50"]) & (out["ema50"] < out["ema200"])
    else:
        out["trend_bull"] = out["ema20"] > out["ema50"]
        out["trend_bear"] = out["ema20"] < out["ema50"]

    # ── PULLBACK ──
    # Pullback to EMA20
    out["near_20_bull"] = (out["Low"] <= out["ema20"] * (1 + buf)) & (out["Close"] > out["ema20"])
    out["near_20_bear"] = (out["High"] >= out["ema20"] * (1 - buf)) & (out["Close"] < out["ema20"])

    # Pullback to EMA50
    out["near_50_bull"] = (
        (out["Low"] <= out["ema50"] * (1 + buf))
        & (out["Low"] >= out["ema50"] * (1 - buf))
        & (out["Close"] > out["ema50"])
    )
    out["near_50_bear"] = (
        (out["High"] >= out["ema50"] * (1 - buf))
        & (out["High"] <= out["ema50"] * (1 + buf))
        & (out["Close"] < out["ema50"])
    )

    # Select pullback mode
    if pb_mode == "EMA20":
        out["pb_bull"] = out["near_20_bull"]
        out["pb_bear"] = out["near_20_bear"]
    elif pb_mode == "EMA50":
        out["pb_bull"] = out["near_50_bull"]
        out["pb_bear"] = out["near_50_bear"]
    else:  # Both
        out["pb_bull"] = out["near_20_bull"] | out["near_50_bull"]
        out["pb_bear"] = out["near_20_bear"] | out["near_50_bear"]

    # ── BOUNCE CANDLE ──
    out["bounce_bull"] = (out["Close"] > out["Open"]) & (out["body_ratio"] >= min_body_ratio)
    out["bounce_bear"] = (out["Close"] < out["Open"]) & (out["body_ratio"] >= min_body_ratio)

    # ── VOLUME ──
    if require_volume:
        out["vol_ok"] = out["Volume"] > out["vol_ma"] * vol_mult
    else:
        out["vol_ok"] = True

    # ── MACD CONFIRMATION ──
    out["macd_hist_bull"] = out["macd_hist"] > out["macd_hist"].shift(1)
    out["macd_hist_bear"] = out["macd_hist"] < out["macd_hist"].shift(1)

    # Crossover detection (within last 5 bars)
    macd_cross_bull = (out["macd_line"] > out["macd_signal"]) & (
        out["macd_line"].shift(1) <= out["macd_signal"].shift(1)
    )
    macd_cross_bear = (out["macd_line"] < out["macd_signal"]) & (
        out["macd_line"].shift(1) >= out["macd_signal"].shift(1)
    )
    # Rolling 5-bar window for crossover
    out["macd_cross_bull"] = macd_cross_bull.rolling(5, min_periods=1).max().astype(bool)
    out["macd_cross_bear"] = macd_cross_bear.rolling(5, min_periods=1).max().astype(bool)

    if macd_mode == "histogram":
        out["macd_ok_bull"] = out["macd_hist_bull"]
        out["macd_ok_bear"] = out["macd_hist_bear"]
    elif macd_mode == "crossover":
        out["macd_ok_bull"] = out["macd_cross_bull"]
        out["macd_ok_bear"] = out["macd_cross_bear"]
    else:  # both
        out["macd_ok_bull"] = out["macd_hist_bull"] | out["macd_cross_bull"]
        out["macd_ok_bear"] = out["macd_hist_bear"] | out["macd_cross_bear"]

    # ── FINAL SIGNALS ──
    out["signal_long"] = (
        out["trend_bull"]
        & out["pb_bull"]
        & out["bounce_bull"]
        & out["vol_ok"]
        & out["macd_ok_bull"]
    )
    out["signal_short"] = (
        out["trend_bear"]
        & out["pb_bear"]
        & out["bounce_bear"]
        & out["vol_ok"]
        & out["macd_ok_bear"]
    )

    # Unified signal column: 1=long, -1=short, 0=none
    # NOTE: No cooldown here — cooldown is handled by the environment
    # where actual trade exit timing is known.
    out["signal"] = 0
    out.loc[out["signal_long"], "signal"] = 1
    out.loc[out["signal_short"], "signal"] = -1

    return out


def count_signals(df: pd.DataFrame) -> dict:
    """Quick summary of signal counts."""
    return {
        "total_bars": len(df),
        "long_signals": int(df["signal_long"].sum()),
        "short_signals": int(df["signal_short"].sum()),
        "total_signals": int((df["signal"] != 0).sum()),
    }


if __name__ == "__main__":
    from data_fetcher import fetch_ohlcv
    from indicators import compute_indicators

    df = fetch_ohlcv()
    df = compute_indicators(df)
    df = generate_signals(df)
    print(count_signals(df))
    print(df[df["signal"] != 0][["Close", "signal"]].tail(20))
