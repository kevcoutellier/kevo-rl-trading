"""
KEVO v6.1 — Technical Indicators
Compute all indicators used by the KEVO strategy as DataFrame columns.
"""

import pandas as pd
import numpy as np
from ta.trend import EMAIndicator, ADXIndicator, MACD
from ta.volatility import AverageTrueRange
from ta.volume import VolumeWeightedAveragePrice


def compute_indicators(
    df: pd.DataFrame,
    ema_fast: int = 20,
    ema_slow: int = 50,
    ema_trend: int = 200,
    macd_fast: int = 12,
    macd_slow: int = 26,
    macd_signal: int = 9,
    atr_period: int = 14,
    adx_period: int = 14,
    vol_ma_period: int = 20,
) -> pd.DataFrame:
    """
    Add all KEVO v6.1 indicators to the DataFrame.

    Returns a copy with new columns:
        ema20, ema50, ema200, macd_line, macd_signal, macd_hist,
        atr, adx, vol_ma, ema_spread, body_ratio
    """
    out = df.copy()
    close = out["Close"]
    high = out["High"]
    low = out["Low"]
    volume = out["Volume"]

    # --- EMAs ---
    out["ema20"] = EMAIndicator(close, window=ema_fast).ema_indicator()
    out["ema50"] = EMAIndicator(close, window=ema_slow).ema_indicator()
    out["ema200"] = EMAIndicator(close, window=ema_trend).ema_indicator()

    # --- EMA spread (normalized) ---
    out["ema_spread"] = (out["ema20"] - out["ema50"]) / close * 100

    # --- MACD ---
    macd = MACD(close, window_slow=macd_slow, window_fast=macd_fast, window_sign=macd_signal)
    out["macd_line"] = macd.macd()
    out["macd_signal"] = macd.macd_signal()
    out["macd_hist"] = macd.macd_diff()
    out["macd_hist_rising"] = out["macd_hist"] > out["macd_hist"].shift(1)
    out["macd_hist_falling"] = out["macd_hist"] < out["macd_hist"].shift(1)

    # --- ATR ---
    atr_ind = AverageTrueRange(high, low, close, window=atr_period)
    out["atr"] = atr_ind.average_true_range()

    # --- ADX (trend strength) ---
    adx_ind = ADXIndicator(high, low, close, window=adx_period)
    out["adx"] = adx_ind.adx()
    out["di_plus"] = adx_ind.adx_pos()
    out["di_minus"] = adx_ind.adx_neg()

    # --- Volume MA ---
    out["vol_ma"] = volume.rolling(window=vol_ma_period).mean()
    out["vol_ratio"] = volume / out["vol_ma"].replace(0, np.nan)

    # --- Candle body ratio ---
    candle_range = high - low
    body = (close - out["Open"]).abs()
    out["body_ratio"] = np.where(candle_range > 0, body / candle_range, 0)

    # --- Bullish / Bearish candle ---
    out["is_bull_candle"] = (close > out["Open"]).astype(float)
    out["is_bear_candle"] = (close < out["Open"]).astype(float)

    # --- Normalized close vs EMAs ---
    out["close_vs_ema20"] = (close - out["ema20"]) / out["atr"].replace(0, np.nan)
    out["close_vs_ema50"] = (close - out["ema50"]) / out["atr"].replace(0, np.nan)

    # --- Returns ---
    out["return_1"] = close.pct_change(1)
    out["return_4"] = close.pct_change(4)
    out["return_12"] = close.pct_change(12)

    # --- Volatility (rolling std of returns) ---
    out["volatility_20"] = out["return_1"].rolling(20).std()

    out.dropna(inplace=True)
    return out


def compute_mtf_features(df_4h: pd.DataFrame, df_1h: pd.DataFrame, df_1d: pd.DataFrame) -> pd.DataFrame:
    """
    Add multi-timeframe features from 1h and Daily data to the 4h DataFrame.
    
    Features added (8 total):
    - Daily: ema20_1d, ema50_1d, adx_1d, return_1d
    - 1h: ema20_1h, ema50_1h, adx_1h, return_1h
    
    All features are resampled/forward-filled to align with 4h candles.
    """
    out = df_4h.copy()
    
    # Compute indicators on Daily
    df_1d_ind = compute_indicators(df_1d)
    daily_features = df_1d_ind[["ema20", "ema50", "adx", "return_1"]].copy()
    daily_features.columns = ["ema20_1d", "ema50_1d", "adx_1d", "return_1d"]
    
    # Compute indicators on 1h
    df_1h_ind = compute_indicators(df_1h)
    hourly_features = df_1h_ind[["ema20", "ema50", "adx", "return_1"]].copy()
    hourly_features.columns = ["ema20_1h", "ema50_1h", "adx_1h", "return_1h"]
    
    # Merge Daily features (forward fill to 4h)
    out = out.join(daily_features, how="left")
    out[["ema20_1d", "ema50_1d", "adx_1d", "return_1d"]] = out[["ema20_1d", "ema50_1d", "adx_1d", "return_1d"]].ffill()
    
    # Merge 1h features (forward fill to 4h)
    out = out.join(hourly_features, how="left")
    out[["ema20_1h", "ema50_1h", "adx_1h", "return_1h"]] = out[["ema20_1h", "ema50_1h", "adx_1h", "return_1h"]].ffill()
    
    # Drop rows with NaN in MTF features
    out.dropna(subset=["ema20_1d", "ema50_1d", "adx_1d", "return_1d", "ema20_1h", "ema50_1h", "adx_1h", "return_1h"], inplace=True)
    
    return out


if __name__ == "__main__":
    from data_fetcher import fetch_ohlcv

    df = fetch_ohlcv()
    df = compute_indicators(df)
    print(df.columns.tolist())
    print(df.tail(5))
