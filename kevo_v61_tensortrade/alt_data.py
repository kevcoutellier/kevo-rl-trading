"""
KEVO v6.1 — Alternative Data Fetcher
Fetches and caches:
  1. Fear & Greed Index (alternative.me API — free, no key)
  2. Funding Rate (Binance Futures API — free, no key)
  3. Open Interest (Binance Futures API — free, no key)

All data is resampled to 4H to match the OHLCV timeframe.
"""

import os
import time
import json
import requests
import pandas as pd
import numpy as np
from datetime import datetime, timedelta

DATA_DIR = os.path.join(os.path.dirname(__file__), "data")


# ─────────────────────────────────────────────
# 1. Fear & Greed Index (daily → forward-fill to 4H)
# ─────────────────────────────────────────────

def fetch_fear_greed(since: str = "2023-01-01", use_cache: bool = True) -> pd.DataFrame:
    """Fetch Crypto Fear & Greed Index from alternative.me (0-100, daily)."""
    os.makedirs(DATA_DIR, exist_ok=True)
    cache_file = os.path.join(DATA_DIR, f"fear_greed_{since}.csv")

    if use_cache and os.path.exists(cache_file):
        df = pd.read_csv(cache_file, parse_dates=["Date"], index_col="Date")
        print(f"[ALT] Fear & Greed: {len(df)} days from cache")
        return df

    since_dt = pd.Timestamp(since)
    days = (pd.Timestamp.now() - since_dt).days + 30  # extra margin
    url = f"https://api.alternative.me/fng/?limit={days}&format=json"

    print(f"[ALT] Fetching Fear & Greed Index ({days} days)...")
    resp = requests.get(url, timeout=30, verify=False)
    resp.raise_for_status()
    data = resp.json()["data"]

    records = []
    for item in data:
        ts = pd.Timestamp(int(item["timestamp"]), unit="s")
        records.append({"Date": ts, "fear_greed": int(item["value"])})

    df = pd.DataFrame(records)
    df.set_index("Date", inplace=True)
    df.sort_index(inplace=True)
    df = df[~df.index.duplicated(keep="first")]
    df = df[df.index >= since_dt]

    df.to_csv(cache_file)
    print(f"[ALT] Fear & Greed: {len(df)} days fetched and cached")
    return df


# ─────────────────────────────────────────────
# 2. Funding Rate (Binance Futures — 8H intervals)
# ─────────────────────────────────────────────

def fetch_funding_rate(symbol: str = "SOLUSDT", since: str = "2023-01-01",
                       use_cache: bool = True) -> pd.DataFrame:
    """Fetch funding rate history from Binance Futures."""
    os.makedirs(DATA_DIR, exist_ok=True)
    cache_file = os.path.join(DATA_DIR, f"funding_{symbol}_{since}.csv")

    if use_cache and os.path.exists(cache_file):
        df = pd.read_csv(cache_file, parse_dates=["Date"], index_col="Date")
        print(f"[ALT] Funding Rate: {len(df)} records from cache")
        return df

    print(f"[ALT] Fetching Funding Rate for {symbol}...")
    base_url = "https://fapi.binance.com/fapi/v1/fundingRate"
    since_ts = int(pd.Timestamp(since).timestamp() * 1000)
    all_data = []
    limit = 1000

    while True:
        params = {"symbol": symbol, "startTime": since_ts, "limit": limit}
        resp = requests.get(base_url, params=params, timeout=30)
        resp.raise_for_status()
        data = resp.json()
        if not data:
            break
        all_data.extend(data)
        since_ts = data[-1]["fundingTime"] + 1
        if len(data) < limit:
            break
        time.sleep(0.2)

    records = []
    for item in all_data:
        records.append({
            "Date": pd.Timestamp(item["fundingTime"], unit="ms"),
            "funding_rate": float(item["fundingRate"]),
        })

    df = pd.DataFrame(records)
    df.set_index("Date", inplace=True)
    df.sort_index(inplace=True)
    df = df[~df.index.duplicated(keep="first")]

    df.to_csv(cache_file)
    print(f"[ALT] Funding Rate: {len(df)} records fetched and cached")
    return df


# ─────────────────────────────────────────────
# 3. Open Interest (Binance Futures — 5min/1H/4H/1D)
# ─────────────────────────────────────────────

def fetch_open_interest(symbol: str = "SOLUSDT", since: str = "2023-01-01",
                        use_cache: bool = True) -> pd.DataFrame:
    """Fetch open interest history from Binance Futures.
    Uses '1d' period (most history) then resamples to 4H via forward-fill."""
    os.makedirs(DATA_DIR, exist_ok=True)
    cache_file = os.path.join(DATA_DIR, f"oi_{symbol}_1d_{since}.csv")

    if use_cache and os.path.exists(cache_file):
        df = pd.read_csv(cache_file, parse_dates=["Date"], index_col="Date")
        print(f"[ALT] Open Interest: {len(df)} records from cache")
        return df

    print(f"[ALT] Fetching Open Interest for {symbol} (1d)...")
    base_url = "https://fapi.binance.com/futures/data/openInterestHist"
    all_data = []
    limit = 500
    # Binance OI hist has limited history — fetch without startTime first (gets latest),
    # then paginate backwards using endTime
    end_ts = None

    for _ in range(20):  # max 20 pages × 500 = 10000 days (plenty)
        params = {"symbol": symbol, "period": "1d", "limit": limit}
        if end_ts is not None:
            params["endTime"] = end_ts
        try:
            resp = requests.get(base_url, params=params, timeout=30)
            resp.raise_for_status()
            data = resp.json()
        except Exception as e:
            print(f"[ALT] OI request failed: {e}")
            break
        if not data:
            break
        all_data.extend(data)
        earliest_ts = min(d["timestamp"] for d in data)
        if earliest_ts <= int(pd.Timestamp(since).timestamp() * 1000):
            break
        end_ts = earliest_ts - 1
        if len(data) < limit:
            break
        time.sleep(0.5)

    if not all_data:
        print("[ALT] No OI data returned, creating empty DataFrame")
        return pd.DataFrame(columns=["open_interest", "oi_value"])

    records = []
    for item in all_data:
        records.append({
            "Date": pd.Timestamp(item["timestamp"], unit="ms"),
            "open_interest": float(item["sumOpenInterest"]),
            "oi_value": float(item["sumOpenInterestValue"]),
        })

    df = pd.DataFrame(records)
    df.set_index("Date", inplace=True)
    df.sort_index(inplace=True)
    df = df[~df.index.duplicated(keep="first")]

    df.to_csv(cache_file)
    print(f"[ALT] Open Interest: {len(df)} records fetched and cached")
    return df


# ─────────────────────────────────────────────
# Merge all alt data onto OHLCV 4H index
# ─────────────────────────────────────────────

def merge_alt_data(df: pd.DataFrame, since: str = "2023-01-01", symbol: str = "SOL/USDT") -> pd.DataFrame:
    """
    Fetch all alt data sources and merge onto the OHLCV DataFrame.
    Adds normalized columns: fear_greed_norm, funding_rate, funding_rate_ma,
    oi_change_pct, oi_change_pct_ma
    """
    # Convert symbol to Binance futures format: SOL/USDT → SOLUSDT
    binance_sym = symbol.replace("/", "")
    out = df.copy()
    idx = out.index

    # 1. Fear & Greed (daily → forward fill to 4H) — market-wide, not pair-specific
    try:
        fg = fetch_fear_greed(since=since)
        fg_4h = fg.reindex(idx, method="ffill")
        out["fear_greed"] = fg_4h["fear_greed"].values
        out["fear_greed_norm"] = (out["fear_greed"] - 50) / 50  # [-1, +1]
    except Exception as e:
        print(f"[ALT] Warning: Fear & Greed failed: {e}")
        out["fear_greed"] = 50.0
        out["fear_greed_norm"] = 0.0

    # 2. Funding Rate (8H → forward fill to 4H) — pair-specific
    try:
        fr = fetch_funding_rate(symbol=binance_sym, since=since)
        fr_4h = fr.reindex(idx, method="ffill")
        out["funding_rate"] = fr_4h["funding_rate"].values
        out["funding_rate_ma"] = out["funding_rate"].rolling(6, min_periods=1).mean()
    except Exception as e:
        print(f"[ALT] Warning: Funding Rate failed: {e}")
        out["funding_rate"] = 0.0
        out["funding_rate_ma"] = 0.0

    # 3. Open Interest (daily → forward fill to 4H) — pair-specific
    try:
        oi = fetch_open_interest(symbol=binance_sym, since=since)
        oi_4h = oi.reindex(idx, method="ffill")
        out["open_interest"] = oi_4h["open_interest"].values
        out["oi_change_pct"] = out["open_interest"].pct_change(1).fillna(0) * 100
        out["oi_change_pct_ma"] = out["oi_change_pct"].rolling(6, min_periods=1).mean()
    except Exception as e:
        print(f"[ALT] Warning: Open Interest failed: {e}")
        out["oi_change_pct"] = 0.0
        out["oi_change_pct_ma"] = 0.0

    # Fill any remaining NaN
    for col in ["fear_greed_norm", "funding_rate", "funding_rate_ma",
                "oi_change_pct", "oi_change_pct_ma"]:
        out[col] = out[col].fillna(0)

    return out


if __name__ == "__main__":
    from data_fetcher import fetch_ohlcv
    from indicators import compute_indicators

    df = fetch_ohlcv()
    df = compute_indicators(df)
    df = merge_alt_data(df)

    print(f"\nShape: {df.shape}")
    alt_cols = ["fear_greed_norm", "funding_rate", "funding_rate_ma",
                "oi_change_pct", "oi_change_pct_ma"]
    print(f"\nAlt data columns:")
    for col in alt_cols:
        vals = df[col]
        print(f"  {col}: min={vals.min():.4f} max={vals.max():.4f} mean={vals.mean():.4f}")
    print(f"\nLast 5 rows:")
    print(df[alt_cols].tail())
