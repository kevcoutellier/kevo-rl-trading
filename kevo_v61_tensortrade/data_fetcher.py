"""
KEVO v6.1 — Data Fetcher
Fetch SOL/USDT 4H OHLCV data from Binance via ccxt.
Caches data locally to avoid repeated API calls.
"""

import os
import pandas as pd
import ccxt
from datetime import datetime, timedelta


DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
DEFAULT_SYMBOL = "SOL/USDT"
DEFAULT_TIMEFRAME = "4h"
DEFAULT_EXCHANGE = "binance"


def fetch_ohlcv(
    symbol: str = DEFAULT_SYMBOL,
    timeframe: str = DEFAULT_TIMEFRAME,
    since: str = "2023-01-01",
    exchange_id: str = DEFAULT_EXCHANGE,
    use_cache: bool = True,
) -> pd.DataFrame:
    """
    Fetch OHLCV data from exchange with caching.

    Args:
        symbol: Trading pair (e.g. 'SOL/USDT')
        timeframe: Candle timeframe (e.g. '4h', '1h', '1d')
        since: Start date string 'YYYY-MM-DD'
        exchange_id: Exchange name for ccxt
        use_cache: If True, load from local CSV if available

    Returns:
        DataFrame with columns: Date, Open, High, Low, Close, Volume (DatetimeIndex)
    """
    os.makedirs(DATA_DIR, exist_ok=True)
    cache_file = os.path.join(
        DATA_DIR,
        f"{symbol.replace('/', '_')}_{timeframe}_{since}.csv",
    )

    if use_cache and os.path.exists(cache_file):
        df = pd.read_csv(cache_file, parse_dates=["Date"], index_col="Date")
        print(f"[DATA] Loaded {len(df)} candles from cache: {cache_file}")
        return df

    print(f"[DATA] Fetching {symbol} {timeframe} from {exchange_id} since {since}...")
    exchange_class = getattr(ccxt, exchange_id)
    exchange = exchange_class({"enableRateLimit": True})

    since_ts = exchange.parse8601(f"{since}T00:00:00Z")
    all_ohlcv = []
    limit = 1000

    while True:
        ohlcv = exchange.fetch_ohlcv(symbol, timeframe, since=since_ts, limit=limit)
        if not ohlcv:
            break
        all_ohlcv.extend(ohlcv)
        since_ts = ohlcv[-1][0] + 1
        if len(ohlcv) < limit:
            break

    df = pd.DataFrame(all_ohlcv, columns=["Date", "Open", "High", "Low", "Close", "Volume"])
    df["Date"] = pd.to_datetime(df["Date"], unit="ms")
    df.set_index("Date", inplace=True)
    df = df[~df.index.duplicated(keep="first")]
    df.sort_index(inplace=True)

    df.to_csv(cache_file)
    print(f"[DATA] Fetched {len(df)} candles, cached to {cache_file}")
    return df


def load_csv(path: str) -> pd.DataFrame:
    """Load OHLCV from a local CSV file."""
    df = pd.read_csv(path, parse_dates=["Date"], index_col="Date")
    for col in ["Open", "High", "Low", "Close", "Volume"]:
        if col not in df.columns:
            raise ValueError(f"Missing column: {col}")
    return df


if __name__ == "__main__":
    df = fetch_ohlcv()
    print(df.tail(10))
    print(f"\nShape: {df.shape}")
    print(f"Range: {df.index[0]} → {df.index[-1]}")
