"""Unified intraday market data wrapper: SmartAPI primary + yfinance auto fallback."""

from __future__ import annotations

from typing import Optional

import pandas as pd

from broker_feed import SmartAPIFeed

_LAST_DATA_SOURCE = "NONE"


def get_last_data_source() -> str:
    """Return data source used by the most recent fetch: 'SMARTAPI', 'YFINANCE', or 'NONE'."""
    return _LAST_DATA_SOURCE


def _to_yf_symbol(symbol: str) -> str:
    clean = symbol.upper().replace("-EQ", "").strip()
    if clean in ("NIFTY", "NIFTY50", "^NSEI"):
        return "^NSEI"
    return clean if clean.endswith(".NS") else f"{clean}.NS"


def _normalize_yf_df(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame(columns=["Open", "High", "Low", "Close", "Volume"])
    out = df.copy()
    if isinstance(out.columns, pd.MultiIndex):
        out.columns = out.columns.get_level_values(0)
    cols = [c for c in ("Open", "High", "Low", "Close", "Volume") if c in out.columns]
    out = out[cols].copy()
    if getattr(out.index, "tz", None) is not None:
        out.index = out.index.tz_convert("Asia/Kolkata").dt.tz_localize(None) if hasattr(out.index, "dt") else out.index.tz_convert("Asia/Kolkata").tz_localize(None)
    for col in cols:
        out[col] = pd.to_numeric(out[col], errors="coerce")
    out = out.dropna(subset=["Open", "High", "Low", "Close"])
    out = out[~out.index.duplicated(keep="last")].sort_index()
    return out


def _fetch_via_yfinance(symbol: str, interval: str = "5m", days_back: int = 60) -> pd.DataFrame:
    import yfinance as yf

    yf_sym = _to_yf_symbol(symbol)
    yf_interval = "15m" if interval in ("15m", "FIFTEEN_MINUTE") else "5m"
    # yfinance caps 5m/15m intraday history at ~60 days
    capped_days = min(max(1, days_back), 59)
    period = f"{capped_days}d"
    df = yf.download(
        tickers=yf_sym,
        period=period,
        interval=yf_interval,
        progress=False,
        auto_adjust=False,
    )
    return _normalize_yf_df(df)


def fetch_intraday_candles(
    symbol: str,
    interval: str = "5m",
    days_back: int = 60,
    smart_feed: Optional[SmartAPIFeed] = None,
    allow_yfinance_fallback: bool = True,
) -> pd.DataFrame:
    """Fetch normalized IST 5m/15m candles via SmartAPI with automatic yfinance fallback."""
    global _LAST_DATA_SOURCE

    feed = smart_feed if smart_feed is not None else SmartAPIFeed()
    if feed.has_credentials():
        try:
            df = feed.fetch_candles(symbol=symbol, interval=interval, days_back=days_back)
            if df is not None and not df.empty:
                _LAST_DATA_SOURCE = "SMARTAPI"
                return df
        except Exception:
            pass

    if allow_yfinance_fallback:
        try:
            df = _fetch_via_yfinance(symbol=symbol, interval=interval, days_back=days_back)
            if df is not None and not df.empty:
                _LAST_DATA_SOURCE = "YFINANCE"
                return df
        except Exception:
            pass

    _LAST_DATA_SOURCE = "NONE"
    return pd.DataFrame(columns=["Open", "High", "Low", "Close", "Volume"])
