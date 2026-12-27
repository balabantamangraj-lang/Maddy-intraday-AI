"""Unified intraday market data wrapper: SmartAPI -> yfinance -> Yahoo Chart JSON API.

Tracks both get_last_data_source() and get_last_error() so issues are never silent.
"""

from __future__ import annotations

import json
import os
import urllib.parse
import urllib.request
from datetime import time
from typing import Optional

import pandas as pd

from broker_feed import SmartAPIFeed

_LAST_DATA_SOURCE = "NONE"
_LAST_ERROR = ""
_YAHOO_UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
)


def get_last_data_source() -> str:
    """Return source used by last fetch: 'SMARTAPI', 'YFINANCE', 'YAHOO_API', or 'NONE'."""
    return _LAST_DATA_SOURCE


def get_last_error() -> str:
    """Return diagnostic error text from last failed fetch (empty when OK)."""
    return _LAST_ERROR


def _get_secret(key: str) -> str:
    val = os.getenv(key, "").strip()
    if val:
        return val
    try:
        import streamlit as st

        if key in st.secrets:
            return str(st.secrets[key]).strip()
    except Exception:
        pass
    return ""


def _build_default_smart_feed() -> SmartAPIFeed:
    return SmartAPIFeed(
        api_key=_get_secret("ANGEL_API_KEY"),
        client_id=_get_secret("ANGEL_CLIENT_ID"),
        pin=_get_secret("ANGEL_PIN"),
        totp_secret=_get_secret("ANGEL_TOTP_SECRET"),
    )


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
    if not {"Open", "High", "Low", "Close"}.issubset(set(cols)):
        return pd.DataFrame(columns=["Open", "High", "Low", "Close", "Volume"])
    out = out[cols].copy()
    if "Volume" not in out.columns:
        out["Volume"] = 0.0
    if getattr(out.index, "tz", None) is not None:
        out.index = out.index.tz_convert("Asia/Kolkata").tz_localize(None)
    for col in ("Open", "High", "Low", "Close", "Volume"):
        out[col] = pd.to_numeric(out[col], errors="coerce")
    out["Volume"] = out["Volume"].fillna(0.0)
    out = out.dropna(subset=["Open", "High", "Low", "Close"])
    out = out[~out.index.duplicated(keep="last")].sort_index()
    out = out[(out.index.time >= time(9, 15)) & (out.index.time <= time(15, 29))]
    return out


def _fetch_via_yfinance(symbol: str, interval: str = "5m", days_back: int = 60) -> pd.DataFrame:
    import yfinance as yf

    yf_sym = _to_yf_symbol(symbol)
    yf_interval = "15m" if interval in ("15m", "FIFTEEN_MINUTE") else "5m"
    capped_days = min(max(1, days_back), 59)
    df = yf.download(
        tickers=yf_sym,
        period=f"{capped_days}d",
        interval=yf_interval,
        progress=False,
        auto_adjust=False,
        threads=False,
    )
    return _normalize_yf_df(df)


def _fetch_via_yahoo_chart_api(symbol: str, interval: str = "5m", days_back: int = 60) -> pd.DataFrame:
    yf_sym = _to_yf_symbol(symbol)
    yf_interval = "15m" if interval in ("15m", "FIFTEEN_MINUTE") else "5m"
    capped_days = min(max(1, days_back), 59)
    rng = f"{capped_days}d"
    url = (
        f"https://query1.finance.yahoo.com/v8/finance/chart/"
        f"{urllib.parse.quote(yf_sym)}?range={rng}&interval={yf_interval}"
    )
    req = urllib.request.Request(url, headers={"User-Agent": _YAHOO_UA})
    with urllib.request.urlopen(req, timeout=15) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    results = (data.get("chart") or {}).get("result") or []
    if not results:
        return pd.DataFrame(columns=["Open", "High", "Low", "Close", "Volume"])
    res = results[0]
    timestamps = res.get("timestamp") or []
    if not timestamps:
        return pd.DataFrame(columns=["Open", "High", "Low", "Close", "Volume"])
    q = res["indicators"]["quote"][0]
    ts = pd.to_datetime(timestamps, unit="s", utc=True).tz_convert("Asia/Kolkata").tz_localize(None)
    df = pd.DataFrame(
        {
            "Open": q.get("open"),
            "High": q.get("high"),
            "Low": q.get("low"),
            "Close": q.get("close"),
            "Volume": q.get("volume"),
        },
        index=ts,
    )
    return _normalize_yf_df(df)


def fetch_intraday_candles(
    symbol: str,
    interval: str = "5m",
    days_back: int = 60,
    smart_feed: Optional[SmartAPIFeed] = None,
    allow_yfinance_fallback: bool = True,
) -> pd.DataFrame:
    """Fetch normalized IST 5m/15m candles with 3-tier fallback and error tracking."""
    global _LAST_DATA_SOURCE, _LAST_ERROR
    errors = []

    feed = smart_feed if smart_feed is not None else _build_default_smart_feed()
    if feed.has_credentials():
        try:
            df = feed.fetch_candles(symbol=symbol, interval=interval, days_back=days_back)
            if df is not None and not df.empty:
                _LAST_DATA_SOURCE = "SMARTAPI"
                _LAST_ERROR = ""
                return df
            errors.append("SmartAPI returned empty data")
        except Exception as exc:
            errors.append(f"SmartAPI: {exc}")

    if allow_yfinance_fallback:
        try:
            df = _fetch_via_yfinance(symbol=symbol, interval=interval, days_back=days_back)
            if df is not None and not df.empty:
                _LAST_DATA_SOURCE = "YFINANCE"
                _LAST_ERROR = ""
                return df
            errors.append("yfinance returned empty data")
        except Exception as exc:
            errors.append(f"yfinance: {exc}")

        try:
            df = _fetch_via_yahoo_chart_api(symbol=symbol, interval=interval, days_back=days_back)
            if df is not None and not df.empty:
                _LAST_DATA_SOURCE = "YAHOO_API"
                _LAST_ERROR = ""
                return df
            errors.append("Yahoo Chart API returned empty data")
        except Exception as exc:
            errors.append(f"Yahoo Chart API: {exc}")

    _LAST_DATA_SOURCE = "NONE"
    _LAST_ERROR = " | ".join(errors) if errors else "No data source available"
    return pd.DataFrame(columns=["Open", "High", "Low", "Close", "Volume"])
