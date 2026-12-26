"""Read-only Angel One SmartAPI data feed (5m/15m candles + optional WebSocket LTP).

Hard safety locks:
- READ_ONLY = True (zero order placement, modification, or cancellation endpoints).
- Built-in TOTP login via pyotp.
- 12-hour local cache for Angel One Scrip Master (dynamic NSE -EQ token lookup).
- Strict 3 req/sec historical rate limiter + exponential backoff retry.
"""

from __future__ import annotations

import json
import os
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import pandas as pd

READ_ONLY = True
SCRIP_MASTER_URL = (
    "https://margincalculator.angelone.in/OpenAPI_File/files/OpenAPIScripMaster.json"
)
DEFAULT_CACHE_PATH = Path(".cache/angel_scrip_master.json")
SCRIP_CACHE_TTL_SECONDS = 12 * 3600  # 12 hours
NIFTY_50_TOKEN = "99926000"
NIFTY_50_EXCHANGE = "NSE"

INTERVAL_MAP = {
    "5m": "FIVE_MINUTE",
    "15m": "FIFTEEN_MINUTE",
    "FIVE_MINUTE": "FIVE_MINUTE",
    "FIFTEEN_MINUTE": "FIFTEEN_MINUTE",
}

# SmartAPI safe max days per single historical request by timeframe
MAX_DAYS_PER_CHUNK = {
    "FIVE_MINUTE": 90,
    "FIFTEEN_MINUTE": 150,
}


class RateLimiter:
    """Thread-safe-ish simple monotonic spacing limiter (default 3 req/sec)."""

    def __init__(self, max_per_sec: float = 3.0) -> None:
        if max_per_sec <= 0:
            raise ValueError("max_per_sec must be > 0")
        self.min_interval = 1.0 / max_per_sec
        self._last_call = 0.0

    def wait(self) -> None:
        now = time.monotonic()
        elapsed = now - self._last_call
        if elapsed < self.min_interval:
            time.sleep(self.min_interval - elapsed)
        self._last_call = time.monotonic()


def _retry_with_backoff(
    fn: Callable[[], Any],
    attempts: int = 3,
    base_delay: float = 0.8,
) -> Any:
    last_err: Optional[Exception] = None
    for attempt in range(attempts):
        try:
            return fn()
        except Exception as exc:  # pragma: no cover - defensive runtime retry
            last_err = exc
            if attempt < attempts - 1:
                time.sleep(base_delay * (2 ** attempt))
    if last_err is not None:
        raise last_err
    raise RuntimeError("Retry failed without exception")


def load_scrip_master(
    cache_path: Path = DEFAULT_CACHE_PATH,
    ttl_seconds: int = SCRIP_CACHE_TTL_SECONDS,
    force_refresh: bool = False,
) -> Dict[str, str]:
    """Load NSE cash equity (-EQ) symbol -> token map with 12h disk cache."""
    if not force_refresh and cache_path.exists():
        age = time.time() - cache_path.stat().st_mtime
        if age < ttl_seconds:
            with cache_path.open("r", encoding="utf-8") as fh:
                return json.load(fh)

    import urllib.request

    req = urllib.request.Request(
        SCRIP_MASTER_URL,
        headers={"User-Agent": "Mozilla/5.0 (compatible; MaddyIntradayAI/1.0)"},
    )
    with urllib.request.urlopen(req, timeout=20) as resp:
        raw = json.loads(resp.read().decode("utf-8"))

    token_map: Dict[str, str] = {}
    for row in raw:
        if row.get("exch_seg") == "NSE" and str(row.get("symbol", "")).endswith("-EQ"):
            base_sym = str(row["symbol"]).replace("-EQ", "").upper()
            token = str(row.get("token", "")).strip()
            if base_sym and token:
                token_map[base_sym] = token

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with cache_path.open("w", encoding="utf-8") as fh:
        json.dump(token_map, fh)
    return token_map


def _normalize_smartapi_candles(rows: List[List[Any]]) -> pd.DataFrame:
    if not rows:
        return pd.DataFrame(columns=["Open", "High", "Low", "Close", "Volume"])
    df = pd.DataFrame(rows, columns=["timestamp", "Open", "High", "Low", "Close", "Volume"])
    ts = pd.to_datetime(df["timestamp"], errors="coerce")
    if ts.dt.tz is not None:
        ts = ts.dt.tz_convert("Asia/Kolkata").dt.tz_localize(None)
    df.index = ts
    df = df.drop(columns=["timestamp"])
    for col in ("Open", "High", "Low", "Close", "Volume"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["Open", "High", "Low", "Close"])
    df = df[~df.index.duplicated(keep="last")].sort_index()
    return df


class SmartAPIFeed:
    """Strictly read-only Angel One SmartAPI wrapper (zero order methods)."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        client_id: Optional[str] = None,
        pin: Optional[str] = None,
        totp_secret: Optional[str] = None,
        max_req_per_sec: float = 3.0,
        smart_client: Any = None,
        token_map: Optional[Dict[str, str]] = None,
    ) -> None:
        self.api_key = api_key or os.getenv("ANGEL_API_KEY", "")
        self.client_id = client_id or os.getenv("ANGEL_CLIENT_ID", "")
        self.pin = pin or os.getenv("ANGEL_PIN", "")
        self.totp_secret = totp_secret or os.getenv("ANGEL_TOTP_SECRET", "")
        self.rate_limiter = RateLimiter(max_per_sec=max_req_per_sec)
        self._client = smart_client
        self._auth_token: Optional[str] = None
        self._feed_token: Optional[str] = None
        self._token_map = token_map

    def has_credentials(self) -> bool:
        return bool(self._client is not None) or all(
            [self.api_key, self.client_id, self.pin, self.totp_secret]
        )

    def login(self) -> bool:
        if self._client is not None:
            return True
        if not self.has_credentials():
            raise RuntimeError("Angel One SmartAPI credentials not configured")

        import pyotp
        from SmartApi import SmartConnect

        totp = pyotp.TOTP(self.totp_secret).now()
        client = SmartConnect(api_key=self.api_key)
        session = client.generateSession(self.client_id, self.pin, totp)
        if not session or not session.get("status"):
            raise RuntimeError(f"SmartAPI login failed: {session}")

        self._client = client
        self._auth_token = session["data"].get("jwtToken")
        self._feed_token = client.getfeedToken()
        return True

    def resolve_token(self, symbol: str) -> str:
        clean = symbol.upper().replace(".NS", "").replace("-EQ", "").strip()
        if clean in ("NIFTY", "NIFTY50", "^NSEI"):
            return NIFTY_50_TOKEN
        if self._token_map is None:
            self._token_map = load_scrip_master()
        token = self._token_map.get(clean)
        if not token:
            raise KeyError(f"Symbol token not found in Scrip Master: {clean}")
        return token

    def fetch_candles(
        self,
        symbol: str,
        interval: str = "5m",
        days_back: int = 60,
        end_dt: Optional[datetime] = None,
    ) -> pd.DataFrame:
        """Fetch historical 5m/15m candles in rate-limited chunks (read-only)."""
        smart_interval = INTERVAL_MAP.get(interval)
        if not smart_interval:
            raise ValueError(f"Unsupported interval: {interval}")
        if not self.has_credentials():
            raise RuntimeError("SmartAPI credentials missing")
        if self._client is None:
            self.login()

        token = self.resolve_token(symbol)
        end_dt = end_dt or datetime.now()
        start_dt = end_dt - timedelta(days=max(1, days_back))
        chunk_days = MAX_DAYS_PER_CHUNK[smart_interval]

        frames: List[pd.DataFrame] = []
        cursor = start_dt
        while cursor < end_dt:
            chunk_end = min(cursor + timedelta(days=chunk_days), end_dt)
            params = {
                "exchange": NIFTY_50_EXCHANGE,
                "symboltoken": token,
                "interval": smart_interval,
                "fromdate": cursor.strftime("%Y-%m-%d 09:15"),
                "todate": chunk_end.strftime("%Y-%m-%d 15:30"),
            }

            def _call() -> Any:
                self.rate_limiter.wait()
                return self._client.getCandleData(params)

            resp = _retry_with_backoff(_call, attempts=3, base_delay=0.8)
            rows = (resp or {}).get("data") or []
            if rows:
                frames.append(_normalize_smartapi_candles(rows))
            cursor = chunk_end + timedelta(minutes=1)

        if not frames:
            return pd.DataFrame(columns=["Open", "High", "Low", "Close", "Volume"])

        out = pd.concat(frames)
        out = out[~out.index.duplicated(keep="last")].sort_index()
        return out

    def start_ltp_websocket(
        self,
        symbols: List[str],
        on_tick: Callable[[str, float], None],
    ) -> Any:
        """Optional SmartWebSocketV2 LTP hook for live mobile/Termux monitoring."""
        if not self.has_credentials():
            raise RuntimeError("SmartAPI credentials missing for WebSocket")
        if self._client is None:
            self.login()

        from SmartApi.smartWebSocketV2 import SmartWebSocketV2

        token_to_symbol = {self.resolve_token(s): s.upper().replace(".NS", "") for s in symbols}
        token_list = [{"exchangeType": 1, "tokens": list(token_to_symbol.keys())}]

        sws = SmartWebSocketV2(
            self._auth_token, self.api_key, self.client_id, self._feed_token
        )

        def _on_data(_ws: Any, msg: Dict[str, Any]) -> None:
            tok = str(msg.get("token", ""))
            raw_ltp = msg.get("last_traded_price")
            if tok in token_to_symbol and raw_ltp is not None:
                on_tick(token_to_symbol[tok], float(raw_ltp) / 100.0)

        def _on_open(_ws: Any) -> None:
            sws.subscribe("maddy_intraday", 1, token_list)

        sws.on_open = _on_open
        sws.on_data = _on_data
        sws.connect()
        return sws
