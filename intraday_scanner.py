"""ORB (9:15-9:30 AM IST) + Retest Intraday Strategy & Scoring Engine.

Supports both LONG (BUY) and SHORT (SELL) on liquid NSE cash equities.
Uses Nifty 50 spot Price vs Day Open + EMA 9/20 (no spot VWAP, since index has no volume).
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, time
from typing import Literal, Optional

import numpy as np
import pandas as pd

from charges import Side
from risk import ENTRY_END_TIME, ENTRY_START_TIME, get_symbol_sector

Trend = Literal["BULLISH", "BEARISH", "NEUTRAL"]


@dataclass(frozen=True)
class ScannerConfig:
    orb_start: time = time(9, 15)
    orb_end: time = time(9, 30)            # candles strictly before 09:30 form ORB (9:15, 9:20, 9:25)
    vol_lookback: int = 20
    vol_spike_mult: float = 1.5
    retest_tolerance_pct: float = 0.15     # +/-0.15% around ORB level
    retest_max_bars: int = 5               # retest must happen within 1..5 bars after breakout
    max_opening_gap_pct: float = 2.0       # skip extreme gap-up/down (>2%)
    min_sl_pct: float = 0.60               # enforced floor matching risk.py
    max_sl_pct: float = 1.50
    target_rr: float = 2.0
    sl_buffer_pct: float = 0.05            # slight wick buffer beyond retest candle low/high


@dataclass(frozen=True)
class IntradaySignal:
    symbol: str
    sector: str
    side: Side
    timestamp: datetime
    entry_price: float
    stop_loss: float
    target: float
    orb_high: float
    orb_low: float
    vwap: float
    ema9: float
    ema20: float
    breakout_vol_ratio: float
    nifty_trend: Trend
    gap_pct: float
    score: int
    reason: str


def add_intraday_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """Add session VWAP, EMA 9, EMA 20, and shifted 20-bar avg volume to 5m OHLCV df."""
    required = {"Open", "High", "Low", "Close", "Volume"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing OHLCV columns: {sorted(missing)}")

    out = df.copy().sort_index()
    typical = (out["High"] + out["Low"] + out["Close"]) / 3.0
    dates = out.index.date

    # Session VWAP resets daily
    cum_pv = (typical * out["Volume"]).groupby(dates).cumsum()
    cum_v = out["Volume"].groupby(dates).cumsum()
    out["vwap"] = np.where(cum_v > 0, cum_pv / cum_v, np.nan)

    out["ema9"] = out["Close"].ewm(span=9, adjust=False).mean()
    out["ema20"] = out["Close"].ewm(span=20, adjust=False).mean()
    out["vol_avg20"] = out["Volume"].rolling(20, min_periods=5).mean().shift(1)
    out["vol_ratio"] = np.where(
        out["vol_avg20"] > 0, out["Volume"] / out["vol_avg20"], np.nan
    )
    return out


def get_nifty_trend(nifty_df: Optional[pd.DataFrame], as_of: Optional[datetime] = None) -> Trend:
    """Determine Nifty 50 intraday trend via Price vs Day Open + EMA 9 vs EMA 20."""
    if nifty_df is None or nifty_df.empty:
        return "NEUTRAL"

    df = nifty_df.sort_index()
    if as_of is not None:
        df = df.loc[:as_of]
    if len(df) < 3:
        return "NEUTRAL"

    last_date = df.index[-1].date()
    day_df = df[df.index.date == last_date]
    if day_df.empty:
        return "NEUTRAL"

    day_open = float(day_df["Open"].iloc[0])
    close = df["Close"]
    ema9 = float(close.ewm(span=9, adjust=False).mean().iloc[-1])
    ema20 = float(close.ewm(span=20, adjust=False).mean().iloc[-1])
    last_close = float(close.iloc[-1])

    if last_close > day_open and ema9 > ema20:
        return "BULLISH"
    if last_close < day_open and ema9 < ema20:
        return "BEARISH"
    return "NEUTRAL"


def _compute_orb_levels(day_df: pd.DataFrame, cfg: ScannerConfig) -> Optional[tuple[float, float]]:
    orb_df = day_df[
        (day_df.index.time >= cfg.orb_start) & (day_df.index.time < cfg.orb_end)
    ]
    if orb_df.empty:
        return None
    orb_high = float(orb_df["High"].max())
    orb_low = float(orb_df["Low"].min())
    if not (np.isfinite(orb_high) and np.isfinite(orb_low)) or orb_high <= orb_low:
        return None
    return orb_high, orb_low


def _score_signal(
    vol_ratio: float,
    price_vs_vwap_pct: float,
    ema_gap_pct: float,
    nifty_aligned: bool,
) -> int:
    score = 50
    if nifty_aligned:
        score += 15
    score += int(min(15, max(0, (vol_ratio - 1.5) * 10)))
    score += int(min(10, max(0, abs(price_vs_vwap_pct) * 20)))
    score += int(min(10, max(0, abs(ema_gap_pct) * 30)))
    return min(100, max(0, score))


def scan_latest_orb_retest(
    symbol: str,
    stock_df: pd.DataFrame,
    nifty_df: Optional[pd.DataFrame] = None,
    cfg: ScannerConfig = ScannerConfig(),
) -> Optional[IntradaySignal]:
    """Scan the latest bar of stock_df for a confirmed ORB + Retest LONG or SHORT signal."""
    if stock_df is None or len(stock_df) < 10:
        return None

    df = add_intraday_indicators(stock_df)
    last_ts = df.index[-1]
    if not (ENTRY_START_TIME <= last_ts.time() <= ENTRY_END_TIME):
        return None

    last_date = last_ts.date()
    day_df = df[df.index.date == last_date]
    prev_df = df[df.index.date < last_date]
    if len(day_df) < 5:
        return None

    # Opening gap check (skip >2% gap days if previous close is available)
    gap_pct = 0.0
    if not prev_df.empty:
        prev_close = float(prev_df["Close"].iloc[-1])
        day_open = float(day_df["Open"].iloc[0])
        if prev_close > 0:
            gap_pct = ((day_open - prev_close) / prev_close) * 100.0
            if abs(gap_pct) > cfg.max_opening_gap_pct:
                return None

    orb = _compute_orb_levels(day_df, cfg)
    if orb is None:
        return None
    orb_high, orb_low = orb

    nifty_trend = get_nifty_trend(nifty_df, as_of=last_ts)
    last_row = day_df.iloc[-1]
    entry = float(last_row["Close"])
    vwap = float(last_row["vwap"])
    ema9 = float(last_row["ema9"])
    ema20 = float(last_row["ema20"])
    if not all(np.isfinite(x) and x > 0 for x in (entry, vwap, ema9, ema20)):
        return None

    # Post-ORB candles strictly before the current confirmation bar
    post_orb = day_df[day_df.index.time >= cfg.orb_end]
    if len(post_orb) < 2:
        return None
    lookback = post_orb.iloc[-(cfg.retest_max_bars + 1) : -1]
    tol_ratio = cfg.retest_tolerance_pct / 100.0

    # Check LONG ORB + Retest
    if nifty_trend == "BULLISH" and entry > vwap and ema9 > ema20 and entry > float(last_row["Open"]):
        for _, bar in lookback.iterrows():
            vol_r = float(bar["vol_ratio"]) if np.isfinite(bar["vol_ratio"]) else 0.0
            if float(bar["Close"]) > orb_high and vol_r >= cfg.vol_spike_mult:
                # Current bar retests orb_high within +/- tolerance and closes bullish above orb_high
                retested = float(last_row["Low"]) <= orb_high * (1.0 + tol_ratio)
                held = float(last_row["Close"]) > orb_high
                if retested and held:
                    raw_sl = float(last_row["Low"]) * (1.0 - cfg.sl_buffer_pct / 100.0)
                    floor_sl = entry * (1.0 - cfg.min_sl_pct / 100.0)
                    sl = min(raw_sl, floor_sl)
                    sl_pct = ((entry - sl) / entry) * 100.0
                    if sl_pct > cfg.max_sl_pct:
                        return None
                    target = entry + (entry - sl) * cfg.target_rr
                    score = _score_signal(
                        vol_ratio=vol_r,
                        price_vs_vwap_pct=((entry - vwap) / vwap) * 100.0,
                        ema_gap_pct=((ema9 - ema20) / ema20) * 100.0,
                        nifty_aligned=True,
                    )
                    return IntradaySignal(
                        symbol=symbol,
                        sector=get_symbol_sector(symbol),
                        side="LONG",
                        timestamp=last_ts.to_pydatetime(),
                        entry_price=round(entry, 2),
                        stop_loss=round(sl, 2),
                        target=round(target, 2),
                        orb_high=round(orb_high, 2),
                        orb_low=round(orb_low, 2),
                        vwap=round(vwap, 2),
                        ema9=round(ema9, 2),
                        ema20=round(ema20, 2),
                        breakout_vol_ratio=round(vol_r, 2),
                        nifty_trend=nifty_trend,
                        gap_pct=round(gap_pct, 2),
                        score=score,
                        reason=f"ORB High breakout ({vol_r:.1f}x vol) + bullish retest + VWAP/EMA9>20 + Nifty BULLISH",
                    )

    # Check SHORT ORB + Retest
    if nifty_trend == "BEARISH" and entry < vwap and ema9 < ema20 and entry < float(last_row["Open"]):
        for _, bar in lookback.iterrows():
            vol_r = float(bar["vol_ratio"]) if np.isfinite(bar["vol_ratio"]) else 0.0
            if float(bar["Close"]) < orb_low and vol_r >= cfg.vol_spike_mult:
                # Current bar retests orb_low within +/- tolerance and closes bearish below orb_low
                retested = float(last_row["High"]) >= orb_low * (1.0 - tol_ratio)
                held = float(last_row["Close"]) < orb_low
                if retested and held:
                    raw_sl = float(last_row["High"]) * (1.0 + cfg.sl_buffer_pct / 100.0)
                    floor_sl = entry * (1.0 + cfg.min_sl_pct / 100.0)
                    sl = max(raw_sl, floor_sl)
                    sl_pct = ((sl - entry) / entry) * 100.0
                    if sl_pct > cfg.max_sl_pct:
                        return None
                    target = entry - (sl - entry) * cfg.target_rr
                    score = _score_signal(
                        vol_ratio=vol_r,
                        price_vs_vwap_pct=((entry - vwap) / vwap) * 100.0,
                        ema_gap_pct=((ema9 - ema20) / ema20) * 100.0,
                        nifty_aligned=True,
                    )
                    return IntradaySignal(
                        symbol=symbol,
                        sector=get_symbol_sector(symbol),
                        side="SHORT",
                        timestamp=last_ts.to_pydatetime(),
                        entry_price=round(entry, 2),
                        stop_loss=round(sl, 2),
                        target=round(target, 2),
                        orb_high=round(orb_high, 2),
                        orb_low=round(orb_low, 2),
                        vwap=round(vwap, 2),
                        ema9=round(ema9, 2),
                        ema20=round(ema20, 2),
                        breakout_vol_ratio=round(vol_r, 2),
                        nifty_trend=nifty_trend,
                        gap_pct=round(gap_pct, 2),
                        score=score,
                        reason=f"ORB Low breakdown ({vol_r:.1f}x vol) + bearish retest + VWAP/EMA9<20 + Nifty BEARISH",
                    )

    return None


# =====================================================================
# Verified 12m x 51-Stock Paper-Only Winner: GAP & GO (RVOL Top 2)
# Rules: 1.5%-4.0% gap vs prev close, 09:15-09:30 bar closes in gap dir,
#        Nifty 50 spot trend aligned, ranked strictly by RVOL,
#        Top 2 stocks from DIFFERENT sectors, SL 2.0%, Target 1:1.5 (3.0%).
# =====================================================================
def scan_gap_and_go_rvol_top2(
    symbol_dfs: dict[str, pd.DataFrame],
    nifty_df: Optional[pd.DataFrame],
    sector_map: Optional[dict[str, str]] = None,
    min_gap_pct: float = 1.5,
    max_gap_pct: float = 4.0,
    sl_pct: float = 2.0,
    target_rr: float = 1.5,
    max_picks: int = 2,
) -> list[IntradaySignal]:
    """Return up to max_picks Gap & Go signals from distinct sectors, ranked by 09:15 RVOL."""
    if not symbol_dfs:
        return []

    nifty_dir = 0
    if nifty_df is not None and not nifty_df.empty:
        nd = nifty_df.copy()
        nd["dt"] = pd.to_datetime(nd.index if isinstance(nd.index, pd.DatetimeIndex) else nd["timestamp"])
        nd = nd.sort_values("dt")
        nd["date"] = nd["dt"].dt.date
        latest_date = nd["date"].iloc[-1]
        today_n = nd[nd["date"] == latest_date]
        if not today_n.empty:
            nd["ema9"] = nd["Close"].ewm(span=9, adjust=False).mean()
            nd["ema20"] = nd["Close"].ewm(span=20, adjust=False).mean()
            t0 = nd[nd["date"] == latest_date].iloc[0]
            day_open = float(t0["Open"])
            if float(t0["Close"]) > day_open and float(t0["ema9"]) > float(t0["ema20"]):
                nifty_dir = 1
            elif float(t0["Close"]) < day_open and float(t0["ema9"]) < float(t0["ema20"]):
                nifty_dir = -1

    candidates: list[IntradaySignal] = []
    for sym, raw_df in symbol_dfs.items():
        if raw_df is None or len(raw_df) < 25:
            continue
        df = raw_df.copy()
        df["dt"] = pd.to_datetime(df.index if isinstance(df.index, pd.DatetimeIndex) else df["timestamp"])
        df = df.sort_values("dt").reset_index(drop=True)
        df["date"] = df["dt"].dt.date
        df["hm"] = df["dt"].dt.strftime("%H:%M")
        df["vol_med20"] = df["Volume"].rolling(20, min_periods=5).median().shift(1)
        df["rvol"] = df["Volume"] / df["vol_med20"].replace(0, float("nan"))

        daily_close = df.groupby("date")["Close"].last().shift(1)
        latest_date = df["date"].iloc[-1]
        prev_close = daily_close.get(latest_date)
        if prev_close is None or pd.isna(prev_close) or float(prev_close) <= 0:
            continue

        today_df = df[df["date"] == latest_date]
        if today_df.empty:
            continue
        r0 = today_df.iloc[0]
        if r0["hm"] != "09:15":
            continue

        open_px = float(r0["Open"])
        close_px = float(r0["Close"])
        gap_pct = ((open_px - float(prev_close)) / float(prev_close)) * 100.0
        if not (min_gap_pct <= abs(gap_pct) <= max_gap_pct):
            continue

        side = None
        if gap_pct > 0 and close_px > open_px and nifty_dir >= 0:
            side = "LONG"
        elif gap_pct < 0 and close_px < open_px and nifty_dir <= 0:
            side = "SHORT"
        if side is None:
            continue

        rvol = float(r0["rvol"]) if pd.notna(r0["rvol"]) else 1.0
        sl_dist = close_px * (sl_pct / 100.0)
        sl = close_px - sl_dist if side == "LONG" else close_px + sl_dist
        tp = close_px + (sl_dist * target_rr) if side == "LONG" else close_px - (sl_dist * target_rr)
        sector = (sector_map or {}).get(sym, get_symbol_sector(sym))
        nt_label = "BULLISH" if nifty_dir > 0 else ("BEARISH" if nifty_dir < 0 else "NEUTRAL")

        candidates.append(
            IntradaySignal(
                symbol=sym,
                sector=sector,
                side=side,
                timestamp=r0["dt"].to_pydatetime(),
                entry_price=round(close_px, 2),
                stop_loss=round(sl, 2),
                target=round(tp, 2),
                orb_high=round(float(r0["High"]), 2),
                orb_low=round(float(r0["Low"]), 2),
                vwap=round(close_px, 2),
                ema9=round(close_px, 2),
                ema20=round(close_px, 2),
                breakout_vol_ratio=round(rvol, 2),
                nifty_trend=nt_label,
                gap_pct=round(gap_pct, 2),
                score=round(min(100.0, rvol * 10.0), 1),
                reason=f"Gap & Go ({gap_pct:+.2f}%) + 09:15 confirm + RVOL {rvol:.2f}x + Nifty {nt_label}",
            )
        )

    candidates.sort(key=lambda s: s.breakout_vol_ratio, reverse=True)
    picked: list[IntradaySignal] = []
    used_sectors: set[str] = set()
    for sig in candidates:
        if sig.sector in used_sectors:
            continue
        picked.append(sig)
        used_sectors.add(sig.sector)
        if len(picked) >= max_picks:
            break
    return picked
