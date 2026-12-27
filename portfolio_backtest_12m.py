"""True Multi-Stock Portfolio Backtest (12-month cache, Rs. 1,00,000 capital).

Compares the 3 proven intraday cash strategies separately AND combined under
a single shared Rs. 1,00,000 capital pool, max 2 trades/day total, max 1 open
per sector, -2.0% daily loss kill-switch, worst-case same-bar SL/TP, +1.0R BE
trail, 3:15 PM IST forced square-off, and exact Angel One MIS charges.py costs.
"""

from __future__ import annotations

import argparse
import json
from datetime import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from charges import calculate_intraday_charges
from risk import is_square_off_time
from universe import get_sector

CACHE_DIR = Path("data_cache")
DEFAULT_CAPITAL = 100000.0      # Rs. 1,00,000 capital
RISK_PCT_PER_TRADE = 0.01       # 1.0% risk (Rs. 1,000 per trade at 1L)
DAILY_LOSS_LIMIT_PCT = 0.02     # -2.0% daily kill-switch (-Rs. 2,000 at 1L)
MAX_PORTFOLIO_TRADES_DAY = 2
ENTRY_START = time(9, 30)
ENTRY_END = time(14, 15)


def load_cached_df(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, index_col=0, parse_dates=True)
    df = df.dropna(subset=["Open", "High", "Low", "Close"])
    df["Volume"] = pd.to_numeric(df["Volume"], errors="coerce").fillna(0.0)
    df = df[~df.index.duplicated(keep="last")].sort_index()
    return df[(df.index.time >= time(9, 15)) & (df.index.time <= time(15, 29))]


def add_indicators(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    dates = out.index.date
    typ = (out["High"] + out["Low"] + out["Close"]) / 3.0
    cum_pv = (typ * out["Volume"]).groupby(dates).cumsum()
    cum_v = out["Volume"].groupby(dates).cumsum()
    out["vwap"] = np.where(cum_v > 0, cum_pv / cum_v, out["Close"])
    out["ema9"] = out["Close"].ewm(span=9, adjust=False).mean()
    out["ema20"] = out["Close"].ewm(span=20, adjust=False).mean()
    out["vol_avg20"] = out["Volume"].rolling(20, min_periods=5).mean().shift(1)
    out["vol_ratio"] = np.where(out["vol_avg20"] > 0, out["Volume"] / out["vol_avg20"], 1.0)

    orb_mask = (out.index.time >= time(9, 15)) & (out.index.time < time(9, 30))
    out["orb_high"] = pd.Series(dates, index=out.index).map(
        out[orb_mask].groupby(out[orb_mask].index.date)["High"].max()
    )
    out["orb_low"] = pd.Series(dates, index=out.index).map(
        out[orb_mask].groupby(out[orb_mask].index.date)["Low"].min()
    )
    day_open = out.groupby(dates)["Open"].transform("first")
    prev_close = pd.Series(dates, index=out.index).map(out.groupby(dates)["Close"].last().shift(1))
    out["gap_pct"] = np.where(prev_close > 0, (day_open - prev_close) / prev_close * 100.0, 0.0)
    return out


def build_nifty_trend_map(nifty_df: pd.DataFrame) -> pd.Series:
    nd = nifty_df.copy()
    dates = nd.index.date
    nd["day_open"] = nd.groupby(dates)["Open"].transform("first")
    nd["ema9"] = nd["Close"].ewm(span=9, adjust=False).mean()
    nd["ema20"] = nd["Close"].ewm(span=20, adjust=False).mean()
    bull = (nd["Close"] > nd["day_open"]) & (nd["ema9"] > nd["ema20"])
    bear = (nd["Close"] < nd["day_open"]) & (nd["ema9"] < nd["ema20"])
    return pd.Series(np.where(bull, 1, np.where(bear, -1, 0)), index=nd.index)


def _load_universe_cache(cache_dir: Path, interval: str) -> tuple[Optional[pd.DataFrame], Dict[str, pd.DataFrame]]:
    nifty_path = cache_dir / f"NIFTY50_{interval}.csv.gz"
    nifty_df = load_cached_df(nifty_path) if nifty_path.exists() else None
    stocks: Dict[str, pd.DataFrame] = {}
    for p in sorted(cache_dir.glob(f"*_{interval}.csv.gz")):
        sym = p.name.replace(f"_{interval}.csv.gz", "").replace("_AND_", "&")
        if sym == "NIFTY50":
            continue
        df = load_cached_df(p)
        if len(df) >= 30:
            stocks[sym] = add_indicators(df)
    return nifty_df, stocks


def run_portfolio_backtest(
    mode: str,
    stock_dfs: Dict[str, pd.DataFrame],
    nifty_trend: Optional[pd.Series],
    capital: float = DEFAULT_CAPITAL,
    slippage_rate: float = 0.0005,
) -> Dict[str, object]:
    """Run shared-capital multi-stock backtest.

    mode: 'VOL_VWAP_SPIKE', 'EMA_PULLBACK', 'ORB_RETEST', or 'COMBINED_ALL_3'
    """
    all_ts = sorted({ts for df in stock_dfs.values() for ts in df.index})
    trades: List[Dict[str, object]] = []
    open_positions: Dict[str, Dict[str, object]] = {}
    last_bo: Dict[str, Dict[str, int]] = {s: {"L": -999, "S": -999} for s in stock_dfs}

    equity = capital
    day_start_equity = capital
    daily_pnl_net = 0.0
    current_day = None
    trades_today = 0

    for ts in all_ts:
        day = ts.date()
        if day != current_day:
            current_day = day
            day_start_equity = equity
            daily_pnl_net = 0.0
            trades_today = 0
            open_positions.clear()
            last_bo = {s: {"L": -999, "S": -999} for s in stock_dfs}

        # 1. Process exits first (worst-case SL before TP)
        for sym in list(open_positions.keys()):
            df = stock_dfs[sym]
            if ts not in df.index:
                continue
            row = df.loc[ts]
            pos = open_positions[sym]
            hi, lo, cl = float(row["High"]), float(row["Low"]), float(row["Close"])
            side = pos["side"]
            exit_p, reason = None, None
            if side == "LONG":
                if lo <= pos["active_sl"]:
                    exit_p, reason = pos["active_sl"], ("BE_SL" if pos["trailed"] else "SL")
                elif hi >= pos["tp"]:
                    exit_p, reason = pos["tp"], "TP"
            else:
                if hi >= pos["active_sl"]:
                    exit_p, reason = pos["active_sl"], ("BE_SL" if pos["trailed"] else "SL")
                elif lo <= pos["tp"]:
                    exit_p, reason = pos["tp"], "TP"

            if exit_p is None and is_square_off_time(ts.to_pydatetime()):
                exit_p, reason = cl, "SQ315"

            if exit_p is not None:
                chg = calculate_intraday_charges(
                    pos["entry"], exit_p, pos["qty"], side=side, slippage_rate=slippage_rate
                )
                daily_pnl_net += chg.net_pnl
                equity += chg.net_pnl
                trades.append({
                    "date": str(day), "sym": sym, "strategy": pos["strat"], "side": side,
                    "reason": reason, "gross": chg.gross_pnl, "cost": chg.total_cost, "net": chg.net_pnl,
                })
                del open_positions[sym]
                continue

            if not pos["trailed"]:
                r_dist = abs(pos["entry"] - pos["init_sl"])
                if side == "LONG" and hi >= pos["entry"] + r_dist:
                    pos["active_sl"] = pos["entry"] * 1.001
                    pos["trailed"] = True
                elif side == "SHORT" and lo <= pos["entry"] - r_dist:
                    pos["active_sl"] = pos["entry"] * 0.999
                    pos["trailed"] = True

        # Daily kill-switch (-2.0% of day starting equity)
        if daily_pnl_net <= -(day_start_equity * DAILY_LOSS_LIMIT_PCT):
            continue
        if trades_today >= MAX_PORTFOLIO_TRADES_DAY:
            continue
        t = ts.time()
        if not (ENTRY_START <= t <= ENTRY_END):
            continue

        nt_val = 0
        if nifty_trend is not None and not nifty_trend.empty and ts >= nifty_trend.index[0]:
            nt_val = int(nifty_trend.asof(ts))

        candidates = []
        for sym, df in stock_dfs.items():
            if ts not in df.index or sym in open_positions:
                continue
            i = df.index.get_loc(ts)
            if i < 20:
                continue
            row = df.iloc[i]
            prev = df.iloc[i - 1]
            if not (np.isfinite(row["orb_high"]) and np.isfinite(row["orb_low"]) and row["orb_high"] > row["orb_low"]):
                continue

            o, h, l, c = float(row["Open"]), float(row["High"]), float(row["Low"]), float(row["Close"])
            vwap, ema9, ema20 = float(row["vwap"]), float(row["ema9"]), float(row["ema20"])
            vr = float(row["vol_ratio"])
            orb_h, orb_l = float(row["orb_high"]), float(row["orb_low"])
            gap = float(row["gap_pct"])

            picked_side = None
            picked_strat = None
            sl_pct = 0.01

            # 1. Vol + VWAP Spike (highest priority in COMBINED mode)
            if mode in ("VOL_VWAP_SPIKE", "COMBINED_ALL_3") and vr >= 1.8:
                if nt_val == 1 and prev["Close"] <= prev["vwap"] and c > vwap and c > o:
                    picked_side, picked_strat, sl_pct = "LONG", "VOL_VWAP_SPIKE", 0.010
                elif nt_val == -1 and prev["Close"] >= prev["vwap"] and c < vwap and c < o:
                    picked_side, picked_strat, sl_pct = "SHORT", "VOL_VWAP_SPIKE", 0.010

            # 2. Trend EMA Pullback
            if picked_side is None and mode in ("EMA_PULLBACK", "COMBINED_ALL_3"):
                if nt_val == 1 and c > vwap and ema9 > ema20 and l <= ema9 and c > ema9 and c > o and vr >= 1.1:
                    picked_side, picked_strat, sl_pct = "LONG", "EMA_PULLBACK", 0.010
                elif nt_val == -1 and c < vwap and ema9 < ema20 and h >= ema9 and c < ema9 and c < o and vr >= 1.1:
                    picked_side, picked_strat, sl_pct = "SHORT", "EMA_PULLBACK", 0.010

            # 3. ORB + Retest
            if mode in ("ORB_RETEST", "COMBINED_ALL_3"):
                if picked_side is None and abs(gap) <= 2.0:
                    if nt_val == 1 and c > vwap and ema9 > ema20 and c > o and 1 <= (i - last_bo[sym]["L"]) <= 3 and l <= orb_h * 1.002 and c > orb_h:
                        picked_side, picked_strat = "LONG", "ORB_RETEST"
                        sl_pct = min(0.018, max(0.010, (c - l) / c + 0.001))
                    elif nt_val == -1 and c < vwap and ema9 < ema20 and c < o and 1 <= (i - last_bo[sym]["S"]) <= 3 and h >= orb_l * 0.998 and c < orb_l:
                        picked_side, picked_strat = "SHORT", "ORB_RETEST"
                        sl_pct = min(0.018, max(0.010, (h - c) / c + 0.001))
                if c > orb_h and vr >= 1.5:
                    last_bo[sym]["L"] = i
                if c < orb_l and vr >= 1.5:
                    last_bo[sym]["S"] = i

            if picked_side is not None:
                candidates.append((vr, sym, picked_side, picked_strat, c, sl_pct))

        # Rank by highest relative volume, enforce sector cap + max 2 trades/day
        candidates.sort(reverse=True, key=lambda x: x[0])
        for vr, sym, side, strat_name, entry_p, sl_pct in candidates:
            if trades_today >= MAX_PORTFOLIO_TRADES_DAY:
                break
            sec = get_sector(sym)
            if sec != "OTHER" and any(get_sector(s) == sec for s in open_positions):
                continue
            risk_per_share = entry_p * sl_pct
            qty = min(
                int(np.floor((equity * RISK_PCT_PER_TRADE) / risk_per_share)),
                int(np.floor(equity / entry_p)),
            )
            if qty <= 0:
                continue
            sl_p = entry_p * (1.0 - sl_pct) if side == "LONG" else entry_p * (1.0 + sl_pct)
            tp_p = entry_p + risk_per_share * 2.0 if side == "LONG" else entry_p - risk_per_share * 2.0
            open_positions[sym] = {
                "side": side, "strat": strat_name, "entry": entry_p,
                "init_sl": sl_p, "active_sl": sl_p, "tp": tp_p, "qty": qty, "trailed": False,
            }
            trades_today += 1

    if not trades:
        return {"mode": mode, "trades": 0, "wr_pct": 0.0, "gross": 0.0, "cost": 0.0, "net": 0.0, "pf": 0.0, "max_dd": 0.0, "end_capital": round(equity, 2)}

    tdf = pd.DataFrame(trades)
    n = len(tdf)
    wins = int((tdf["net"] > 0).sum())
    gp = float(tdf[tdf["net"] > 0]["net"].sum())
    gl = abs(float(tdf[tdf["net"] < 0]["net"].sum()))
    pf = (gp / gl) if gl > 0 else (99.0 if gp > 0 else 0.0)
    eq_curve = tdf["net"].cumsum()
    max_dd = float((eq_curve.cummax() - eq_curve).max())
    return {
        "mode": mode,
        "trades": n,
        "wr_pct": round(wins / n * 100.0, 1),
        "gross": round(float(tdf["gross"].sum()), 2),
        "cost": round(float(tdf["cost"].sum()), 2),
        "net": round(float(tdf["net"].sum()), 2),
        "roi_pct": round((equity - capital) / capital * 100.0, 2),
        "pf": round(pf, 2),
        "max_dd": round(max_dd, 2),
        "end_capital": round(equity, 2),
        "long_net": round(float(tdf[tdf["side"] == "LONG"]["net"].sum()), 2),
        "short_net": round(float(tdf[tdf["side"] == "SHORT"]["net"].sum()), 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="12-month multi-stock portfolio backtest (Rs. 1,00,000 capital).")
    parser.add_argument("--cache-dir", default="data_cache")
    parser.add_argument("--interval", default="15m", choices=["5m", "15m"])
    parser.add_argument("--capital", type=float, default=DEFAULT_CAPITAL)
    args = parser.parse_args()

    nifty_df, stock_dfs = _load_universe_cache(Path(args.cache_dir), args.interval)
    if not stock_dfs:
        raise RuntimeError(f"No cached data found in {args.cache_dir}/. Run build_history_cache.py first.")
    nifty_trend = build_nifty_trend_map(nifty_df) if nifty_df is not None else None
    print(f"Loaded {len(stock_dfs)} stocks | Capital: Rs. {args.capital:,.0f} | Interval: {args.interval}")

    modes = ["VOL_VWAP_SPIKE", "EMA_PULLBACK", "ORB_RETEST", "COMBINED_ALL_3"]
    for label, slip in (("0.05%/side (conservative)", 0.0005), ("0.02%/side (liquid limit)", 0.0002)):
        print(f"\n=== {label} ===")
        res = [run_portfolio_backtest(m, stock_dfs, nifty_trend, capital=args.capital, slippage_rate=slip) for m in modes]
        print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
