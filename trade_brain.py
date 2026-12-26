"""Read-only Intraday Trade Brain observer.

Provides:
- Open trade health: STRONG / WATCH / RISKY
- SL post-mortem ('Kyun Gaya SL?')
- Sample-Size Guard (requires 20-30 closed trades before performance claims)
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, time
from typing import Dict, List, Optional

import pandas as pd

MIN_SAMPLE_SIZE = 20
STRONG_SAMPLE_SIZE = 30


@dataclass(frozen=True)
class OpenHealth:
    symbol: str
    side: str
    status: str         # STRONG, WATCH, RISKY
    unrealized_r: float
    reason: str


def evaluate_open_health(
    symbol: str,
    side: str,
    entry_price: float,
    initial_sl: float,
    active_sl: float,
    target: float,
    ltp: float,
    now_ist: Optional[datetime] = None,
    vwap: Optional[float] = None,
) -> OpenHealth:
    """Read-only health check on an active intraday paper trade."""
    ts = now_ist or datetime.now()
    risk = abs(entry_price - initial_sl)
    if risk <= 0:
        return OpenHealth(symbol, side, "WATCH", 0.0, "SL distance invalid")

    if side.upper() == "LONG":
        ur = (ltp - entry_price) / risk
        vwap_bad = vwap is not None and ltp < vwap
    else:
        ur = (entry_price - ltp) / risk
        vwap_bad = vwap is not None and ltp > vwap

    near_close = ts.time() >= time(14, 55)

    if ur <= -0.5 or (vwap_bad and ur < 0.0):
        reason = "Drawdown > 0.5R ya VWAP ke against momentum"
        status = "RISKY"
    elif ur >= 0.8 and not vwap_bad:
        reason = "Strong momentum (+0.8R+), BE trail active/near"
        status = "STRONG"
    elif near_close and ur < 0.5:
        reason = "3:15 PM square-off nazdeek hai, move slow hai"
        status = "WATCH"
    else:
        reason = "Range ke andar normal consolidation"
        status = "WATCH"

    return OpenHealth(
        symbol=symbol,
        side=side.upper(),
        status=status,
        unrealized_r=round(ur, 2),
        reason=reason,
    )


def diagnose_sl_postmortem(trade_row: Dict[str, object]) -> List[str]:
    """Explain likely reasons why an intraday paper trade hit Stop-Loss."""
    reasons: List[str] = []
    entry = float(trade_row.get("entry_price") or 0.0)
    sl = float(trade_row.get("initial_sl") or 0.0)
    cost = float(trade_row.get("total_cost") or 0.0)
    qty = int(trade_row.get("qty") or 1)
    gross = float(trade_row.get("gross_pnl") or 0.0)
    exit_reason = str(trade_row.get("exit_reason") or "")
    entry_time_str = str(trade_row.get("entry_time") or "")

    if exit_reason == "BE_SL":
        return ["Break-even trail hit: trade +1.0R gaya tha par reverse hokar entry par band hua."]

    if entry > 0 and sl > 0:
        sl_pct = abs(entry - sl) / entry * 100.0
        if sl_pct < 0.70:
            reasons.append(f"Tight SL ({sl_pct:.2f}%): normal 5m intraday noise ya spread se hit ho sakta hai.")
    if cost > 0 and abs(gross) > 0 and (cost / (abs(gross) + cost)) > 0.25:
        reasons.append("MIS brokerage/taxes/slippage drag zyada tha (total loss ka >25% cost mein gaya).")
    if len(entry_time_str) >= 16:
        hhmm = entry_time_str[11:16]
        if hhmm >= "13:45":
            reasons.append("Late-session entry: 2:30 PM ke kareeb follow-through aksar kam hota hai.")
        elif hhmm <= "09:40":
            reasons.append("Early opening volatility: initial breakout retest choppy raha.")

    if not reasons:
        reasons.append("Normal setup failure (fake breakout / Nifty intraday reversal). Risk rule ne loss cap kiya.")
    return reasons


def sample_size_summary(journal_df: pd.DataFrame) -> Dict[str, object]:
    """Return read-only sample-size guard status and Long vs Short split."""
    if journal_df is None or journal_df.empty:
        return {
            "closed_trades": 0,
            "ready_for_review": False,
            "badge": f"COLLECTING (0/{MIN_SAMPLE_SIZE})",
            "message": f"Kam se kam {MIN_SAMPLE_SIZE}–{STRONG_SAMPLE_SIZE} paper trades ke bina strategy par decision mat lein.",
            "long_net": 0.0,
            "short_net": 0.0,
            "total_net": 0.0,
            "win_rate": 0.0,
        }

    closed = journal_df[journal_df["status"].astype(str).str.upper() == "CLOSED"].copy()
    n = len(closed)
    if n == 0:
        return {
            "closed_trades": 0,
            "ready_for_review": False,
            "badge": f"COLLECTING (0/{MIN_SAMPLE_SIZE})",
            "message": f"Abhi 0 closed paper trades hain. Target: {MIN_SAMPLE_SIZE}–{STRONG_SAMPLE_SIZE} trades.",
            "long_net": 0.0,
            "short_net": 0.0,
            "total_net": 0.0,
            "win_rate": 0.0,
        }

    closed["net_pnl"] = pd.to_numeric(closed["net_pnl"], errors="coerce").fillna(0.0)
    wins = int((closed["net_pnl"] > 0).sum())
    long_net = float(closed[closed["side"].astype(str).str.upper() == "LONG"]["net_pnl"].sum())
    short_net = float(closed[closed["side"].astype(str).str.upper() == "SHORT"]["net_pnl"].sum())
    total_net = float(closed["net_pnl"].sum())

    if n < MIN_SAMPLE_SIZE:
        badge = f"COLLECTING ({n}/{MIN_SAMPLE_SIZE})"
        msg = f"Sample chhota hai ({n} trades). {MIN_SAMPLE_SIZE}–{STRONG_SAMPLE_SIZE} trades poore hone dein."
        ready = False
    elif n < STRONG_SAMPLE_SIZE:
        badge = f"EARLY_CHECK ({n}/{STRONG_SAMPLE_SIZE})"
        msg = "Initial review ready hai, par real money se pehle 30+ paper trades aur 6–12m backtest check karein."
        ready = True
    else:
        badge = f"REVIEW_READY ({n})"
        msg = "Sample-size guard pass ho gaya hai—net-of-MIS-cost expectancy check karein."
        ready = True

    return {
        "closed_trades": n,
        "ready_for_review": ready,
        "badge": badge,
        "message": msg,
        "long_net": round(long_net, 2),
        "short_net": round(short_net, 2),
        "total_net": round(total_net, 2),
        "win_rate": round((wins / n) * 100.0, 1),
    }
