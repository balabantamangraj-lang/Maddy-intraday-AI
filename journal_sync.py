"""Separate GitHub Cloud CSV sync for Maddy Intraday AI (zero overlap with Swing).

Stores:
- intraday_journal.csv
- activity_log.csv

Includes local disk fallback when GITHUB_TOKEN / GITHUB_REPO are not configured,
plus Auto SL/TP checks, +1.0R Break-Even trail, and 3:15 PM IST hard auto-close.
"""

from __future__ import annotations

import base64
import io
import json
import os
import urllib.request
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd

from charges import Side, calculate_intraday_charges
from risk import compute_breakeven_sl, is_square_off_time

JOURNAL_FILENAME = "intraday_journal.csv"
ACTIVITY_FILENAME = "activity_log.csv"

JOURNAL_COLUMNS = [
    "trade_id",
    "symbol",
    "sector",
    "side",
    "status",           # OPEN, CLOSED
    "entry_time",
    "exit_time",
    "entry_price",
    "exit_price",
    "initial_sl",
    "active_sl",
    "target",
    "qty",
    "is_trailed",
    "exit_reason",      # SL, BE_SL, TP, SQUARE_OFF_315, MANUAL
    "gross_pnl",
    "total_cost",
    "net_pnl",
    "notes",
]

ACTIVITY_COLUMNS = ["timestamp", "event", "symbol", "details"]


def _github_config() -> Tuple[str, str, str]:
    token = os.getenv("GITHUB_TOKEN", "").strip()
    repo = os.getenv("INTRADAY_GITHUB_REPO", "").strip()
    branch = os.getenv("INTRADAY_GITHUB_BRANCH", "main").strip() or "main"
    return token, repo, branch


def _gh_get_csv(path: str, columns: List[str]) -> Tuple[pd.DataFrame, Optional[str]]:
    token, repo, branch = _github_config()
    if not (token and repo):
        local = Path(path)
        if local.exists():
            return pd.read_csv(local), None
        return pd.DataFrame(columns=columns), None

    url = f"https://api.github.com/repos/{repo}/contents/{path}?ref={branch}"
    req = urllib.request.Request(
        url,
        headers={
            "Authorization": f"Bearer {token}",
            "Accept": "application/vnd.github+json",
            "User-Agent": "MaddyIntradayAI/1.0",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        sha = payload.get("sha")
        raw = base64.b64decode(payload["content"]).decode("utf-8")
        return pd.read_csv(io.StringIO(raw)), sha
    except urllib.error.HTTPError as exc:
        if exc.code == 404:
            return pd.DataFrame(columns=columns), None
        raise


def _gh_put_csv(path: str, df: pd.DataFrame, message: str, sha: Optional[str] = None) -> bool:
    csv_text = df.to_csv(index=False)
    token, repo, branch = _github_config()
    if not (token and repo):
        Path(path).write_text(csv_text, encoding="utf-8")
        return True

    url = f"https://api.github.com/repos/{repo}/contents/{path}"
    body: Dict[str, object] = {
        "message": message,
        "content": base64.b64encode(csv_text.encode("utf-8")).decode("ascii"),
        "branch": branch,
    }
    if sha:
        body["sha"] = sha

    req = urllib.request.Request(
        url,
        data=json.dumps(body).encode("utf-8"),
        method="PUT",
        headers={
            "Authorization": f"Bearer {token}",
            "Accept": "application/vnd.github+json",
            "Content-Type": "application/json",
            "User-Agent": "MaddyIntradayAI/1.0",
        },
    )
    with urllib.request.urlopen(req, timeout=15):
        return True


def load_journal() -> pd.DataFrame:
    df, _ = _gh_get_csv(JOURNAL_FILENAME, JOURNAL_COLUMNS)
    for col in JOURNAL_COLUMNS:
        if col not in df.columns:
            df[col] = None
    return df[JOURNAL_COLUMNS]


def save_journal(df: pd.DataFrame, message: str = "Update intraday_journal.csv") -> bool:
    _, sha = _gh_get_csv(JOURNAL_FILENAME, JOURNAL_COLUMNS)
    return _gh_put_csv(JOURNAL_FILENAME, df, message=message, sha=sha)


def log_activity(event: str, symbol: str, details: str, now_ist: Optional[datetime] = None) -> None:
    ts = (now_ist or datetime.now()).strftime("%Y-%m-%d %H:%M:%S")
    df, sha = _gh_get_csv(ACTIVITY_FILENAME, ACTIVITY_COLUMNS)
    new_row = pd.DataFrame([{"timestamp": ts, "event": event, "symbol": symbol, "details": details}])
    out = pd.concat([df, new_row], ignore_index=True)
    _gh_put_csv(ACTIVITY_FILENAME, out, message=f"Log {event} {symbol}", sha=sha)


def open_paper_trade(
    symbol: str,
    sector: str,
    side: Side,
    entry_price: float,
    stop_loss: float,
    target: float,
    qty: int,
    now_ist: Optional[datetime] = None,
    notes: str = "",
) -> str:
    ts = now_ist or datetime.now()
    trade_id = f"INT-{ts.strftime('%Y%m%d-%H%M%S')}-{symbol.upper()}"
    df = load_journal()
    row = {
        "trade_id": trade_id,
        "symbol": symbol.upper(),
        "sector": sector,
        "side": side,
        "status": "OPEN",
        "entry_time": ts.strftime("%Y-%m-%d %H:%M:%S"),
        "exit_time": "",
        "entry_price": round(float(entry_price), 2),
        "exit_price": None,
        "initial_sl": round(float(stop_loss), 2),
        "active_sl": round(float(stop_loss), 2),
        "target": round(float(target), 2),
        "qty": int(qty),
        "is_trailed": False,
        "exit_reason": "",
        "gross_pnl": 0.0,
        "total_cost": 0.0,
        "net_pnl": 0.0,
        "notes": notes,
    }
    out = pd.concat([df, pd.DataFrame([row])], ignore_index=True)
    save_journal(out, message=f"Open paper {side} {symbol}")
    log_activity("OPEN", symbol.upper(), f"{side} qty={qty} @ {entry_price:.2f} SL={stop_loss:.2f} TP={target:.2f}", ts)
    return trade_id


def monitor_and_auto_close_open_trades(
    live_prices: Dict[str, float],
    now_ist: Optional[datetime] = None,
) -> List[Dict[str, object]]:
    """Apply Auto SL/TP, +1.0R Break-Even trail, and 3:15 PM IST hard square-off."""
    ts = now_ist or datetime.now()
    df = load_journal()
    if df.empty:
        return []

    events: List[Dict[str, object]] = []
    changed = False
    force_sq = is_square_off_time(ts)

    for idx, row in df.iterrows():
        if str(row.get("status", "")).upper() != "OPEN":
            continue
        sym = str(row["symbol"]).upper()
        ltp = live_prices.get(sym)
        if ltp is None or ltp <= 0:
            if not force_sq:
                continue
            ltp = float(row["entry_price"])

        side: Side = "SHORT" if str(row["side"]).upper() == "SHORT" else "LONG"
        entry_p = float(row["entry_price"])
        init_sl = float(row["initial_sl"])
        active_sl = float(row["active_sl"])
        tp = float(row["target"])
        qty = int(row["qty"])
        is_trailed = bool(row.get("is_trailed", False))

        exit_reason = ""
        if side == "LONG":
            if ltp <= active_sl:
                exit_reason = "BE_SL" if is_trailed else "SL"
            elif ltp >= tp:
                exit_reason = "TP"
        else:
            if ltp >= active_sl:
                exit_reason = "BE_SL" if is_trailed else "SL"
            elif ltp <= tp:
                exit_reason = "TP"

        if not exit_reason and force_sq:
            exit_reason = "SQUARE_OFF_315"

        if exit_reason:
            chg = calculate_intraday_charges(entry_price=entry_p, exit_price=ltp, qty=qty, side=side)
            df.at[idx, "status"] = "CLOSED"
            df.at[idx, "exit_time"] = ts.strftime("%Y-%m-%d %H:%M:%S")
            df.at[idx, "exit_price"] = round(float(ltp), 2)
            df.at[idx, "exit_reason"] = exit_reason
            df.at[idx, "gross_pnl"] = chg.gross_pnl
            df.at[idx, "total_cost"] = chg.total_cost
            df.at[idx, "net_pnl"] = chg.net_pnl
            changed = True
            events.append({"symbol": sym, "side": side, "action": "CLOSED", "reason": exit_reason, "net_pnl": chg.net_pnl})
            log_activity("CLOSE", sym, f"{exit_reason} @ {ltp:.2f} net={chg.net_pnl:.2f}", ts)
            continue

        moved, new_sl = compute_breakeven_sl(
            side=side,
            entry_price=entry_p,
            initial_sl=init_sl,
            current_price=ltp,
            qty=qty,
            trigger_r=1.0,
        )
        if moved and new_sl != active_sl:
            df.at[idx, "active_sl"] = new_sl
            df.at[idx, "is_trailed"] = True
            changed = True
            events.append({"symbol": sym, "side": side, "action": "TRAIL_BE", "new_sl": new_sl})
            log_activity("TRAIL_BE", sym, f"SL moved to {new_sl:.2f} at LTP {ltp:.2f}", ts)

    if changed:
        save_journal(df, message="Auto SL/TP/3:15 PM intraday sync")
    return events


def get_today_stats(now_ist: Optional[datetime] = None) -> Tuple[int, float, List[str]]:
    """Return (trades_taken_today, realized_net_pnl_today, open_symbols)."""
    ts = now_ist or datetime.now()
    today_str = ts.strftime("%Y-%m-%d")
    df = load_journal()
    if df.empty:
        return 0, 0.0, []

    today_df = df[df["entry_time"].astype(str).str.startswith(today_str)]
    trades_today = len(today_df)
    realized_net = float(
        pd.to_numeric(today_df[today_df["status"] == "CLOSED"]["net_pnl"], errors="coerce").fillna(0.0).sum()
    )
    open_syms = df[df["status"] == "OPEN"]["symbol"].astype(str).str.upper().tolist()
    return trades_today, round(realized_net, 2), open_syms
