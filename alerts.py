"""Telegram Bot alerts for Maddy Intraday AI (tagged separately from Swing).

Reads TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID from environment/secrets.
Uses Python stdlib urllib only (zero extra dependencies).
"""

from __future__ import annotations

import json
import os
import urllib.request
from typing import Dict, List, Optional

TAG = "[Maddy Intraday]"
ANGEL_ONE_URL = "https://angelone.onelink.me/"


def _tg_config() -> tuple[str, str]:
    token = os.getenv("INTRADAY_TELEGRAM_BOT_TOKEN", os.getenv("TELEGRAM_BOT_TOKEN", "")).strip()
    chat_id = os.getenv("INTRADAY_TELEGRAM_CHAT_ID", os.getenv("TELEGRAM_CHAT_ID", "")).strip()
    return token, chat_id


def send_telegram_message(text: str, timeout: int = 12) -> bool:
    """Send a Telegram message. Returns False cleanly if unconfigured or fails."""
    token, chat_id = _tg_config()
    if not (token and chat_id):
        return False

    url = f"https://api.telegram.org/bot{token}/sendMessage"
    payload = {
        "chat_id": chat_id,
        "text": text,
        "disable_web_page_preview": True,
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        method="POST",
        headers={"Content-Type": "application/json", "User-Agent": "MaddyIntradayAI/1.0"},
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return 200 <= resp.status < 300
    except Exception:
        return False


def format_signal_alert(
    symbol: str,
    side: str,
    entry_price: float,
    stop_loss: float,
    target: float,
    qty: int,
    net_rr: float,
    score: int,
    reason: str,
) -> str:
    clean = symbol.upper().replace(".NS", "").replace("-EQ", "")
    tv_url = f"https://www.tradingview.com/chart/?symbol=NSE:{clean}&interval=5"
    return (
        f"{TAG} PAPER SIGNAL (READ_ONLY)\n"
        f"{clean} | {side.upper()} | Score: {score}/100\n"
        f"Entry: Rs.{entry_price:.2f} | SL: Rs.{stop_loss:.2f} | TP: Rs.{target:.2f}\n"
        f"Qty: {qty} | Net RR: 1:{net_rr:.2f}\n"
        f"Why: {reason}\n"
        f"Chart (5m): {tv_url}\n"
        f"Broker: {ANGEL_ONE_URL}"
    )


def format_event_alert(event: Dict[str, object]) -> str:
    sym = str(event.get("symbol", "")).upper()
    side = str(event.get("side", "")).upper()
    action = str(event.get("action", ""))
    if action == "TRAIL_BE":
        return f"{TAG} BE TRAIL | {sym} ({side})\nSL moved to Rs.{event.get('new_sl')}"
    reason = str(event.get("reason", action))
    net_pnl = event.get("net_pnl")
    pnl_txt = f" | Net P&L: Rs.{float(net_pnl):.2f}" if net_pnl is not None else ""
    return f"{TAG} TRADE CLOSED | {sym} ({side})\nReason: {reason}{pnl_txt}"


def format_eod_recap(
    date_str: str,
    trades_today: int,
    realized_net_today: float,
    still_open: List[str],
    events: List[Dict[str, object]],
    sample_summary: Optional[Dict[str, object]] = None,
) -> str:
    lines = [
        f"{TAG} EOD RECAP — {date_str} (3:20 PM IST)",
        f"Trades Today: {trades_today} | Realized Net: Rs.{realized_net_today:.2f}",
        f"Still Open: {', '.join(still_open) if still_open else 'NONE (clean)'}",
    ]
    if events:
        lines.append("Auto-Close Events:")
        for ev in events:
            lines.append(f"- {ev.get('symbol')}: {ev.get('reason', ev.get('action'))} (Rs.{ev.get('net_pnl', '-')})")
    if sample_summary:
        lines.append(f"Sample Guard: {sample_summary.get('badge')} | WR: {sample_summary.get('win_rate')}%")
        lines.append(f"LONG Net: Rs.{sample_summary.get('long_net')} | SHORT Net: Rs.{sample_summary.get('short_net')}")
    return "\n".join(lines)
