"""Optional Termux real-time LTP WebSocket runner for Maddy Intraday AI.

READ_ONLY = True: monitors open paper positions in real time on your Android phone
and sends Telegram alerts on SL/TP hit, +1.0R BE trail, or 3:15 PM IST square-off.
"""

from __future__ import annotations

import time
from datetime import datetime
from typing import Dict

from alerts import format_event_alert, send_telegram_message
from broker_feed import READ_ONLY, SmartAPIFeed
from journal_sync import get_today_stats, monitor_and_auto_close_open_trades
from risk import is_square_off_time

CHECK_INTERVAL_SECONDS = 15


def _now_ist() -> datetime:
    try:
        from zoneinfo import ZoneInfo

        return datetime.now(ZoneInfo("Asia/Kolkata")).replace(tzinfo=None)
    except Exception:
        return datetime.now()


def main() -> None:
    if not READ_ONLY:
        raise RuntimeError("Safety lock violated: READ_ONLY must be True")

    now_ist = _now_ist()
    _, _, open_syms = get_today_stats(now_ist)
    if not open_syms:
        print("[Maddy Intraday] No open paper positions to watch.")
        return

    feed = SmartAPIFeed()
    if not feed.has_credentials():
        raise RuntimeError("Set ANGEL_API_KEY, ANGEL_CLIENT_ID, ANGEL_PIN, ANGEL_TOTP_SECRET in Termux env.")

    latest_ltp: Dict[str, float] = {}
    last_check = 0.0

    def on_tick(symbol: str, ltp: float) -> None:
        nonlocal last_check
        latest_ltp[symbol] = ltp
        now_mono = time.monotonic()
        if now_mono - last_check < CHECK_INTERVAL_SECONDS:
            return
        last_check = now_mono

        ts = _now_ist()
        events = monitor_and_auto_close_open_trades(latest_ltp, now_ist=ts)
        for ev in events:
            msg = format_event_alert(ev)
            print(msg)
            send_telegram_message(msg)

        if is_square_off_time(ts):
            print("[Maddy Intraday] 3:15 PM IST reached — runner exiting cleanly.")
            raise SystemExit(0)

    print(f"[Maddy Intraday] Watching open paper trades via SmartAPI WebSocket: {open_syms}")
    feed.start_ltp_websocket(open_syms, on_tick=on_tick)


if __name__ == "__main__":
    main()
