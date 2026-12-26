"""3:20 PM IST EOD square-off + Telegram recap runner (for GitHub Actions free cron).

GitHub Actions cron is NOT real-time for 5m scanning; this script is strictly
for end-of-day forced paper square-off and daily recap alerts.
"""

from __future__ import annotations

from datetime import datetime
from typing import Dict

from alerts import format_eod_recap, format_event_alert, send_telegram_message
from data_feed import fetch_intraday_candles
from journal_sync import get_today_stats, load_journal, monitor_and_auto_close_open_trades
from trade_brain import sample_size_summary


def _now_ist() -> datetime:
    try:
        from zoneinfo import ZoneInfo

        return datetime.now(ZoneInfo("Asia/Kolkata")).replace(tzinfo=None)
    except Exception:
        return datetime.now()


def main() -> None:
    now_ist = _now_ist()
    _, _, open_syms = get_today_stats(now_ist)

    live_prices: Dict[str, float] = {}
    for sym in open_syms:
        df = fetch_intraday_candles(sym, interval="5m", days_back=2)
        if not df.empty:
            live_prices[sym] = float(df["Close"].iloc[-1])

    events = monitor_and_auto_close_open_trades(live_prices, now_ist=now_ist)
    for ev in events:
        send_telegram_message(format_event_alert(ev))

    trades_today, realized_net, still_open = get_today_stats(now_ist)
    summary = sample_size_summary(load_journal())
    recap = format_eod_recap(
        date_str=now_ist.strftime("%Y-%m-%d"),
        trades_today=trades_today,
        realized_net_today=realized_net,
        still_open=still_open,
        events=events,
        sample_summary=summary,
    )
    print(recap)
    send_telegram_message(recap)


if __name__ == "__main__":
    main()
