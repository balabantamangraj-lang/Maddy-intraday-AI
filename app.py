"""Maddy Intraday AI — Standalone Dark Mobile-First Streamlit UI.

Hard locks: READ_ONLY = True (paper-only), ALLOW_FNO = False, cash NSE liquid equities only.
"""

from __future__ import annotations

from datetime import datetime
from typing import Dict, List

import pandas as pd
import streamlit as st

from backtest import run_single_symbol_backtest
from charges import calculate_intraday_charges
from data_feed import fetch_intraday_candles, get_last_data_source
from intraday_scanner import add_intraday_indicators, get_nifty_trend, scan_latest_orb_retest
from journal_sync import (
    get_today_stats,
    load_journal,
    monitor_and_auto_close_open_trades,
    open_paper_trade,
)
from risk import (
    ALLOW_FNO,
    READ_ONLY,
    WATCHLIST_SECTORS,
    RiskConfig,
    evaluate_trade_risk,
    is_entry_window_open,
)
from trade_brain import diagnose_sl_postmortem, evaluate_open_health, sample_size_summary

DEFAULT_WATCHLIST: List[str] = list(WATCHLIST_SECTORS.keys())
ANGEL_ONE_URL = "https://angelone.onelink.me/"

st.set_page_config(
    page_title="Maddy Intraday AI",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# Clean mobile-first dark theme tweaks
st.markdown(
    """
    <style>
    .stApp { background-color: #0e1117; color: #e8eaed; }
    .badge { display: inline-block; padding: 3px 10px; border-radius: 999px; font-size: 12px; background: #1e293b; color: #9dd2ff; border: 1px solid #334155; }
    .warn-badge { background: #2b1d1d; color: #ffb4ab; border-color: #7f1d1d; }
    </style>
    """,
    unsafe_allow_html=True,
)


def _tv_url(symbol: str) -> str:
    clean = symbol.upper().replace(".NS", "").replace("-EQ", "")
    return f"https://www.tradingview.com/chart/?symbol=NSE:{clean}&interval=5"


def _now_ist() -> datetime:
    try:
        from zoneinfo import ZoneInfo

        return datetime.now(ZoneInfo("Asia/Kolkata")).replace(tzinfo=None)
    except Exception:
        return datetime.now()


st.title("⚡ Maddy Intraday AI")
st.markdown(
    f"<span class='badge'>READ_ONLY = {READ_ONLY} • PAPER ONLY</span> "
    f"<span class='badge'>F&O = {ALLOW_FNO}</span> "
    f"<span class='badge'>ORB + Retest (Long & Short)</span>",
    unsafe_allow_html=True,
)

capital = st.sidebar.number_input("Paper Capital (₹)", min_value=5000, max_value=5000000, value=50000, step=5000)
watchlist = st.sidebar.multiselect("Watchlist (NSE Liquid)", DEFAULT_WATCHLIST, default=DEFAULT_WATCHLIST)
risk_cfg = RiskConfig(capital=float(capital))

tabs = st.tabs(["Scan", "Chart", "Backtest", "Paper", "Brain", "AI"])

# --- TAB 1: SCAN ---
with tabs[0]:
    now_ist = _now_ist()
    win_open = is_entry_window_open(now_ist)
    c1, c2 = st.columns([2, 1])
    with c1:
        st.caption(f"IST Time: {now_ist.strftime('%H:%M:%S')} | Entry Window (9:30–14:30): {'OPEN' if win_open else 'CLOSED'}")
    with c2:
        run_scan = st.button("🔄 Refresh 5m Scan", use_container_width=True)

    if run_scan:
        with st.spinner("Scanning liquid NSE watchlist..."):
            nifty_df = fetch_intraday_candles("NIFTY50", interval="5m", days_back=5)
            nifty_trend = get_nifty_trend(nifty_df)
            trades_today, daily_net, open_syms = get_today_stats(now_ist)

            st.info(f"Data Source: **{get_last_data_source()}** | Nifty 50 Trend: **{nifty_trend}** | Today: {trades_today}/{risk_cfg.max_trades_per_day} trades | Net P&L: ₹{daily_net:.2f}")

            found = []
            live_prices: Dict[str, float] = {}
            for sym in watchlist:
                df = fetch_intraday_candles(sym, interval="5m", days_back=5)
                if df.empty:
                    continue
                live_prices[sym] = float(df["Close"].iloc[-1])
                sig = scan_latest_orb_retest(sym, df, nifty_df)
                if sig is None:
                    continue
                dec = evaluate_trade_risk(
                    symbol=sym,
                    side=sig.side,
                    entry_price=sig.entry_price,
                    stop_loss=sig.stop_loss,
                    target=sig.target,
                    now_ist=now_ist,
                    trades_taken_today=trades_today,
                    daily_pnl_net=daily_net,
                    open_symbols=open_syms,
                    config=risk_cfg,
                )
                found.append((sig, dec))

            # Auto-monitor open positions on refresh
            events = monitor_and_auto_close_open_trades(live_prices, now_ist)
            for ev in events:
                st.toast(f"{ev['symbol']}: {ev['action']} ({ev.get('reason', ev.get('new_sl', ''))})")

            if not found:
                st.warning("Abhi koi valid ORB + Retest signal nahi mila (strict filters active).")
            else:
                for sig, dec in sorted(found, key=lambda x: x[0].score, reverse=True):
                    with st.container(border=True):
                        st.markdown(f"**{sig.symbol}** ({sig.sector}) — **{sig.side}** | Score: **{sig.score}/100**")
                        st.write(
                            f"Entry: ₹{sig.entry_price:.2f} | SL: ₹{sig.stop_loss:.2f} ({dec.sl_pct:.2f}%) | "
                            f"Target: ₹{sig.target:.2f} | Gross RR: 1:{dec.gross_rr:.2f} | Net RR: 1:{dec.net_rr:.2f}"
                        )
                        st.caption(f"{sig.reason} | Gate: {dec.reason}")
                        b1, b2, b3 = st.columns(3)
                        with b1:
                            st.link_button("📈 TradingView (5m)", _tv_url(sig.symbol), use_container_width=True)
                        with b2:
                            st.link_button("🟢 Angel One", ANGEL_ONE_URL, use_container_width=True)
                        with b3:
                            if dec.approved and st.button(f"📝 Paper {sig.side}", key=f"paper_{sig.symbol}", use_container_width=True):
                                tid = open_paper_trade(
                                    symbol=sig.symbol,
                                    sector=sig.sector,
                                    side=sig.side,
                                    entry_price=sig.entry_price,
                                    stop_loss=sig.stop_loss,
                                    target=sig.target,
                                    qty=dec.qty,
                                    now_ist=now_ist,
                                    notes=sig.reason,
                                )
                                st.success(f"Paper trade logged: {tid}")

# --- TAB 2: CHART ---
with tabs[1]:
    sel_sym = st.selectbox("Select Stock", watchlist, key="chart_sym")
    if st.button("Load 5m Chart", key="btn_chart"):
        df = fetch_intraday_candles(sel_sym, interval="5m", days_back=5)
        if df.empty:
            st.error("Data unavailable.")
        else:
            ind = add_intraday_indicators(df).tail(80)
            st.caption(f"Source: {get_last_data_source()} | Last 80 bars (5m)")
            st.line_chart(ind[["Close", "vwap", "ema9", "ema20"]])
            b1, b2 = st.columns(2)
            with b1:
                st.link_button("Open in TradingView (5m)", _tv_url(sel_sym), use_container_width=True)
            with b2:
                st.link_button("Open Angel One", ANGEL_ONE_URL, use_container_width=True)

# --- TAB 3: BACKTEST ---
with tabs[2]:
    bt_sym = st.selectbox("Backtest Symbol", watchlist, key="bt_sym")
    bt_days = st.slider("History Days (yfinance max ~59d; SmartAPI chunked up to 180d)", 15, 180, 59)
    if st.button("Run Intraday MIS Backtest", key="btn_bt"):
        with st.spinner(f"Running worst-case bar-by-bar backtest on {bt_sym}..."):
            s_df = fetch_intraday_candles(bt_sym, interval="5m", days_back=bt_days)
            n_df = fetch_intraday_candles("NIFTY50", interval="5m", days_back=bt_days)
            rep = run_single_symbol_backtest(bt_sym, s_df, n_df, risk_cfg=risk_cfg)
            st.caption(f"Data Source: **{get_last_data_source()}** | Ending Capital: ₹{rep.ending_capital:,.2f}")
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Trades", rep.overall.trades)
            m2.metric("Win Rate", f"{rep.overall.win_rate_pct:.1f}%")
            m3.metric("Net P&L", f"₹{rep.overall.net_pnl:,.2f}")
            m4.metric("Total Cost", f"₹{rep.overall.total_cost:,.2f}")
            st.write(
                f"**LONG:** {rep.long_stats.trades} trades | Net ₹{rep.long_stats.net_pnl:,.2f} | WR {rep.long_stats.win_rate_pct:.1f}%  \n"
                f"**SHORT:** {rep.short_stats.trades} trades | Net ₹{rep.short_stats.net_pnl:,.2f} | WR {rep.short_stats.win_rate_pct:.1f}%"
            )
            tdf = rep.to_dataframe()
            if not tdf.empty:
                st.dataframe(tdf, use_container_width=True)

# --- TAB 4: PAPER ---
with tabs[3]:
    jdf = load_journal()
    if jdf.empty:
        st.info("Abhi koi paper trade logged nahi hai. Scan tab se log karein.")
    else:
        st.dataframe(jdf, use_container_width=True)

    st.subheader("Quick MIS Charge Calculator")
    cc1, cc2, cc3, cc4 = st.columns(4)
    c_side = cc1.selectbox("Side", ["LONG", "SHORT"])
    c_ent = cc2.number_input("Entry", value=1000.0, step=1.0)
    c_ext = cc3.number_input("Exit", value=1016.0, step=1.0)
    c_qty = cc4.number_input("Qty", value=25, step=1, min_value=1)
    chg = calculate_intraday_charges(c_ent, c_ext, int(c_qty), side=c_side)
    st.write(
        f"Gross: ₹{chg.gross_pnl:.2f} | Brokerage+Tax: ₹{chg.statutory_and_brokerage:.2f} | "
        f"Slippage: ₹{chg.slippage_cost:.2f} | **Net P&L: ₹{chg.net_pnl:.2f}** (BE Move: {chg.breakeven_move_pct:.2f}%)"
    )

# --- TAB 5: BRAIN ---
with tabs[4]:
    jdf = load_journal()
    summary = sample_size_summary(jdf)
    st.info(f"**Sample-Size Guard:** {summary['badge']} — {summary['message']}")
    b1, b2, b3, b4 = st.columns(4)
    b1.metric("Closed Trades", summary["closed_trades"])
    b2.metric("Win Rate", f"{summary['win_rate']}%")
    b3.metric("LONG Net", f"₹{summary['long_net']:,.2f}")
    b4.metric("SHORT Net", f"₹{summary['short_net']:,.2f}")

    if not jdf.empty:
        open_df = jdf[jdf["status"] == "OPEN"]
        if not open_df.empty:
            st.subheader("Open Position Health")
            for _, row in open_df.iterrows():
                h = evaluate_open_health(
                    symbol=str(row["symbol"]),
                    side=str(row["side"]),
                    entry_price=float(row["entry_price"]),
                    initial_sl=float(row["initial_sl"]),
                    active_sl=float(row["active_sl"]),
                    target=float(row["target"]),
                    ltp=float(row["entry_price"]),
                )
                st.write(f"- **{h.symbol}** ({h.side}): **{h.status}** | {h.unrealized_r:+.2f}R — {h.reason}")

        sl_df = jdf[(jdf["status"] == "CLOSED") & (jdf["exit_reason"].isin(["SL", "BE_SL"]))]
        if not sl_df.empty:
            st.subheader("Kyun Gaya SL? (Post-Mortem)")
            for _, row in sl_df.tail(5).iterrows():
                why = "; ".join(diagnose_sl_postmortem(row.to_dict()))
                st.write(f"- **{row['symbol']}** ({row['side']}, ₹{row['net_pnl']}): {why}")

# --- TAB 6: AI ---
with tabs[5]:
    st.subheader("System Guardrails & Next Check")
    st.write(
        "- **Mode:** Strictly Paper-Only (`READ_ONLY = True`), zero real broker orders.\n"
        "- **Universe:** Cash NSE liquid equities only (zero F&O/options).\n"
        "- **Timing:** 9:30 AM – 2:30 PM IST entries only; 3:15 PM IST forced square-off.\n"
        "- **Kill-Switch:** Max 3 trades/day, -2.0% daily loss stop, max 1 open per sector.\n"
        "- **Validation Gate:** Real money sirf 6–12m backtest + 20–30+ net-profitable paper trades ke baad."
    )
