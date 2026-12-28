"""Maddy Intraday AI v2.0 — Swing-Clone Obsidian Quant Terminal.

Matches the exact visual language and tab layout of Maddy AI (Swing v2.2),
dedicated strictly to NSE Cash Equity Intraday Paper Trading:
- READ_ONLY = True (paper-only, zero broker order endpoints)
- ALLOW_FNO = False (liquid NSE cash equities only)
- Capital: Rs. 1,00,000 | Daily Risk Cap: Rs. 2,000 (Rs. 1,000 x 2 distinct sectors)
- Strategy: Gap & Go (1.5%-4.0% gap, 09:15 bar confirms gap, Nifty aligned,
            ranked strictly by RVOL, Top 2 distinct sectors, SL 2.0%, TP 1:1.5)
"""

from __future__ import annotations

import os
from datetime import datetime, time, timedelta, timezone
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import requests
import streamlit as st

import charges
import intraday_scanner
import universe

# =====================================================================
# Hard Safety Locks & Strategy Config
# =====================================================================
READ_ONLY = True
ALLOW_FNO = False
CAPITAL = 100_000.0
RISK_PER_TRADE = 1_000.0
DAILY_RISK_CAP = 2_000.0
MAX_PICKS = 2
MIN_GAP_PCT = 1.5
MAX_GAP_PCT = 4.0
SL_PCT = 2.0
TARGET_RR = 1.5
JOURNAL_FILE = "intraday_journal.csv"

IST = timezone(timedelta(hours=5, minutes=30))
YAHOO_HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; MaddyIntradayAI/2.0)"}

st.set_page_config(
    page_title="Maddy Intraday AI",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# =====================================================================
# Obsidian Quant v2.2 CSS (Matched to Maddy AI Swing Terminal)
# =====================================================================
st.markdown(
    """
    <style>
    .stApp { background: #050912; color: #E2E8F0; }
    .block-container { padding-top: 0.7rem; padding-bottom: 2.8rem; max-width: 1120px; }
    .mq-subbar { font-size:0.70rem; color:#64748B; margin-bottom:4px; }
    .mq-topbar { display:flex; align-items:center; justify-content:space-between; flex-wrap:wrap; gap:8px; margin-bottom:8px; }
    .mq-brand { display:flex; align-items:center; gap:8px; }
    .mq-logo { font-size:1.30rem; font-weight:800; color:#F8FAFC; letter-spacing:-0.02em; }
    .mq-logo span { color:#38BDF8; }
    .mq-pill {
        font-size:0.66rem; font-weight:700; padding:3px 9px; border-radius:999px;
        border:1px solid rgba(148,163,184,0.22); background:#0B1120; color:#CBD5E1;
    }
    .mq-pill-red   { background:rgba(244,63,94,0.14); border-color:rgba(244,63,94,0.45); color:#FDA4AF; }
    .mq-pill-green { background:rgba(16,185,129,0.14); border-color:rgba(16,185,129,0.45); color:#6EE7B7; }
    .mq-pill-amber { background:rgba(245,158,11,0.14); border-color:rgba(245,158,11,0.45); color:#FCD34D; }
    .mq-banner {
        border-radius:10px; padding:8px 13px; font-size:0.80rem; font-weight:600;
        margin:8px 0 12px 0; border:1px solid rgba(148,163,184,0.18);
    }
    .mq-banner-bear { background:rgba(159,18,57,0.22); border-color:rgba(244,63,94,0.45); color:#FECDD3; }
    .mq-banner-bull { background:rgba(6,95,70,0.24); border-color:rgba(16,185,129,0.45); color:#A7F3D0; }
    .mq-banner-neut { background:rgba(146,64,14,0.22); border-color:rgba(245,158,11,0.42); color:#FDE68A; }
    .mq-card {
        background:#0A101D; border:1px solid rgba(148,163,184,0.15);
        border-radius:14px; padding:14px; height:100%;
    }
    .mq-label { font-size:0.68rem; color:#94A3B8; text-transform:uppercase; letter-spacing:0.06em; }
    .mq-big { font-size:1.75rem; font-weight:800; color:#F8FAFC; line-height:1.15; margin-top:3px; }
    .mq-med { font-size:1.25rem; font-weight:800; color:#F8FAFC; line-height:1.2; margin-top:3px; }
    .mq-tiny { font-size:0.72rem; color:#64748B; margin-top:4px; }
    .mq-chip-row { display:flex; flex-wrap:wrap; gap:6px; margin-top:10px; }
    .mq-chip {
        font-size:0.68rem; padding:3px 8px; border-radius:8px;
        background:#0F172A; border:1px solid rgba(148,163,184,0.18); color:#CBD5E1;
    }
    .mq-pos { color:#34D399 !important; }
    .mq-neg { color:#FB7185 !important; }
    .mq-warn { color:#FBBF24 !important; }
    .mq-grid-2 { display:grid; grid-template-columns:repeat(2,minmax(0,1fr)); gap:10px; }
    .mq-grid-3 { display:grid; grid-template-columns:repeat(3,minmax(0,1fr)); gap:8px; margin-bottom:12px; }
    @media (max-width: 640px) {
        .mq-grid-3 { grid-template-columns:repeat(2,minmax(0,1fr)); }
    }
    .mq-stock-card {
        border-radius:12px; padding:10px 12px; margin-bottom:8px;
        border:1px solid rgba(148,163,184,0.16);
    }
    .mq-stock-bull { background:linear-gradient(135deg,#071A1A 0%,#0B1220 100%); border-color:rgba(16,185,129,0.38); }
    .mq-stock-bear { background:linear-gradient(135deg,#1F0B14 0%,#0B1220 100%); border-color:rgba(244,63,94,0.38); }
    .mq-sc-top { display:flex; justify-content:space-between; align-items:center; }
    .mq-sc-sym { font-size:0.90rem; font-weight:800; color:#F8FAFC; }
    .mq-sc-sec { font-size:0.66rem; color:#94A3B8; }
    .mq-sc-bot { display:flex; justify-content:space-between; align-items:center; font-size:0.74rem; color:#CBD5E1; margin-top:4px; }
    .mq-radar-bar {
        display:flex; height:10px; border-radius:999px; overflow:hidden;
        background:#1E293B; margin:8px 0 6px 0;
    }
    .mq-trade-card {
        background:linear-gradient(145deg,#0B1324 0%,#0E172A 100%);
        border:1px solid rgba(56,189,248,0.35); border-radius:14px;
        padding:14px; margin-bottom:10px;
    }
    .mq-note {
        background:#0A101D; border:1px solid rgba(56,189,248,0.28);
        border-radius:10px; padding:10px 13px; font-size:0.82rem; color:#CBD5E1;
    }
    div[data-baseweb="tab-list"] { gap:4px; border-bottom:1px solid rgba(148,163,184,0.16); overflow-x:auto; }
    button[data-baseweb="tab"] { font-weight:600; font-size:0.80rem; color:#94A3B8; padding:8px 10px; }
    </style>
    """,
    unsafe_allow_html=True,
)


# =====================================================================
# SVG Gauge & Sparkline Builders (Instant 60fps on Mobile)
# =====================================================================
def render_gauge_svg(score_0_100: float, label: str, max_val: float = 100.0, accent: str = "#38BDF8") -> str:
    pct = max(0.0, min(1.0, score_0_100 / max_val if max_val > 0 else 0.0))
    dash = 125.6  # semicircle circumference for r=40
    filled = dash * pct
    return f"""
    <div style="text-align:center;">
      <svg viewBox="0 0 100 58" width="128" height="74">
        <path d="M 10 50 A 40 40 0 0 1 90 50" fill="none" stroke="#1E293B" stroke-width="9" stroke-linecap="round"/>
        <path d="M 10 50 A 40 40 0 0 1 90 50" fill="none" stroke="{accent}" stroke-width="9"
              stroke-linecap="round" stroke-dasharray="{filled:.1f} {dash:.1f}"/>
        <text x="50" y="45" text-anchor="middle" fill="#F8FAFC" font-size="14" font-weight="800">{score_0_100:.0f}</text>
      </svg>
      <div style="font-size:0.68rem;color:#94A3B8;margin-top:-6px;">{label}</div>
    </div>
    """


def render_sparkline_svg(values: List[float], color: str) -> str:
    if not values or len(values) < 2:
        return ""
    lo, hi = min(values), max(values)
    rng = (hi - lo) if hi > lo else 1.0
    pts = []
    n = len(values)
    for i, v in enumerate(values):
        x = (i / (n - 1)) * 96.0 + 2.0
        y = 24.0 - ((v - lo) / rng) * 20.0
        pts.append(f"{x:.1f},{y:.1f}")
    return (
        f'<svg viewBox="0 0 100 28" width="90" height="24" style="display:block;margin:2px auto;">'
        f'<polyline fill="none" stroke="{color}" stroke-width="2" stroke-linecap="round" '
        f'stroke-linejoin="round" points="{" ".join(pts)}"/></svg>'
    )


# =====================================================================
# Live Yahoo Chart API (15m, Free, Zero Cloud Geo-Block)
# =====================================================================
def _yahoo_sym(nse_sym: str) -> str:
    return "^NSEI" if nse_sym == "NIFTY50" else f"{nse_sym}.NS"


@st.cache_data(ttl=300, show_spinner=False)
def fetch_15m_yahoo(nse_sym: str, range_str: str = "10d") -> Optional[pd.DataFrame]:
    url = f"https://query1.finance.yahoo.com/v8/finance/chart/{_yahoo_sym(nse_sym)}"
    try:
        resp = requests.get(url, params={"interval": "15m", "range": range_str}, headers=YAHOO_HEADERS, timeout=8)
        if resp.status_code != 200:
            return None
        res = resp.json().get("chart", {}).get("result")
        if not res:
            return None
        r0 = res[0]
        ts_list = r0.get("timestamp") or []
        q = (r0.get("indicators", {}).get("quote") or [{}])[0]
        if not ts_list or not q.get("close"):
            return None
        df = pd.DataFrame(
            {
                "timestamp": pd.to_datetime(ts_list, unit="s", utc=True).tz_convert(IST).tz_localize(None),
                "Open": q.get("open"),
                "High": q.get("high"),
                "Low": q.get("low"),
                "Close": q.get("close"),
                "Volume": q.get("volume"),
            }
        )
        df["Volume"] = df["Volume"].fillna(0)
        df = df.dropna(subset=["Open", "High", "Low", "Close"]).sort_values("timestamp").reset_index(drop=True)
        return df if len(df) >= 20 else None
    except Exception:
        return None


@st.cache_data(ttl=300, show_spinner=False)
def run_full_scan() -> Tuple[Optional[pd.DataFrame], List[intraday_scanner.IntradaySignal], pd.DataFrame, Dict[str, List[float]], dict]:
    nifty_df = fetch_15m_yahoo("NIFTY50", range_str="10d")
    symbols = [s for s in universe.NIFTY50_SECTORS.keys() if s != "NIFTY50"]

    symbol_dfs: Dict[str, pd.DataFrame] = {}
    spark_map: Dict[str, List[float]] = {}
    rows: List[dict] = []

    for sym in symbols:
        df = fetch_15m_yahoo(sym, range_str="10d")
        if df is None or len(df) < 25:
            continue
        symbol_dfs[sym] = df

        dfc = df.copy()
        dfc["date"] = dfc["timestamp"].dt.date
        dfc["ema9"] = dfc["Close"].ewm(span=9, adjust=False).mean()
        dfc["ema20"] = dfc["Close"].ewm(span=20, adjust=False).mean()
        dfc["vol_med20"] = dfc["Volume"].rolling(20, min_periods=5).median().shift(1)
        dfc["rvol"] = dfc["Volume"] / dfc["vol_med20"].replace(0, np.nan)
        daily_close = dfc.groupby("date")["Close"].last().shift(1)
        last_dt = dfc["date"].iloc[-1]
        prev_c = daily_close.get(last_dt)
        today_df = dfc[dfc["date"] == last_dt]
        if prev_c is None or pd.isna(prev_c) or float(prev_c) <= 0 or today_df.empty:
            continue

        r0 = today_df.iloc[0]
        last_row = today_df.iloc[-1]
        gap_pct = ((float(r0["Open"]) - float(prev_c)) / float(prev_c)) * 100.0
        day_chg = ((float(last_row["Close"]) - float(prev_c)) / float(prev_c)) * 100.0
        rvol = float(r0["rvol"]) if pd.notna(r0["rvol"]) else 1.0
        above_ema20 = float(last_row["Close"]) >= float(last_row["ema20"])
        spark_vals = today_df["Close"].astype(float).tolist()
        if len(spark_vals) < 4:
            spark_vals = dfc["Close"].astype(float).tail(16).tolist()
        spark_map[sym] = spark_vals

        rows.append(
            {
                "Symbol": sym,
                "Sector": universe.NIFTY50_SECTORS.get(sym, "OTHER"),
                "LTP": round(float(last_row["Close"]), 2),
                "Gap %": round(gap_pct, 2),
                "Day %": round(day_chg, 2),
                "RVOL": round(rvol, 2),
                "Bar0": "UP" if float(r0["Close"]) > float(r0["Open"]) else "DOWN",
                "AboveEMA20": above_ema20,
            }
        )

    sigs = intraday_scanner.scan_gap_and_go_rvol_top2(
        symbol_dfs=symbol_dfs,
        nifty_df=nifty_df,
        sector_map=universe.NIFTY50_SECTORS,
        min_gap_pct=MIN_GAP_PCT,
        max_gap_pct=MAX_GAP_PCT,
        sl_pct=SL_PCT,
        target_rr=TARGET_RR,
        max_picks=MAX_PICKS,
    )

    scan_df = pd.DataFrame(rows)
    nifty_info = {"label": "NEUTRAL", "close": 0.0, "ema9": 0.0, "ema20": 0.0}
    if nifty_df is not None and len(nifty_df) >= 20:
        nd = nifty_df.copy()
        nd["date"] = nd["timestamp"].dt.date
        nd["ema9"] = nd["Close"].ewm(span=9, adjust=False).mean()
        nd["ema20"] = nd["Close"].ewm(span=20, adjust=False).mean()
        t0 = nd[nd["date"] == nd["date"].iloc[-1]].iloc[0]
        last_n = nd.iloc[-1]
        nifty_info = {
            "close": float(last_n["Close"]),
            "ema9": float(last_n["ema9"]),
            "ema20": float(last_n["ema20"]),
            "label": "BULLISH" if (float(t0["Close"]) > float(t0["Open"]) and float(t0["ema9"]) > float(t0["ema20"])) else (
                "BEARISH" if (float(t0["Close"]) < float(t0["Open"]) and float(t0["ema9"]) < float(t0["ema20"])) else "NEUTRAL"
            ),
        }

    return nifty_df, sigs, scan_df, spark_map, nifty_info


# =====================================================================
# Paper Journal Helpers (Safe Local CSV)
# =====================================================================
JOURNAL_COLS = ["timestamp", "symbol", "sector", "side", "entry", "sl", "target", "qty", "rvol", "gap_pct", "status", "exit_price", "net_pnl"]


def load_journal() -> pd.DataFrame:
    if os.path.exists(JOURNAL_FILE):
        try:
            df = pd.read_csv(JOURNAL_FILE)
            for c in JOURNAL_COLS:
                if c not in df.columns:
                    df[c] = ""
            return df[JOURNAL_COLS]
        except Exception:
            pass
    return pd.DataFrame(columns=JOURNAL_COLS)


def save_journal(df: pd.DataFrame) -> None:
    df.to_csv(JOURNAL_FILE, index=False)


def append_paper_trade(symbol: str, sector: str, side: str, entry: float, sl: float, target: float, qty: int, rvol: float, gap_pct: float) -> None:
    df = load_journal()
    row = {
        "timestamp": datetime.now(IST).strftime("%Y-%m-%d %H:%M:%S"),
        "symbol": symbol, "sector": sector, "side": side,
        "entry": round(entry, 2), "sl": round(sl, 2), "target": round(target, 2),
        "qty": int(qty), "rvol": round(rvol, 2), "gap_pct": round(gap_pct, 2),
        "status": "OPEN", "exit_price": "", "net_pnl": "",
    }
    save_journal(pd.concat([df, pd.DataFrame([row])], ignore_index=True))


# =====================================================================
# Load Live Market Snapshot
# =====================================================================
now_ist = datetime.now(IST)
with st.spinner("Scanning 51 Nifty 50 stocks (15m)..."):
    nifty_df, signals, scan_df, spark_map, nifty_info = run_full_scan()

jdf = load_journal()
open_df = jdf[jdf["status"] == "OPEN"].copy() if not jdf.empty else pd.DataFrame(columns=JOURNAL_COLS)
closed_df = jdf[jdf["status"] == "CLOSED"].copy() if not jdf.empty else pd.DataFrame(columns=JOURNAL_COLS)
closed_pnl = float(pd.to_numeric(closed_df["net_pnl"], errors="coerce").fillna(0).sum()) if not closed_df.empty else 0.0

ltp_map = dict(zip(scan_df["Symbol"], scan_df["LTP"])) if not scan_df.empty else {}
open_pnl = 0.0
open_exposure = 0.0
for _, r in open_df.iterrows():
    ltp = float(ltp_map.get(str(r["symbol"]), float(r["entry"])))
    qty = int(float(r["qty"]))
    ent = float(r["entry"])
    open_exposure += ent * qty
    open_pnl += (ltp - ent) * qty if str(r["side"]) == "LONG" else (ent - ltp) * qty

total_equity = CAPITAL + closed_pnl + open_pnl
total_pnl = closed_pnl + open_pnl
total_pnl_pct = (total_pnl / CAPITAL) * 100.0
daily_heat_pct = min(100.0, (len(open_df) * RISK_PER_TRADE / CAPITAL) * 100.0)

n_assets = len(scan_df)
n_above = int(scan_df["AboveEMA20"].sum()) if n_assets else 0
breadth_pct = (n_above / n_assets * 100.0) if n_assets else 0.0
n_bull = int((scan_df["Day %"] > 0).sum()) if n_assets else 0
n_bear = int((scan_df["Day %"] <= 0).sum()) if n_assets else 0

nifty_lbl = nifty_info["label"]
pill_cls = "mq-pill-red" if nifty_lbl == "BEARISH" else ("mq-pill-green" if nifty_lbl == "BULLISH" else "mq-pill-amber")
ban_cls = "mq-banner-bear" if nifty_lbl == "BEARISH" else ("mq-banner-bull" if nifty_lbl == "BULLISH" else "mq-banner-neut")

# =====================================================================
# Persistent Swing-Clone Top Header & Regime Banner
# =====================================================================
st.markdown(
    f"""
    <div class="mq-subbar">Intraday White-Box Quant Terminal • NSE Cash Only (READ_ONLY) • Updated: {now_ist.strftime('%d %b %Y • %H:%M IST')}</div>
    <div class="mq-topbar">
      <div class="mq-brand">
        <div class="mq-logo">Maddy <span>Intraday AI</span></div>
        <span class="mq-pill {pill_cls}">• {nifty_lbl}</span>
        <span class="mq-pill mq-pill-green">PAPER ONLY</span>
      </div>
      <div class="mq-brand">
        <span class="mq-pill mq-pill-amber">Gap &amp; Go • RVOL Top 2</span>
      </div>
    </div>
    <div class="mq-banner {ban_cls}">
      Nifty 50 Regime: <strong>{nifty_lbl}</strong> &nbsp;|&nbsp;
      Close: ₹{nifty_info['close']:,.2f} &nbsp;|&nbsp;
      EMA9: ₹{nifty_info['ema9']:,.2f} &nbsp;|&nbsp;
      EMA20: ₹{nifty_info['ema20']:,.2f} &nbsp;|&nbsp;
      Auto SqOff: 15:15 IST
    </div>
    """,
    unsafe_allow_html=True,
)

# Exact Swing-Style Tab Bar
tab_scan, tab_chart, tab_test, tab_paper, tab_news, tab_ai = st.tabs(
    ["⚡ Scan", "📊 Chart", "🧪 Test", "💼 Paper", "📰 Briefing", "🤖 AI"]
)

# =====================================================================
# TAB 1: SCAN (Matched to Maddy AI Swing Flow-Map & Sector Radar)
# =====================================================================
with tab_scan:
    c_left, c_right = st.columns([1.2, 1.0])
    pnl_cls = "mq-pos" if total_pnl >= 0 else "mq-neg"
    with c_left:
        st.markdown(
            f"""
            <div class="mq-card" style="display:flex;justify-content:space-between;align-items:center;gap:10px;">
              <div>
                <div class="mq-label">Total Equity (Paper)</div>
                <div class="mq-big">₹{total_equity:,.0f}</div>
                <div class="mq-chip-row">
                  <span class="mq-chip {pnl_cls}">{total_pnl:+,.0f} ({total_pnl_pct:+.2f}%)</span>
                  <span class="mq-chip">Risk Cap: ₹2,000/day</span>
                  <span class="mq-chip">SL 2.0% • 1:1.5</span>
                </div>
              </div>
              {render_gauge_svg(breadth_pct, "Breadth Mood", 100.0, "#38BDF8")}
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c_right:
        b_label = "Strong Trend" if breadth_pct >= 60 else ("Weak / Defensive" if breadth_pct < 40 else "Mixed Market (Selective)")
        b_cls = "mq-pos" if breadth_pct >= 60 else ("mq-neg" if breadth_pct < 40 else "mq-warn")
        st.markdown(
            f"""
            <div class="mq-card">
              <div class="mq-label">Market Breadth (Asli Tezi)</div>
              <div class="mq-med">{n_above} / {n_assets} ({breadth_pct:.1f}%)</div>
              <div class="mq-tiny {b_cls}">● {b_label}</div>
              <div class="mq-radar-bar">
                <div style="width:{breadth_pct:.1f}%;background:#38BDF8;"></div>
              </div>
              <div class="mq-tiny">Assets trading above intraday 15m EMA20.</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    col_ref1, col_ref2 = st.columns([4, 1])
    with col_ref1:
        st.subheader("Intraday Flow-Map (Live Signal Radar)")
    with col_ref2:
        if st.button("🔄 Refresh", use_container_width=True):
            st.cache_data.clear()
            st.rerun()

    bull_pct = (n_bull / n_assets * 100.0) if n_assets else 50.0
    st.markdown(
        f"""
        <div class="mq-card" style="padding:10px 14px;margin-bottom:10px;">
          <div style="display:flex;justify-content:space-between;font-size:0.74rem;font-weight:700;">
            <span class="mq-pos">● BULLISH: {n_bull}</span>
            <span style="color:#94A3B8;">{n_assets} NIFTY 50 STOCKS</span>
            <span class="mq-neg">WEAK: {n_bear} ●</span>
          </div>
          <div class="mq-radar-bar" style="height:12px;">
            <div style="width:{bull_pct:.1f}%;background:#10B981;"></div>
            <div style="width:{100-bull_pct:.1f}%;background:#F43F5E;"></div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if not scan_df.empty:
        filt = st.radio("Filter Radar", ["ALL", "Strong (Top 6)", "Weak (Bottom 6)", "High RVOL (≥2x)"], horizontal=True, label_visibility="collapsed")
        if filt == "Strong (Top 6)":
            radar_df = scan_df.sort_values("Day %", ascending=False).head(6)
        elif filt == "Weak (Bottom 6)":
            radar_df = scan_df.sort_values("Day %", ascending=True).head(6)
        elif filt == "High RVOL (≥2x)":
            radar_df = scan_df[scan_df["RVOL"] >= 2.0].sort_values("RVOL", ascending=False).head(8)
        else:
            top3 = scan_df.sort_values("Day %", ascending=False).head(4)
            bot3 = scan_df.sort_values("Day %", ascending=True).head(4)
            radar_df = pd.concat([top3, bot3]).drop_duplicates(subset=["Symbol"])

        grid_cols = st.columns(2)
        for idx, (_, row) in enumerate(radar_df.iterrows()):
            is_bull = float(row["Day %"]) >= 0
            c_cls = "mq-stock-bull" if is_bull else "mq-stock-bear"
            col_hex = "#34D399" if is_bull else "#FB7185"
            spark_svg = render_sparkline_svg(spark_map.get(str(row["Symbol"]), []), col_hex)
            with grid_cols[idx % 2]:
                st.markdown(
                    f"""
                    <div class="mq-stock-card {c_cls}">
                      <div class="mq-sc-top">
                        <div>
                          <div class="mq-sc-sym">{row['Symbol']}</div>
                          <div class="mq-sc-sec">{row['Sector']} • Gap {row['Gap %']:+.2f}%</div>
                        </div>
                        <div style="font-size:0.84rem;font-weight:800;color:{col_hex};">{row['Day %']:+.2f}%</div>
                      </div>
                      {spark_svg}
                      <div class="mq-sc-bot">
                        <span>₹{row['LTP']:,.2f}</span>
                        <span>RVOL {row['RVOL']:.2f}x • {row['Bar0']}</span>
                      </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

    with st.expander(f"📋 Full Raw Signal Table ({n_assets} Stocks) • Tap to open", expanded=False):
        if not scan_df.empty:
            st.dataframe(scan_df.sort_values("RVOL", ascending=False), use_container_width=True, hide_index=True)

    with st.expander("🧭 Sector Strength Radar (Intraday Leaders)", expanded=True):
        if not scan_df.empty:
            sec_df = scan_df.groupby("Sector", as_index=False)["Day %"].mean().sort_values("Day %")
            colors = ["#10B981" if v >= 0 else "#F43F5E" for v in sec_df["Day %"]]
            fig_sec = go.Figure(
                go.Bar(
                    x=sec_df["Day %"], y=sec_df["Sector"], orientation="h",
                    marker_color=colors, text=[f"{v:+.2f}%" for v in sec_df["Day %"]],
                    textposition="outside",
                )
            )
            fig_sec.update_layout(
                template="plotly_dark", paper_bgcolor="#0A101D", plot_bgcolor="#0A101D",
                height=380, margin=dict(l=10, r=40, t=10, b=20),
                xaxis_title="Avg Intraday % Change", yaxis_title="",
            )
            st.plotly_chart(fig_sec, use_container_width=True)

    st.subheader(f"Exact Trade Cards ({len(signals)} READY)")
    if signals:
        for sig in signals:
            sl_dist = abs(sig.entry_price - sig.stop_loss)
            qty = max(1, int(min(RISK_PER_TRADE / sl_dist, (CAPITAL * 2.5) / sig.entry_price))) if sl_dist > 0 else 1
            cb = charges.calculate_intraday_charges(sig.entry_price, sig.target, qty, side=sig.side, slippage_rate=0.0002)
            s_pill = "mq-pill-green" if sig.side == "LONG" else "mq-pill-red"
            st.markdown(
                f"""
                <div class="mq-trade-card">
                  <div style="display:flex;justify-content:space-between;align-items:center;">
                    <div style="font-size:1.15rem;font-weight:800;">{sig.symbol} <span style="font-size:0.78rem;color:#94A3B8;">({sig.sector})</span></div>
                    <span class="mq-pill {s_pill}">{sig.side} • RVOL {sig.breakout_vol_ratio:.2f}x</span>
                  </div>
                  <div class="mq-chip-row">
                    <span class="mq-chip">Gap {sig.gap_pct:+.2f}%</span>
                    <span class="mq-chip">Entry ₹{sig.entry_price:,.2f}</span>
                    <span class="mq-chip mq-neg">SL ₹{sig.stop_loss:,.2f}</span>
                    <span class="mq-chip mq-pos">TP ₹{sig.target:,.2f}</span>
                    <span class="mq-chip">Qty {qty}</span>
                    <span class="mq-chip">Est. Cost ₹{cb.total_cost:,.0f}</span>
                  </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            if st.button(f"📝 Log Paper Trade — {sig.symbol} ({sig.side})", key=f"log_{sig.symbol}"):
                append_paper_trade(sig.symbol, sig.sector, sig.side, sig.entry_price, sig.stop_loss, sig.target, qty, sig.breakout_vol_ratio, sig.gap_pct)
                st.toast(f"Logged {sig.symbol} {sig.side} x{qty} in paper journal!")
                st.rerun()
    else:
        st.markdown(
            '<div class="mq-note">Abhi koi stock <strong>Gap &amp; Go (1.5%–4.0% + 09:15 confirm + Nifty aligned)</strong> pass nahi kar raha — <strong>Capital Protected (No-Trade Day)</strong>.</div>',
            unsafe_allow_html=True,
        )

# =====================================================================
# TAB 2: CHART (Auto-Zoomed Candlestick + EMA9/20 + Volume)
# =====================================================================
with tab_chart:
    all_syms = ["NIFTY50"] + sorted([s for s in universe.NIFTY50_SECTORS.keys() if s != "NIFTY50"])
    c_sel1, c_sel2 = st.columns([2, 1])
    sel_sym = c_sel1.selectbox("Select Symbol", all_syms, index=0)
    range_sel = c_sel2.selectbox("Range (15m)", ["5d", "10d", "30d"], index=1)

    cdf = fetch_15m_yahoo(sel_sym, range_str=range_sel)
    if cdf is not None and not cdf.empty:
        cdf = cdf.copy()
        cdf["EMA9"] = cdf["Close"].ewm(span=9, adjust=False).mean()
        cdf["EMA20"] = cdf["Close"].ewm(span=20, adjust=False).mean()
        last_c = float(cdf["Close"].iloc[-1])
        prev_c = float(cdf["Close"].iloc[-2]) if len(cdf) > 1 else last_c
        chg_pct = ((last_c - prev_c) / prev_c * 100.0) if prev_c > 0 else 0.0
        tv_sym = "NSE:NIFTY" if sel_sym == "NIFTY50" else f"NSE:{sel_sym}"

        st.markdown(
            f"""
            <div class="mq-card" style="display:flex;justify-content:space-between;align-items:center;margin-bottom:8px;padding:10px 14px;">
              <div><strong>{sel_sym}</strong> <span class="mq-tiny">15m • {len(cdf)} bars</span></div>
              <div><strong style="font-size:1.1rem;">₹{last_c:,.2f}</strong> <span class="{'mq-pos' if chg_pct>=0 else 'mq-neg'}" style="font-size:0.8rem;">{chg_pct:+.2f}%</span></div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        b1, b2 = st.columns(2)
        b1.link_button("📈 Open on TradingView", f"https://www.tradingview.com/chart/?symbol={tv_sym}", use_container_width=True)
        b2.link_button("🏦 Open Angel One Web", "https://www.angelone.in/trade/watchlist", use_container_width=True)

        show_vol = sel_sym != "NIFTY50" and float(cdf["Volume"].sum()) > 0
        fig = make_subplots(
            rows=2 if show_vol else 1, cols=1, shared_xaxes=True,
            vertical_spacing=0.04, row_heights=[0.74, 0.26] if show_vol else [1.0],
        )
        fig.add_trace(
            go.Candlestick(
                x=cdf["timestamp"], open=cdf["Open"], high=cdf["High"], low=cdf["Low"], close=cdf["Close"],
                name=sel_sym, increasing_line_color="#10B981", decreasing_line_color="#F43F5E",
            ),
            row=1, col=1,
        )
        fig.add_trace(go.Scatter(x=cdf["timestamp"], y=cdf["EMA9"], name="EMA9", line=dict(color="#38BDF8", width=1.4)), row=1, col=1)
        fig.add_trace(go.Scatter(x=cdf["timestamp"], y=cdf["EMA20"], name="EMA20", line=dict(color="#F59E0B", width=1.4)), row=1, col=1)
        if show_vol:
            vcols = ["#10B981" if c >= o else "#F43F5E" for c, o in zip(cdf["Close"], cdf["Open"])]
            fig.add_trace(go.Bar(x=cdf["timestamp"], y=cdf["Volume"], name="Volume", marker_color=vcols, opacity=0.55), row=2, col=1)

        y_min = float(cdf["Low"].min()) * 0.997
        y_max = float(cdf["High"].max()) * 1.003
        fig.update_yaxes(range=[y_min, y_max], row=1, col=1)
        fig.update_xaxes(rangeslider_visible=False)
        fig.update_layout(
            template="plotly_dark", paper_bgcolor="#0A101D", plot_bgcolor="#0A101D",
            height=440, margin=dict(l=10, r=10, t=14, b=20), legend=dict(orientation="h", y=1.06),
        )
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("Chart data abhi load nahi hua — thodi der baad try karein.")

# =====================================================================
# TAB 3: TEST (Verified 12-Month × 51-Stock Angel One Proof)
# =====================================================================
with tab_test:
    st.markdown(
        """
        <div class="mq-grid-3">
          <div class="mq-card"><div class="mq-label">Final Equity (0.02%)</div><div class="mq-med mq-pos">₹1,20,499</div><div class="mq-tiny">+20.50% / 12m</div></div>
          <div class="mq-card"><div class="mq-label">Max Drawdown</div><div class="mq-med mq-neg">-8.14%</div><div class="mq-tiny">-₹8,137 peak-trough</div></div>
          <div class="mq-card"><div class="mq-label">Win Days</div><div class="mq-med">49.0%</div><div class="mq-tiny">146 trades (Top 2)</div></div>
          <div class="mq-card"><div class="mq-label">Profit Factor</div><div class="mq-med mq-pos">1.46</div><div class="mq-tiny">0.05% mkt: 1.31</div></div>
          <div class="mq-card"><div class="mq-label">vs Nifty 50</div><div class="mq-med mq-pos">+23.50%</div><div class="mq-tiny">Nifty: -3.00%</div></div>
          <div class="mq-card"><div class="mq-label">H1 / H2 Split</div><div class="mq-med mq-pos">Both +</div><div class="mq-tiny">+₹4,545 / +₹15,955</div></div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        '<div class="mq-note">Real Angel One SmartAPI <strong>15m</strong> dataset: <strong>2025-12-29 → 2026-12-24</strong>, 51 Nifty 50 stocks, Capital <strong>₹1,00,000</strong>, exact Angel One MIS brokerage + STT + GST + stamp duty + slippage. <em>Backtest proof future guarantee nahi hai — 20–30 paper trades complete karein.</em></div>',
        unsafe_allow_html=True,
    )

    st.subheader("12-Month Verified Comparison")
    comp_df = pd.DataFrame([
        {"Strategy": "RVOL Top 2 (Active • ₹1,000×2)", "Trades": 146, "Net (0.02%)": "+₹20,499 (+20.50%)", "Net (0.05%)": "+₹14,704 (+14.70%)", "H1 / H2": "+₹4,545 / +₹15,955", "Max DD": "-₹8,137"},
        {"Strategy": "RVOL Top 1 (₹2,000×1)", "Trades": 98, "Net (0.02%)": "+₹31,849 (+31.85%)", "Net (0.05%)": "+₹26,022 (+26.02%)", "H1 / H2": "+₹7,303 / +₹24,546", "Max DD": "-₹9,906"},
        {"Strategy": "BODY Top 2 (₹1,000×2)", "Trades": 146, "Net (0.02%)": "+₹15,900 (+15.90%)", "Net (0.05%)": "+₹10,113 (+10.11%)", "H1 / H2": "+₹5,108 / +₹10,792", "Max DD": "-₹6,734"},
        {"Strategy": "Nifty 50 Buy & Hold", "Trades": 0, "Net (0.02%)": "-₹3,004 (-3.00%)", "Net (0.05%)": "-₹3,004 (-3.00%)", "H1 / H2": "-8.23% / +5.79%", "Max DD": "-15.77%"},
    ])
    st.dataframe(comp_df, use_container_width=True, hide_index=True)

    st.subheader("Dropped / Failed Strategies")
    drop_df = pd.DataFrame([
        {"Rule": "VOL_VWAP_SPIKE (15m)", "Trades": 392, "Net (0.05%)": "-₹54,795 (-54.79%)", "Status": "DROPPED"},
        {"Rule": "EMA_PULLBACK (15m)", "Trades": 447, "Net (0.05%)": "-₹57,575 (-57.58%)", "Status": "DROPPED"},
        {"Rule": "ORB_RETEST (15m)", "Trades": 399, "Net (0.05%)": "-₹53,003 (-53.00%)", "Status": "DROPPED"},
        {"Rule": "YouTube 9:20 ORB Retest (1:3)", "Trades": 490, "Net (0.05%)": "-₹91,518 (-91.52%)", "Status": "DROPPED"},
    ])
    st.dataframe(drop_df, use_container_width=True, hide_index=True)

# =====================================================================
# TAB 4: PAPER (Matched to Maddy AI Swing Paper Portfolio)
# =====================================================================
with tab_paper:
    free_cash = max(0.0, CAPITAL + closed_pnl - open_exposure)
    st.markdown(
        f"""
        <div class="mq-grid-3">
          <div class="mq-card"><div class="mq-label">Total Equity</div><div class="mq-med">₹{total_equity:,.0f}</div><div class="mq-tiny {'mq-pos' if total_pnl>=0 else 'mq-neg'}">{total_pnl:+,.0f}</div></div>
          <div class="mq-card"><div class="mq-label">Open P&amp;L</div><div class="mq-med {'mq-pos' if open_pnl>=0 else 'mq-neg'}">₹{open_pnl:+,.0f}</div><div class="mq-tiny">{len(open_df)} Open</div></div>
          <div class="mq-card"><div class="mq-label">Closed P&amp;L</div><div class="mq-med {'mq-pos' if closed_pnl>=0 else 'mq-neg'}">₹{closed_pnl:+,.0f}</div><div class="mq-tiny">{len(closed_df)} Closed</div></div>
          <div class="mq-card"><div class="mq-label">Daily Risk Heat</div><div class="mq-med">{daily_heat_pct:.2f}%</div><div class="mq-tiny">Cap: 2.00%</div></div>
          <div class="mq-card"><div class="mq-label">Deployed</div><div class="mq-med">₹{open_exposure:,.0f}</div><div class="mq-tiny">Cash / MIS</div></div>
          <div class="mq-card"><div class="mq-label">Free Cash</div><div class="mq-med">₹{free_cash:,.0f}</div><div class="mq-tiny">Available</div></div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    pg1, pg2 = st.columns([1, 1.3])
    with pg1:
        st.markdown(
            f'<div class="mq-card"><div class="mq-label">Daily Risk Heat (Cap 2%)</div>{render_gauge_svg(daily_heat_pct, f"{daily_heat_pct:.2f}% / 2.00%", 2.0, "#10B981" if daily_heat_pct <= 2.0 else "#F43F5E")}</div>',
            unsafe_allow_html=True,
        )
    with pg2:
        sec_html = ""
        if not open_df.empty:
            for sec, grp in open_df.groupby("sector"):
                sec_html += f'<div style="font-size:0.78rem;margin-bottom:6px;"><strong>{sec}</strong> — {len(grp)}/1 slot used</div>'
        else:
            sec_html = '<div class="mq-tiny">Koi sector exposure nahi — 0/2 slots used today.</div>'
        st.markdown(f'<div class="mq-card"><div class="mq-label">Sector Exposure (Max 1 / Sector)</div><div style="margin-top:8px;">{sec_html}</div></div>', unsafe_allow_html=True)

    st.progress(min(1.0, len(closed_df) / 20.0), text=f"Trade Brain Sample-Size Guard: {len(closed_df)}/20 closed paper trades")

    st.subheader("Open Paper Positions")
    if open_df.empty:
        st.info("Abhi koi open paper position nahi hai. Qualifying signal aane par Scan tab se 'Log Paper Trade' dabayein.")
    else:
        for i, row in open_df.iterrows():
            sym = str(row["symbol"])
            ltp = float(ltp_map.get(sym, float(row["entry"])))
            qty = int(float(row["qty"]))
            ent = float(row["entry"])
            side = str(row["side"])
            unr = (ltp - ent) * qty if side == "LONG" else (ent - ltp) * qty
            u_cls = "mq-pos" if unr >= 0 else "mq-neg"
            oc1, oc2 = st.columns([3, 1])
            oc1.markdown(
                f'<div class="mq-stock-card {"mq-stock-bull" if unr>=0 else "mq-stock-bear"}">'
                f'<strong>{sym}</strong> ({row["sector"]} • {side} x{qty}) &nbsp;|&nbsp; '
                f'<span class="{u_cls}">₹{unr:+,.2f}</span><br/>'
                f'<span class="mq-tiny">LTP ₹{ltp:,.2f} • Entry ₹{ent:,.2f} • SL ₹{float(row["sl"]):,.2f} • TP ₹{float(row["target"]):,.2f}</span></div>',
                unsafe_allow_html=True,
            )
            if oc2.button("Close @ LTP", key=f"cls_{i}_{sym}", use_container_width=True):
                cb = charges.calculate_intraday_charges(ent, ltp, qty, side=side, slippage_rate=0.0002)
                jdf.loc[i, "status"] = "CLOSED"
                jdf.loc[i, "exit_price"] = round(ltp, 2)
                jdf.loc[i, "net_pnl"] = round(cb.net_pnl, 2)
                save_journal(jdf)
                st.toast(f"Closed {sym} Net P&L: ₹{cb.net_pnl:+,.2f}")
                st.rerun()

    with st.expander("📒 Closed Paper Trades & Journal", expanded=False):
        if closed_df.empty:
            st.caption("Abhi 0 closed trades hain.")
        else:
            st.dataframe(closed_df, use_container_width=True, hide_index=True)

    with st.expander("🧮 Quick MIS Charge Calculator (Angel One)", expanded=True):
        c1, c2, c3, c4 = st.columns(4)
        side_c = c1.selectbox("Side", ["LONG", "SHORT"])
        ent_c = c2.number_input("Entry (₹)", value=1000.0, min_value=1.0, step=1.0)
        ext_c = c3.number_input("Exit (₹)", value=1030.0, min_value=0.1, step=1.0)
        qty_c = c4.number_input("Qty", value=50, min_value=1, step=1)
        cb_c = charges.calculate_intraday_charges(ent_c, ext_c, int(qty_c), side=side_c, slippage_rate=0.0002)
        st.markdown(
            f'<div class="mq-card">Gross: <strong>₹{cb_c.gross_pnl:,.2f}</strong> | '
            f'Brok+Tax: <strong>₹{cb_c.statutory_and_brokerage:,.2f}</strong> | '
            f'Slip (0.02%): <strong>₹{cb_c.slippage_cost:,.2f}</strong> | '
            f'Net: <strong class="{"mq-pos" if cb_c.net_pnl>=0 else "mq-neg"}">₹{cb_c.net_pnl:,.2f}</strong> | '
            f'BE Move: <strong>{cb_c.breakeven_move_pct:.2f}%</strong></div>',
            unsafe_allow_html=True,
        )

# =====================================================================
# TAB 5: BRIEFING (Matched to Maddy AI 1-Minute Daily Briefing)
# =====================================================================
with tab_news:
    st.subheader("1-Minute Intraday Briefing — Nifty 50")
    if not scan_df.empty:
        sec_means = scan_df.groupby("Sector")["Day %"].mean().sort_values(ascending=False)
        top_sec, top_sec_v = sec_means.index[0], sec_means.iloc[0]
        bot_sec, bot_sec_v = sec_means.index[-1], sec_means.iloc[-1]
        strong_list = scan_df.sort_values("Day %", ascending=False).head(4)
        weak_list = scan_df.sort_values("Day %", ascending=True).head(4)

        st.markdown(
            f"""
            <div class="mq-card" style="margin-bottom:10px;">
              <div class="mq-label">Aaj Ka Market Summary (60 Seconds)</div>
              <div style="font-size:0.88rem;margin-top:6px;">
                • Overall Mood: <strong class="{'mq-pos' if nifty_lbl=='BULLISH' else ('mq-neg' if nifty_lbl=='BEARISH' else 'mq-warn')}">{nifty_lbl}</strong> (Nifty 50: ₹{nifty_info['close']:,.2f})<br/>
                • Market Breadth: <strong>{n_above}/{n_assets} ({breadth_pct:.1f}%)</strong> above 15m EMA20<br/>
                • Strongest Sector: <strong class="mq-pos">{top_sec} ({top_sec_v:+.2f}%)</strong> &nbsp;|&nbsp;
                  Weakest Sector: <strong class="mq-neg">{bot_sec} ({bot_sec_v:+.2f}%)</strong>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        bc1, bc2 = st.columns(2)
        with bc1:
            items_s = "".join(
                f"<li><strong>{r['Symbol']}</strong> ({r['Sector']}) — <span class='mq-pos'>{r['Day %']:+.2f}%</span> • RVOL {r['RVOL']:.2f}x</li>"
                for _, r in strong_list.iterrows()
            )
            st.markdown(f'<div class="mq-card"><div class="mq-label mq-pos">🟢 Kisko Dekhna Chahiye (Strongest)</div><ul style="font-size:0.84rem;margin:8px 0 0 16px;padding:0;">{items_s}</ul></div>', unsafe_allow_html=True)
        with bc2:
            items_w = "".join(
                f"<li><strong>{r['Symbol']}</strong> ({r['Sector']}) — <span class='mq-neg'>{r['Day %']:+.2f}%</span> • RVOL {r['RVOL']:.2f}x</li>"
                for _, r in weak_list.iterrows()
            )
            st.markdown(f'<div class="mq-card"><div class="mq-label mq-neg">🔴 Kisko Avoid Karna Chahiye (Weakest)</div><ul style="font-size:0.84rem;margin:8px 0 0 16px;padding:0;">{items_w}</ul></div>', unsafe_allow_html=True)
    else:
        st.info("Live market briefing load hone ke baad yahan dikhega.")

# =====================================================================
# TAB 6: AI (Matched to Maddy AI Co-Pilot Setup Card)
# =====================================================================
with tab_ai:
    st.subheader("Ask Maddy Intraday AI (Quant Co-Pilot)")
    api_key = ""
    try:
        api_key = st.secrets.get("GEMINI_API_KEY", "")
    except Exception:
        api_key = os.getenv("GEMINI_API_KEY", "")

    if not api_key:
        st.markdown(
            """
            <div class="mq-note">
              <strong>1-Minute Free Setup:</strong> Google AI Studio (<code>aistudio.google.com/apikey</code>) se free Gemini API key copy karke
              Streamlit <em>Manage app → ⋮ → Settings → Secrets</em> mein add karein:
              <pre style="margin-top:8px;color:#34D399;">GEMINI_API_KEY = "AIza..."</pre>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        q = st.text_input("Market, setup, ya risk rule ke baare mein poochhein:")
        if q:
            st.info(f"Live context ready: Nifty {nifty_lbl}, {len(signals)} Gap & Go signal(s), {len(open_df)} open paper trade(s).")
