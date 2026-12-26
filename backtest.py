"""Intraday bar-by-bar backtest engine for Maddy Intraday AI.

Rules enforced:
- Worst-case same-bar ordering: if both SL and TP hit in one 5m candle, SL ALWAYS wins.
- Break-even trail: moves SL to entry + cost buffer once +1.0R favorable move hits.
- Hard 3:15 PM IST forced square-off (zero overnight carry).
- Exact NSE Intraday MIS charges + slippage via charges.py.
- Separate LONG / SHORT / OVERALL performance reporting.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime
from typing import Dict, List, Optional

import pandas as pd

from charges import Side, calculate_intraday_charges
from intraday_scanner import ScannerConfig, scan_latest_orb_retest
from risk import RiskConfig, compute_breakeven_sl, evaluate_trade_risk, is_square_off_time


@dataclass(frozen=True)
class BacktestTrade:
    symbol: str
    side: Side
    entry_time: datetime
    exit_time: datetime
    entry_price: float
    exit_price: float
    initial_sl: float
    final_sl: float
    target: float
    qty: int
    exit_reason: str        # "SL", "TP", "BE_SL", "SQUARE_OFF_315"
    gross_pnl: float
    brokerage_and_taxes: float
    slippage_cost: float
    total_cost: float
    net_pnl: float
    r_multiple_net: float


@dataclass(frozen=True)
class SideStats:
    trades: int
    wins: int
    losses: int
    win_rate_pct: float
    gross_pnl: float
    total_cost: float
    net_pnl: float
    profit_factor: float
    avg_net_pnl: float
    max_drawdown: float


@dataclass(frozen=True)
class BacktestReport:
    symbol: str
    trades: List[BacktestTrade]
    overall: SideStats
    long_stats: SideStats
    short_stats: SideStats
    ending_capital: float

    def to_dataframe(self) -> pd.DataFrame:
        if not self.trades:
            return pd.DataFrame()
        return pd.DataFrame([asdict(t) for t in self.trades])


def _compute_stats(trades: List[BacktestTrade]) -> SideStats:
    if not trades:
        return SideStats(0, 0, 0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)

    wins = sum(1 for t in trades if t.net_pnl > 0)
    losses = sum(1 for t in trades if t.net_pnl <= 0)
    gross_pnl = sum(t.gross_pnl for t in trades)
    total_cost = sum(t.total_cost for t in trades)
    net_pnl = sum(t.net_pnl for t in trades)

    gross_profit = sum(t.net_pnl for t in trades if t.net_pnl > 0)
    gross_loss = abs(sum(t.net_pnl for t in trades if t.net_pnl < 0))
    pf = (gross_profit / gross_loss) if gross_loss > 0 else (999.0 if gross_profit > 0 else 0.0)

    equity_curve = 0.0
    peak = 0.0
    max_dd = 0.0
    for t in trades:
        equity_curve += t.net_pnl
        if equity_curve > peak:
            peak = equity_curve
        dd = peak - equity_curve
        if dd > max_dd:
            max_dd = dd

    n = len(trades)
    return SideStats(
        trades=n,
        wins=wins,
        losses=losses,
        win_rate_pct=round((wins / n) * 100.0, 2),
        gross_pnl=round(gross_pnl, 2),
        total_cost=round(total_cost, 2),
        net_pnl=round(net_pnl, 2),
        profit_factor=round(pf, 2),
        avg_net_pnl=round(net_pnl / n, 2),
        max_drawdown=round(max_dd, 2),
    )


def _check_exit_worst_case(
    side: Side,
    bar: pd.Series,
    active_sl: float,
    target: float,
    bar_ts: datetime,
    is_trailed: bool,
) -> Optional[tuple[float, str]]:
    high = float(bar["High"])
    low = float(bar["Low"])
    close = float(bar["Close"])

    if side == "LONG":
        sl_hit = low <= active_sl
        tp_hit = high >= target
        # Worst-case: if both hit in same candle, SL ALWAYS triggers first
        if sl_hit:
            return active_sl, ("BE_SL" if is_trailed else "SL")
        if tp_hit:
            return target, "TP"
    else:
        sl_hit = high >= active_sl
        tp_hit = low <= target
        if sl_hit:
            return active_sl, ("BE_SL" if is_trailed else "SL")
        if tp_hit:
            return target, "TP"

    if is_square_off_time(bar_ts):
        return close, "SQUARE_OFF_315"

    return None


def run_single_symbol_backtest(
    symbol: str,
    stock_df: pd.DataFrame,
    nifty_df: Optional[pd.DataFrame] = None,
    risk_cfg: RiskConfig = RiskConfig(),
    scanner_cfg: ScannerConfig = ScannerConfig(),
) -> BacktestReport:
    """Run strict intraday bar-by-bar MIS backtest on a single symbol."""
    if stock_df is None or stock_df.empty:
        empty = _compute_stats([])
        return BacktestReport(symbol, [], empty, empty, empty, risk_cfg.capital)

    df = stock_df.sort_index()
    trades: List[BacktestTrade] = []
    capital = risk_cfg.capital

    # Per-day state
    current_day = None
    trades_today = 0
    daily_pnl_net = 0.0
    active_pos: Optional[Dict] = None

    for i in range(10, len(df)):
        bar = df.iloc[i]
        bar_ts = df.index[i].to_pydatetime()
        bar_day = bar_ts.date()

        # Reset daily counters at new session start
        if current_day != bar_day:
            current_day = bar_day
            trades_today = 0
            daily_pnl_net = 0.0
            active_pos = None

        # Manage open position first
        if active_pos is not None:
            exit_info = _check_exit_worst_case(
                side=active_pos["side"],
                bar=bar,
                active_sl=active_pos["active_sl"],
                target=active_pos["target"],
                bar_ts=bar_ts,
                is_trailed=active_pos["is_trailed"],
            )
            if exit_info is not None:
                exit_price, reason = exit_info
                chg = calculate_intraday_charges(
                    entry_price=active_pos["entry_price"],
                    exit_price=exit_price,
                    qty=active_pos["qty"],
                    side=active_pos["side"],
                    slippage_rate=risk_cfg.slippage_rate,
                )
                initial_risk = active_pos["risk_amount"]
                r_mult = (chg.net_pnl / initial_risk) if initial_risk > 0 else 0.0

                trades.append(
                    BacktestTrade(
                        symbol=symbol,
                        side=active_pos["side"],
                        entry_time=active_pos["entry_time"],
                        exit_time=bar_ts,
                        entry_price=active_pos["entry_price"],
                        exit_price=round(exit_price, 2),
                        initial_sl=active_pos["initial_sl"],
                        final_sl=active_pos["active_sl"],
                        target=active_pos["target"],
                        qty=active_pos["qty"],
                        exit_reason=reason,
                        gross_pnl=chg.gross_pnl,
                        brokerage_and_taxes=chg.statutory_and_brokerage,
                        slippage_cost=chg.slippage_cost,
                        total_cost=chg.total_cost,
                        net_pnl=chg.net_pnl,
                        r_multiple_net=round(r_mult, 2),
                    )
                )
                daily_pnl_net += chg.net_pnl
                capital += chg.net_pnl
                active_pos = None
                continue

            # Otherwise check +1.0R Break-Even trail using favorable candle extreme
            check_price = float(bar["High"]) if active_pos["side"] == "LONG" else float(bar["Low"])
            moved, new_sl = compute_breakeven_sl(
                side=active_pos["side"],
                entry_price=active_pos["entry_price"],
                initial_sl=active_pos["initial_sl"],
                current_price=check_price,
                qty=active_pos["qty"],
                trigger_r=risk_cfg.breakeven_trigger_r,
                slippage_rate=risk_cfg.slippage_rate,
            )
            if moved:
                active_pos["active_sl"] = new_sl
                active_pos["is_trailed"] = True
            continue

        # Flat -> scan for new signal on bars up to i (no look-ahead)
        window_df = df.iloc[: i + 1]
        sig = scan_latest_orb_retest(symbol=symbol, stock_df=window_df, nifty_df=nifty_df, cfg=scanner_cfg)
        if sig is None:
            continue

        day_risk_cfg = RiskConfig(
            capital=max(1.0, capital),
            max_risk_per_trade_pct=risk_cfg.max_risk_per_trade_pct,
            daily_loss_limit_pct=risk_cfg.daily_loss_limit_pct,
            max_trades_per_day=risk_cfg.max_trades_per_day,
            max_open_per_sector=risk_cfg.max_open_per_sector,
            min_rr=risk_cfg.min_rr,
            min_sl_pct=risk_cfg.min_sl_pct,
            max_sl_pct=risk_cfg.max_sl_pct,
            breakeven_trigger_r=risk_cfg.breakeven_trigger_r,
            max_position_value_pct=risk_cfg.max_position_value_pct,
            slippage_rate=risk_cfg.slippage_rate,
        )
        decision = evaluate_trade_risk(
            symbol=symbol,
            side=sig.side,
            entry_price=sig.entry_price,
            stop_loss=sig.stop_loss,
            target=sig.target,
            now_ist=bar_ts,
            trades_taken_today=trades_today,
            daily_pnl_net=daily_pnl_net,
            open_symbols=[],
            config=day_risk_cfg,
        )
        if not decision.approved:
            continue

        trades_today += 1
        active_pos = {
            "side": sig.side,
            "entry_time": bar_ts,
            "entry_price": sig.entry_price,
            "initial_sl": sig.stop_loss,
            "active_sl": sig.stop_loss,
            "target": sig.target,
            "qty": decision.qty,
            "risk_amount": decision.risk_amount,
            "is_trailed": False,
        }

    long_trades = [t for t in trades if t.side == "LONG"]
    short_trades = [t for t in trades if t.side == "SHORT"]

    return BacktestReport(
        symbol=symbol,
        trades=trades,
        overall=_compute_stats(trades),
        long_stats=_compute_stats(long_trades),
        short_stats=_compute_stats(short_trades),
        ending_capital=round(capital, 2),
    )
