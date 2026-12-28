"""Institutional Intraday Risk Gate & Hard Safety Locks.

READ_ONLY = True enforces paper-only operation with zero live broker order execution.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import datetime, time
from typing import Dict, List, Optional, Tuple

from charges import DEFAULT_SLIPPAGE_RATE, Side, calculate_intraday_charges

# Hard safety locks
READ_ONLY = True
ALLOW_FNO = False
ENTRY_START_TIME = time(9, 30)
ENTRY_END_TIME = time(14, 30)
SQUARE_OFF_TIME = time(15, 15)

# Default sector map for liquid NSE intraday watchlist (simplified correlation guard)
WATCHLIST_SECTORS: Dict[str, str] = {
    "RELIANCE": "ENERGY",
    "TCS": "IT",
    "INFY": "IT",
    "HDFCBANK": "BANKING",
    "ICICIBANK": "BANKING",
    "SBIN": "BANKING",
    "TATAMOTORS": "AUTO",
    "HAL": "DEFENCE",
    "LT": "INFRA",
    "SUNPHARMA": "PHARMA",
}


@dataclass(frozen=True)
class RiskConfig:
    capital: float = 100000.0
    max_risk_per_trade_pct: float = 1.0      # 1.0% per trade (Rs.1,000 x 2 = Rs.2,000/day)
    daily_loss_limit_pct: float = 2.0        # -2.0% daily loss kill-switch
    max_trades_per_day: int = 2
    max_open_per_sector: int = 1
    min_rr: float = 1.5
    min_sl_pct: float = 0.60                 # floor to avoid cost/slippage eating RR
    max_sl_pct: float = 2.00                 # Gap & Go verified SL width (2.0%)
    breakeven_trigger_r: float = 1.0         # move SL to BE + cost at +1.0R
    max_position_value_pct: float = 100.0    # 1x cash default (no forced leverage)
    slippage_rate: float = DEFAULT_SLIPPAGE_RATE


@dataclass(frozen=True)
class RiskDecision:
    approved: bool
    reason: str
    qty: int = 0
    position_value: float = 0.0
    risk_amount: float = 0.0
    sl_pct: float = 0.0
    gross_rr: float = 0.0
    net_rr: float = 0.0
    est_roundtrip_cost: float = 0.0
    sector: str = "UNKNOWN"
    warnings: List[str] = field(default_factory=list)


def _is_finite_positive(val: object) -> bool:
    if not isinstance(val, (int, float)) or isinstance(val, bool):
        return False
    f = float(val)
    return math.isfinite(f) and f > 0


def _is_finite(val: object) -> bool:
    if not isinstance(val, (int, float)) or isinstance(val, bool):
        return False
    return math.isfinite(float(val))


def is_entry_window_open(now_ist: datetime) -> bool:
    """Return True strictly within 09:30 AM - 02:30 PM IST (inclusive)."""
    t = now_ist.time()
    return ENTRY_START_TIME <= t <= ENTRY_END_TIME


def is_square_off_time(now_ist: datetime) -> bool:
    """Return True at or after 03:15 PM IST."""
    return now_ist.time() >= SQUARE_OFF_TIME


def get_symbol_sector(symbol: str) -> str:
    clean = symbol.upper().replace(".NS", "").replace("-EQ", "").strip()
    return WATCHLIST_SECTORS.get(clean, "OTHER")


def evaluate_trade_risk(
    symbol: str,
    side: Side,
    entry_price: float,
    stop_loss: float,
    target: float,
    now_ist: datetime,
    trades_taken_today: int,
    daily_pnl_net: float,
    open_symbols: Optional[List[str]] = None,
    config: RiskConfig = RiskConfig(),
) -> RiskDecision:
    """Validate an intraday trade setup against all hard safety and risk limits."""
    open_symbols = open_symbols or []
    sector = get_symbol_sector(symbol)

    # 1. NaN / Inf / positivity guards
    if not (
        _is_finite_positive(entry_price)
        and _is_finite_positive(stop_loss)
        and _is_finite_positive(target)
        and _is_finite_positive(config.capital)
        and _is_finite(daily_pnl_net)
    ):
        return RiskDecision(
            approved=False,
            reason="BLOCKED: Invalid NaN/Inf or non-positive price/capital input",
            sector=sector,
        )

    if side not in ("LONG", "SHORT"):
        return RiskDecision(approved=False, reason=f"BLOCKED: Invalid side {side}", sector=sector)

    # 2. Time window & square-off lock
    if is_square_off_time(now_ist):
        return RiskDecision(
            approved=False,
            reason="BLOCKED: Past 3:15 PM IST hard square-off time",
            sector=sector,
        )
    if not is_entry_window_open(now_ist):
        return RiskDecision(
            approved=False,
            reason="BLOCKED: Outside 9:30 AM - 2:30 PM IST entry window",
            sector=sector,
        )

    # 3. Daily trade cap
    if trades_taken_today >= config.max_trades_per_day:
        return RiskDecision(
            approved=False,
            reason=f"BLOCKED: Max daily trades reached ({trades_taken_today}/{config.max_trades_per_day})",
            sector=sector,
        )

    # 4. Daily loss kill-switch (-2.0%)
    kill_switch_amount = -(config.capital * config.daily_loss_limit_pct / 100.0)
    if daily_pnl_net <= kill_switch_amount:
        return RiskDecision(
            approved=False,
            reason=f"BLOCKED: Daily loss kill-switch hit ({daily_pnl_net:.2f} <= {kill_switch_amount:.2f})",
            sector=sector,
        )

    # 5. Duplicate symbol & sector concentration guard
    clean_sym = symbol.upper().replace(".NS", "").replace("-EQ", "").strip()
    clean_open = [s.upper().replace(".NS", "").replace("-EQ", "").strip() for s in open_symbols]
    if clean_sym in clean_open:
        return RiskDecision(
            approved=False,
            reason=f"BLOCKED: {clean_sym} already has an open intraday position",
            sector=sector,
        )
    same_sector_open = [s for s in clean_open if get_symbol_sector(s) == sector]
    if sector != "OTHER" and len(same_sector_open) >= config.max_open_per_sector:
        return RiskDecision(
            approved=False,
            reason=f"BLOCKED: Sector cap reached for {sector} (open: {', '.join(same_sector_open)})",
            sector=sector,
        )

    # 6. Direction vs SL/TP geometry
    if side == "LONG":
        risk_per_share = entry_price - stop_loss
        reward_per_share = target - entry_price
    else:
        risk_per_share = stop_loss - entry_price
        reward_per_share = entry_price - target

    if risk_per_share <= 0 or reward_per_share <= 0:
        return RiskDecision(
            approved=False,
            reason=f"BLOCKED: Invalid {side} SL/TP levels (entry={entry_price}, sl={stop_loss}, tp={target})",
            sector=sector,
        )

    # 7. SL% floor & ceiling
    sl_pct = (risk_per_share / entry_price) * 100.0
    if sl_pct + 0.005 < config.min_sl_pct:
        return RiskDecision(
            approved=False,
            reason=f"BLOCKED: SL too tight ({sl_pct:.2f}% < {config.min_sl_pct:.2f}% floor; MIS costs hurt RR)",
            sl_pct=round(sl_pct, 3),
            sector=sector,
        )
    if sl_pct > config.max_sl_pct:
        return RiskDecision(
            approved=False,
            reason=f"BLOCKED: SL too wide ({sl_pct:.2f}% > {config.max_sl_pct:.2f}% ceiling)",
            sl_pct=round(sl_pct, 3),
            sector=sector,
        )

    # 8. Risk-Reward check
    gross_rr = reward_per_share / risk_per_share
    if gross_rr + 0.005 < config.min_rr:
        return RiskDecision(
            approved=False,
            reason=f"BLOCKED: Gross RR {gross_rr:.2f} below min {config.min_rr:.2f}",
            sl_pct=round(sl_pct, 3),
            gross_rr=round(gross_rr, 2),
            sector=sector,
        )

    # 9. Position sizing (floor to whole shares, cap by max_position_value_pct)
    max_risk_rupees = config.capital * (config.max_risk_per_trade_pct / 100.0)
    max_pos_value = config.capital * (config.max_position_value_pct / 100.0)

    qty_by_risk = int(math.floor(max_risk_rupees / risk_per_share))
    qty_by_cap = int(math.floor(max_pos_value / entry_price))
    qty = min(qty_by_risk, qty_by_cap)

    if qty <= 0:
        return RiskDecision(
            approved=False,
            reason="BLOCKED: Position size rounds to 0 shares for given capital/risk",
            sl_pct=round(sl_pct, 3),
            gross_rr=round(gross_rr, 2),
            sector=sector,
        )

    # 10. Net-of-MIS-cost RR sanity check
    tp_charges = calculate_intraday_charges(
        entry_price=entry_price,
        exit_price=target,
        qty=qty,
        side=side,
        slippage_rate=config.slippage_rate,
    )
    sl_charges = calculate_intraday_charges(
        entry_price=entry_price,
        exit_price=stop_loss,
        qty=qty,
        side=side,
        slippage_rate=config.slippage_rate,
    )
    net_reward = tp_charges.net_pnl
    net_risk = abs(sl_charges.net_pnl)
    net_rr = (net_reward / net_risk) if net_risk > 0 else 0.0

    warnings: List[str] = []
    if net_rr < 1.5:
        warnings.append(f"Net RR after MIS costs/slippage is {net_rr:.2f} (gross {gross_rr:.2f})")

    return RiskDecision(
        approved=True,
        reason="APPROVED",
        qty=qty,
        position_value=round(qty * entry_price, 2),
        risk_amount=round(qty * risk_per_share, 2),
        sl_pct=round(sl_pct, 3),
        gross_rr=round(gross_rr, 2),
        net_rr=round(net_rr, 2),
        est_roundtrip_cost=round(tp_charges.total_cost, 2),
        sector=sector,
        warnings=warnings,
    )


def compute_breakeven_sl(
    side: Side,
    entry_price: float,
    initial_sl: float,
    current_price: float,
    qty: int,
    trigger_r: float = 1.0,
    slippage_rate: float = DEFAULT_SLIPPAGE_RATE,
) -> Tuple[bool, float]:
    """Return (should_trail, new_sl) moving SL to entry + cost buffer at +trigger_r."""
    if not (
        _is_finite_positive(entry_price)
        and _is_finite_positive(initial_sl)
        and _is_finite_positive(current_price)
        and qty > 0
    ):
        return False, initial_sl

    cost_breakdown = calculate_intraday_charges(
        entry_price=entry_price,
        exit_price=entry_price,
        qty=qty,
        side=side,
        slippage_rate=slippage_rate,
    )
    cost_per_share = cost_breakdown.total_cost / qty

    if side == "LONG":
        risk_per_share = entry_price - initial_sl
        if risk_per_share <= 0:
            return False, initial_sl
        if current_price >= entry_price + (trigger_r * risk_per_share):
            new_sl = round(entry_price + cost_per_share, 2)
            return new_sl > initial_sl, max(initial_sl, new_sl)
    else:
        risk_per_share = initial_sl - entry_price
        if risk_per_share <= 0:
            return False, initial_sl
        if current_price <= entry_price - (trigger_r * risk_per_share):
            new_sl = round(entry_price - cost_per_share, 2)
            return new_sl < initial_sl, min(initial_sl, new_sl)

    return False, initial_sl
