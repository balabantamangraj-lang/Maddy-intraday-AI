"""Exact NSE Intraday Equity (MIS) brokerage, statutory taxes, and slippage calculator.

Zero DP charges apply for intraday MIS positions.
STT applies strictly on the SELL leg (exit for LONG, entry for SHORT).
Stamp duty applies strictly on the BUY leg (entry for LONG, exit for SHORT).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

Side = Literal["LONG", "SHORT"]

# Current NSE Intraday Equity statutory rates (decimal ratios)
DEFAULT_BROKERAGE_RATE = 0.0003      # Angel One: 0.03% per executed order
DEFAULT_BROKERAGE_CAP = 20.0         # Angel One: max Rs. 20 per executed order
STT_SELL_RATE = 0.00025              # 0.025% on sell-side turnover (intraday equity)
NSE_TXN_CHARGE_RATE = 0.0000297      # 0.00297% on total turnover
SEBI_FEE_RATE = 0.000001             # Rs. 10 per crore (0.0001%) on total turnover
STAMP_DUTY_BUY_RATE = 0.00003        # 0.003% on buy-side turnover
GST_RATE = 0.18                      # 18% on (brokerage + exchange txn + SEBI fee)
DEFAULT_SLIPPAGE_RATE = 0.0005       # 0.05% per side buffer


@dataclass(frozen=True)
class ChargeBreakdown:
    side: Side
    qty: int
    entry_price: float
    exit_price: float
    buy_value: float
    sell_value: float
    turnover: float
    gross_pnl: float
    brokerage: float
    stt: float
    exchange_txn_charge: float
    sebi_fee: float
    stamp_duty: float
    gst: float
    dp_charge: float
    statutory_and_brokerage: float
    slippage_cost: float
    total_cost: float
    net_pnl: float
    cost_pct_of_entry: float
    breakeven_move_pct: float


def _validate_positive_finite(name: str, value: float) -> float:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise ValueError(f"{name} must be a number, got {type(value).__name__}")
    val = float(value)
    if not math.isfinite(val) or val <= 0:
        raise ValueError(f"{name} must be finite and > 0, got {value}")
    return val


def _calc_leg_brokerage(leg_value: float, rate: float, cap: float) -> float:
    if rate <= 0 or cap <= 0:
        return 0.0
    return min(leg_value * rate, cap)


def calculate_intraday_charges(
    entry_price: float,
    exit_price: float,
    qty: int,
    side: Side = "LONG",
    brokerage_rate: float = DEFAULT_BROKERAGE_RATE,
    brokerage_cap: float = DEFAULT_BROKERAGE_CAP,
    slippage_rate: float = DEFAULT_SLIPPAGE_RATE,
) -> ChargeBreakdown:
    """Calculate exact NSE Intraday MIS charges and net P&L for LONG or SHORT trade."""
    entry_p = _validate_positive_finite("entry_price", entry_price)
    exit_p = _validate_positive_finite("exit_price", exit_price)
    if not isinstance(qty, int) or isinstance(qty, bool) or qty <= 0:
        raise ValueError(f"qty must be a positive integer, got {qty}")
    if side not in ("LONG", "SHORT"):
        raise ValueError(f"side must be 'LONG' or 'SHORT', got {side}")
    if not math.isfinite(slippage_rate) or slippage_rate < 0:
        raise ValueError(f"slippage_rate must be finite and >= 0, got {slippage_rate}")

    entry_val = entry_p * qty
    exit_val = exit_p * qty

    if side == "LONG":
        buy_value = entry_val
        sell_value = exit_val
        gross_pnl = sell_value - buy_value
    else:
        sell_value = entry_val
        buy_value = exit_val
        gross_pnl = sell_value - buy_value

    turnover = buy_value + sell_value

    # Brokerage computed per executed leg
    brokerage = _calc_leg_brokerage(buy_value, brokerage_rate, brokerage_cap) + (
        _calc_leg_brokerage(sell_value, brokerage_rate, brokerage_cap)
    )
    stt = sell_value * STT_SELL_RATE
    exchange_txn_charge = turnover * NSE_TXN_CHARGE_RATE
    sebi_fee = turnover * SEBI_FEE_RATE
    stamp_duty = buy_value * STAMP_DUTY_BUY_RATE
    gst = (brokerage + exchange_txn_charge + sebi_fee) * GST_RATE
    dp_charge = 0.0

    statutory_and_brokerage = (
        brokerage + stt + exchange_txn_charge + sebi_fee + stamp_duty + gst + dp_charge
    )
    slippage_cost = turnover * slippage_rate
    total_cost = statutory_and_brokerage + slippage_cost
    net_pnl = gross_pnl - total_cost

    cost_pct_of_entry = (total_cost / entry_val) * 100.0 if entry_val > 0 else 0.0

    return ChargeBreakdown(
        side=side,
        qty=qty,
        entry_price=round(entry_p, 4),
        exit_price=round(exit_p, 4),
        buy_value=round(buy_value, 2),
        sell_value=round(sell_value, 2),
        turnover=round(turnover, 2),
        gross_pnl=round(gross_pnl, 2),
        brokerage=round(brokerage, 2),
        stt=round(stt, 2),
        exchange_txn_charge=round(exchange_txn_charge, 2),
        sebi_fee=round(sebi_fee, 2),
        stamp_duty=round(stamp_duty, 2),
        gst=round(gst, 2),
        dp_charge=dp_charge,
        statutory_and_brokerage=round(statutory_and_brokerage, 2),
        slippage_cost=round(slippage_cost, 2),
        total_cost=round(total_cost, 2),
        net_pnl=round(net_pnl, 2),
        cost_pct_of_entry=round(cost_pct_of_entry, 4),
        breakeven_move_pct=round(cost_pct_of_entry, 4),
    )


def estimate_roundtrip_cost_per_share(
    price: float,
    qty: int,
    side: Side = "LONG",
    slippage_rate: float = DEFAULT_SLIPPAGE_RATE,
) -> float:
    """Estimate flat-price round-trip cost per share (for break-even SL buffer)."""
    breakdown = calculate_intraday_charges(
        entry_price=price,
        exit_price=price,
        qty=qty,
        side=side,
        slippage_rate=slippage_rate,
    )
    return breakdown.total_cost / qty
