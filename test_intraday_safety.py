"""Phase 1 unit tests for Maddy Intraday AI safety locks, MIS charges, and scanner."""

from __future__ import annotations

import math
import unittest
from datetime import datetime

import pandas as pd

from charges import calculate_intraday_charges
from intraday_scanner import get_nifty_trend, scan_latest_orb_retest
from risk import (
    ALLOW_FNO,
    READ_ONLY,
    RiskConfig,
    compute_breakeven_sl,
    evaluate_trade_risk,
    is_entry_window_open,
    is_square_off_time,
)


def _make_intraday_df(
    bars: list[tuple[str, float, float, float, float, float]],
) -> pd.DataFrame:
    """Build a 5-min OHLCV DataFrame from (timestamp_str, O, H, L, C, V) tuples."""
    idx = pd.to_datetime([b[0] for b in bars])
    return pd.DataFrame(
        {
            "Open": [b[1] for b in bars],
            "High": [b[2] for b in bars],
            "Low": [b[3] for b in bars],
            "Close": [b[4] for b in bars],
            "Volume": [b[5] for b in bars],
        },
        index=idx,
    )


class TestHardSafetyLocks(unittest.TestCase):
    def test_paper_only_and_no_fno(self) -> None:
        self.assertTrue(READ_ONLY)
        self.assertFalse(ALLOW_FNO)

    def test_time_window_and_square_off(self) -> None:
        self.assertFalse(is_entry_window_open(datetime(2026, 12, 28, 9, 15)))
        self.assertFalse(is_entry_window_open(datetime(2026, 12, 28, 9, 29)))
        self.assertTrue(is_entry_window_open(datetime(2026, 12, 28, 9, 30)))
        self.assertTrue(is_entry_window_open(datetime(2026, 12, 28, 14, 30)))
        self.assertFalse(is_entry_window_open(datetime(2026, 12, 28, 14, 31)))

        self.assertFalse(is_square_off_time(datetime(2026, 12, 28, 15, 14)))
        self.assertTrue(is_square_off_time(datetime(2026, 12, 28, 15, 15)))
        self.assertTrue(is_square_off_time(datetime(2026, 12, 28, 15, 20)))


class TestCharges(unittest.TestCase):
    def test_long_zero_dp_and_exact_components(self) -> None:
        res = calculate_intraday_charges(entry_price=1000.0, exit_price=1020.0, qty=10, side="LONG")
        self.assertEqual(res.dp_charge, 0.0)
        self.assertAlmostEqual(res.buy_value, 10000.0, places=2)
        self.assertAlmostEqual(res.sell_value, 10200.0, places=2)
        self.assertAlmostEqual(res.gross_pnl, 200.0, places=2)
        # Brokerage: 0.03% of 10000 = 3.00; 0.03% of 10200 = 3.06 -> 6.06
        self.assertAlmostEqual(res.brokerage, 6.06, places=2)
        # STT: 0.025% on sell value only
        self.assertAlmostEqual(res.stt, round(10200.0 * 0.00025, 2), places=2)
        # Stamp duty: 0.003% on buy value only
        self.assertAlmostEqual(res.stamp_duty, round(10000.0 * 0.00003, 2), places=2)
        # Slippage: 0.05% on total turnover (20200)
        self.assertAlmostEqual(res.slippage_cost, 10.10, places=2)
        self.assertLess(res.net_pnl, res.gross_pnl)

    def test_short_symmetry_and_brokerage_cap(self) -> None:
        # Large trade hits Rs. 20 cap per leg -> Rs. 40 total brokerage
        res = calculate_intraday_charges(entry_price=2000.0, exit_price=1960.0, qty=100, side="SHORT")
        self.assertAlmostEqual(res.brokerage, 40.0, places=2)
        self.assertAlmostEqual(res.sell_value, 200000.0, places=2)
        self.assertAlmostEqual(res.buy_value, 196000.0, places=2)
        self.assertAlmostEqual(res.gross_pnl, 4000.0, places=2)
        self.assertAlmostEqual(res.stt, 50.0, places=2)
        self.assertAlmostEqual(res.stamp_duty, 5.88, places=2)

    def test_invalid_inputs_raise(self) -> None:
        with self.assertRaises(ValueError):
            calculate_intraday_charges(math.nan, 100.0, 10, "LONG")
        with self.assertRaises(ValueError):
            calculate_intraday_charges(100.0, 100.0, 0, "LONG")


class TestRiskGate(unittest.TestCase):
    def setUp(self) -> None:
        self.cfg = RiskConfig(capital=50000.0)
        self.ok_time = datetime(2026, 12, 28, 10, 15)

    def test_nan_guard(self) -> None:
        dec = evaluate_trade_risk("RELIANCE", "LONG", math.nan, 990.0, 1020.0, self.ok_time, 0, 0.0, config=self.cfg)
        self.assertFalse(dec.approved)
        self.assertIn("NaN/Inf", dec.reason)

    def test_daily_loss_kill_switch(self) -> None:
        # 2% of 50,000 = -1,000
        dec = evaluate_trade_risk("RELIANCE", "LONG", 1000.0, 992.0, 1016.0, self.ok_time, 1, -1000.0, config=self.cfg)
        self.assertFalse(dec.approved)
        self.assertIn("kill-switch", dec.reason)

    def test_max_trades_cap(self) -> None:
        dec = evaluate_trade_risk("RELIANCE", "LONG", 1000.0, 992.0, 1016.0, self.ok_time, 3, 200.0, config=self.cfg)
        self.assertFalse(dec.approved)
        self.assertIn("Max daily trades", dec.reason)

    def test_sector_cap_blocks_second_bank(self) -> None:
        dec = evaluate_trade_risk(
            "ICICIBANK", "LONG", 1000.0, 992.0, 1016.0, self.ok_time, 1, 0.0,
            open_symbols=["HDFCBANK"], config=self.cfg,
        )
        self.assertFalse(dec.approved)
        self.assertIn("BANKING", dec.reason)

    def test_sl_floor_and_ceiling(self) -> None:
        # 0.3% SL < 0.6% floor
        tight = evaluate_trade_risk("TCS", "LONG", 1000.0, 997.0, 1006.0, self.ok_time, 0, 0.0, config=self.cfg)
        self.assertFalse(tight.approved)
        self.assertIn("too tight", tight.reason)

        # 2.0% SL > 1.5% ceiling
        wide = evaluate_trade_risk("TCS", "LONG", 1000.0, 980.0, 1040.0, self.ok_time, 0, 0.0, config=self.cfg)
        self.assertFalse(wide.approved)
        self.assertIn("too wide", wide.reason)

    def test_approved_long_and_breakeven_trail(self) -> None:
        dec = evaluate_trade_risk("RELIANCE", "LONG", 1000.0, 992.0, 1016.0, self.ok_time, 0, 0.0, config=self.cfg)
        self.assertTrue(dec.approved)
        self.assertGreater(dec.qty, 0)
        self.assertAlmostEqual(dec.gross_rr, 2.0, places=2)

        # At +1.0R (1008), SL should trail to entry + cost buffer
        moved, new_sl = compute_breakeven_sl("LONG", 1000.0, 992.0, 1008.5, dec.qty)
        self.assertTrue(moved)
        self.assertGreater(new_sl, 1000.0)


class TestScanner(unittest.TestCase):
    def _build_base_bars(self, start_price: float = 1000.0) -> list[tuple[str, float, float, float, float, float]]:
        # Previous day warm-up bars for 20-bar volume baseline and gap check
        bars = []
        for i in range(10):
            ts = f"2026-12-27 14:{i * 5:02d}"
            bars.append((ts, start_price, start_price + 2, start_price - 2, start_price, 1000.0))
        return bars

    def test_long_orb_retest_signal(self) -> None:
        bars = self._build_base_bars(1000.0)
        # ORB 09:15-09:30 -> High = 1005, Low = 995
        bars += [
            ("2026-12-28 09:15", 1000.0, 1004.0, 995.0, 1001.0, 1000.0),
            ("2026-12-28 09:20", 1001.0, 1005.0, 998.0, 1002.0, 1000.0),
            ("2026-12-28 09:25", 1002.0, 1004.0, 999.0, 1003.0, 1000.0),
            # 09:30 strong breakout above 1005 with 2.2x volume
            ("2026-12-28 09:30", 1003.0, 1012.0, 1002.5, 1011.0, 2200.0),
            # 09:35 bullish retest touching 1005.5 (within 0.15% of 1005) and closing green at 1010
            ("2026-12-28 09:35", 1008.0, 1011.5, 1005.5, 1010.0, 1200.0),
        ]
        stock_df = _make_intraday_df(bars)
        nifty_df = _make_intraday_df([
            ("2026-12-28 09:15", 24000, 24020, 23990, 24010, 0),
            ("2026-12-28 09:20", 24010, 24030, 24005, 24025, 0),
            ("2026-12-28 09:25", 24025, 24045, 24020, 24040, 0),
            ("2026-12-28 09:30", 24040, 24060, 24035, 24055, 0),
            ("2026-12-28 09:35", 24055, 24075, 24050, 24070, 0),
        ])
        self.assertEqual(get_nifty_trend(nifty_df), "BULLISH")
        sig = scan_latest_orb_retest("RELIANCE", stock_df, nifty_df)
        self.assertIsNotNone(sig)
        self.assertEqual(sig.side, "LONG")
        self.assertGreater(sig.target, sig.entry_price)
        self.assertLess(sig.stop_loss, sig.entry_price)

    def test_short_orb_retest_signal(self) -> None:
        bars = self._build_base_bars(1000.0)
        # ORB 09:15-09:30 -> High = 1005, Low = 995
        bars += [
            ("2026-12-28 09:15", 1000.0, 1005.0, 996.0, 999.0, 1000.0),
            ("2026-12-28 09:20", 999.0, 1002.0, 995.0, 998.0, 1000.0),
            ("2026-12-28 09:25", 998.0, 1001.0, 996.0, 997.0, 1000.0),
            # 09:30 strong breakdown below 995 with 2.2x volume
            ("2026-12-28 09:30", 997.0, 997.5, 988.0, 989.0, 2200.0),
            # 09:35 bearish retest touching 994.5 and closing red at 990
            ("2026-12-28 09:35", 992.0, 994.5, 988.5, 990.0, 1200.0),
        ]
        stock_df = _make_intraday_df(bars)
        nifty_df = _make_intraday_df([
            ("2026-12-28 09:15", 24000, 24010, 23980, 23990, 0),
            ("2026-12-28 09:20", 23990, 23995, 23970, 23975, 0),
            ("2026-12-28 09:25", 23975, 23980, 23955, 23960, 0),
            ("2026-12-28 09:30", 23960, 23965, 23940, 23945, 0),
            ("2026-12-28 09:35", 23945, 23950, 23925, 23930, 0),
        ])
        self.assertEqual(get_nifty_trend(nifty_df), "BEARISH")
        sig = scan_latest_orb_retest("TCS", stock_df, nifty_df)
        self.assertIsNotNone(sig)
        self.assertEqual(sig.side, "SHORT")
        self.assertLess(sig.target, sig.entry_price)
        self.assertGreater(sig.stop_loss, sig.entry_price)


if __name__ == "__main__":
    unittest.main()
