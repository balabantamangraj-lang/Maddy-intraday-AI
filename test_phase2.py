"""Phase 2 offline unit tests: SmartAPI read-only safety, fallback, and backtest rules."""

from __future__ import annotations

import time
import unittest
from datetime import datetime
from unittest.mock import patch

import pandas as pd

import broker_feed
import data_feed
from backtest import _check_exit_worst_case, run_single_symbol_backtest
from risk import RiskConfig


def _make_df(bars: list[tuple[str, float, float, float, float, float]]) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "Open": [b[1] for b in bars],
            "High": [b[2] for b in bars],
            "Low": [b[3] for b in bars],
            "Close": [b[4] for b in bars],
            "Volume": [b[5] for b in bars],
        },
        index=pd.to_datetime([b[0] for b in bars]),
    )


class TestBrokerFeedSafety(unittest.TestCase):
    def test_read_only_and_no_order_methods(self) -> None:
        self.assertTrue(broker_feed.READ_ONLY)
        feed = broker_feed.SmartAPIFeed()
        for forbidden in ("placeOrder", "place_order", "modifyOrder", "cancelOrder", "place_gtt"):
            self.assertFalse(hasattr(feed, forbidden))

    def test_rate_limiter_spaces_requests(self) -> None:
        limiter = broker_feed.RateLimiter(max_per_sec=10.0)  # 0.1s spacing
        t0 = time.monotonic()
        limiter.wait()
        limiter.wait()
        elapsed = time.monotonic() - t0
        self.assertGreaterEqual(elapsed, 0.08)

    def test_resolve_nifty_and_cached_token(self) -> None:
        feed = broker_feed.SmartAPIFeed(token_map={"RELIANCE": "2885"})
        self.assertEqual(feed.resolve_token("NIFTY50"), broker_feed.NIFTY_50_TOKEN)
        self.assertEqual(feed.resolve_token("RELIANCE.NS"), "2885")


class TestDataFeedFallback(unittest.TestCase):
    def test_auto_fallback_to_yfinance(self) -> None:
        sample = _make_df([("2026-12-28 09:15", 100, 102, 99, 101, 5000)])

        class _BrokenFeed:
            def has_credentials(self) -> bool:
                return True

            def fetch_candles(self, **_kwargs):
                raise RuntimeError("SmartAPI timeout")

        with patch.object(data_feed, "_fetch_via_yfinance", return_value=sample):
            df = data_feed.fetch_intraday_candles(
                "RELIANCE", interval="5m", days_back=10, smart_feed=_BrokenFeed()
            )
        self.assertFalse(df.empty)
        self.assertEqual(data_feed.get_last_data_source(), "YFINANCE")


class TestBacktestEngine(unittest.TestCase):
    def test_same_bar_worst_case_sl_beats_tp(self) -> None:
        # Both SL (992) and TP (1016) hit in the same candle -> SL MUST win
        bar = pd.Series({"Open": 1000.0, "High": 1020.0, "Low": 990.0, "Close": 1018.0})
        exit_price, reason = _check_exit_worst_case(
            side="LONG",
            bar=bar,
            active_sl=992.0,
            target=1016.0,
            bar_ts=datetime(2026, 12, 28, 10, 0),
            is_trailed=False,
        )
        self.assertEqual(reason, "SL")
        self.assertEqual(exit_price, 992.0)

    def test_end_to_end_long_tp(self) -> None:
        bars = [(f"2026-12-27 14:{i * 5:02d}", 1000, 1002, 998, 1000, 1000) for i in range(10)]
        bars += [
            ("2026-12-28 09:15", 1000, 1004, 995, 1001, 1000),
            ("2026-12-28 09:20", 1001, 1005, 998, 1002, 1000),
            ("2026-12-28 09:25", 1002, 1004, 999, 1003, 1000),
            ("2026-12-28 09:30", 1003, 1012, 1002.5, 1011, 2200),
            ("2026-12-28 09:35", 1008, 1011.5, 1005.5, 1010, 1200),
            ("2026-12-28 09:40", 1010, 1030, 1009, 1028, 1500),
        ]
        stock_df = _make_df(bars)
        nifty_df = _make_df([
            ("2026-12-28 09:15", 24000, 24020, 23990, 24010, 0),
            ("2026-12-28 09:20", 24010, 24030, 24005, 24025, 0),
            ("2026-12-28 09:25", 24025, 24045, 24020, 24040, 0),
            ("2026-12-28 09:30", 24040, 24060, 24035, 24055, 0),
            ("2026-12-28 09:35", 24055, 24075, 24050, 24070, 0),
            ("2026-12-28 09:40", 24070, 24090, 24065, 24085, 0),
        ])
        report = run_single_symbol_backtest("RELIANCE", stock_df, nifty_df, risk_cfg=RiskConfig(capital=50000.0))
        self.assertEqual(report.overall.trades, 1)
        self.assertEqual(report.long_stats.trades, 1)
        self.assertEqual(report.trades[0].exit_reason, "TP")
        self.assertGreater(report.trades[0].total_cost, 0.0)

    def test_end_to_end_short_squareoff_315(self) -> None:
        bars = [(f"2026-12-28 14:{i * 5:02d}", 1000, 1002, 998, 1000, 1000) for i in range(10)]
        bars += [
            ("2026-12-29 09:15", 1000, 1005, 996, 999, 1000),
            ("2026-12-29 09:20", 999, 1002, 995, 998, 1000),
            ("2026-12-29 09:25", 998, 1001, 996, 997, 1000),
            ("2026-12-29 09:30", 997, 997.5, 988, 989, 2500),
            ("2026-12-29 09:35", 992, 994.5, 988.5, 990, 1200),
            ("2026-12-29 15:15", 989, 991, 986, 988, 1000),
        ]
        stock_df = _make_df(bars)
        nifty_df = _make_df([
            ("2026-12-29 09:15", 24000, 24005, 23980, 23990, 0),
            ("2026-12-29 09:20", 23990, 23995, 23970, 23975, 0),
            ("2026-12-29 09:25", 23975, 23980, 23955, 23960, 0),
            ("2026-12-29 09:30", 23960, 23965, 23940, 23945, 0),
            ("2026-12-29 09:35", 23945, 23950, 23925, 23930, 0),
            ("2026-12-29 15:15", 23930, 23935, 23910, 23915, 0),
        ])
        report = run_single_symbol_backtest("TCS", stock_df, nifty_df, risk_cfg=RiskConfig(capital=50000.0))
        self.assertEqual(report.overall.trades, 1)
        self.assertEqual(report.short_stats.trades, 1)
        self.assertEqual(report.trades[0].exit_reason, "SQUARE_OFF_315")
        self.assertGreater(report.trades[0].total_cost, 0.0)


if __name__ == "__main__":
    unittest.main()
