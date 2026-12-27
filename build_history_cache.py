"""Resume-safe 12-month 15m historical data cache builder (Angel One SmartAPI).

Saves gzipped CSVs in data_cache/ so portfolio_backtest_12m.py runs in seconds
with zero repeated API calls. Strictly READ_ONLY = True and 3 req/sec rate-limited.
"""

from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path
from typing import List

from broker_feed import READ_ONLY, SmartAPIFeed, load_scrip_master
from universe import get_universe_symbols, verify_against_scrip_master

CACHE_DIR = Path("data_cache")


def _cache_file(symbol: str, interval: str) -> Path:
    safe = symbol.replace("&", "_AND_").replace("/", "_")
    return CACHE_DIR / f"{safe}_{interval}.csv.gz"


def build_cache(
    interval: str = "15m",
    days_back: int = 365,
    max_symbols: int = 60,
    force: bool = False,
) -> None:
    if not READ_ONLY:
        raise RuntimeError("Safety lock violated: READ_ONLY must be True")

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    feed = SmartAPIFeed()
    if not feed.has_credentials():
        raise RuntimeError(
            "SmartAPI credentials missing. Set ANGEL_API_KEY, ANGEL_CLIENT_ID, ANGEL_PIN, ANGEL_TOTP_SECRET."
        )

    token_map = load_scrip_master()
    valid_syms, missing_syms = verify_against_scrip_master(token_map)
    if missing_syms:
        print(f"[WARN] Missing/renamed in Scrip Master (skipped): {missing_syms}")

    targets: List[str] = ["NIFTY50"] + valid_syms[:max_symbols]
    end_dt = datetime.now()
    saved = 0
    skipped = 0
    failed: List[str] = []

    print(f"Building {days_back}d {interval} cache for {len(targets)} symbols (3 req/s safe)...")
    for idx, sym in enumerate(targets, 1):
        out_path = _cache_file(sym, interval)
        if out_path.exists() and not force:
            skipped += 1
            print(f"[{idx}/{len(targets)}] {sym}: already cached (resume skip)")
            continue
        try:
            df = feed.fetch_candles(symbol=sym, interval=interval, days_back=days_back, end_dt=end_dt)
            if df.empty:
                failed.append(f"{sym} (empty)")
                print(f"[{idx}/{len(targets)}] {sym}: EMPTY")
                continue
            df.to_csv(out_path, compression="gzip")
            saved += 1
            print(f"[{idx}/{len(targets)}] {sym}: saved {len(df)} bars -> {out_path.name}")
        except Exception as exc:
            failed.append(f"{sym} ({exc})")
            print(f"[{idx}/{len(targets)}] {sym}: ERROR -> {exc}")

    print(f"\nDONE | Saved: {saved} | Resumed/Skipped: {skipped} | Failed: {len(failed)}")
    if failed:
        print("Failed symbols:", failed)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build 12-month SmartAPI 15m cache for Nifty 50.")
    parser.add_argument("--interval", default="15m", choices=["5m", "15m"])
    parser.add_argument("--days", type=int, default=365)
    parser.add_argument("--max-symbols", type=int, default=60)
    parser.add_argument("--force", action="store_true", help="Re-download existing cache files")
    args = parser.parse_args()
    build_cache(interval=args.interval, days_back=args.days, max_symbols=args.max_symbols, force=args.force)


if __name__ == "__main__":
    main()
