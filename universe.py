"""Dynamic Nifty 50 liquid NSE cash equity universe & sector map.

Verifies active -EQ symbols dynamically against Angel One Scrip Master (12h cache)
so renamed/demerged tickers (like old TATAMOTORS) are flagged instead of crashing.
"""

from __future__ import annotations

from typing import Dict, List, Tuple

# Active Nifty 50 / ultra-liquid large-cap NSE cash equity sector mapping
NIFTY50_SECTORS: Dict[str, str] = {
    # Banking & Financials
    "HDFCBANK": "BANKING",
    "ICICIBANK": "BANKING",
    "SBIN": "BANKING",
    "KOTAKBANK": "BANKING",
    "AXISBANK": "BANKING",
    "INDUSINDBK": "BANKING",
    "BAJFINANCE": "NBFC",
    "BAJAJFINSV": "NBFC",
    "JIOFIN": "NBFC",
    "HDFCLIFE": "INSURANCE",
    "SBILIFE": "INSURANCE",
    "SHRIRAMFIN": "NBFC",
    # IT
    "TCS": "IT",
    "INFY": "IT",
    "HCLTECH": "IT",
    "WIPRO": "IT",
    "TECHM": "IT",
    # Energy / Oil & Gas / Power
    "RELIANCE": "ENERGY",
    "ONGC": "ENERGY",
    "BPCL": "ENERGY",
    "NTPC": "POWER",
    "POWERGRID": "POWER",
    "COALINDIA": "MINING",
    # Auto
    "MARUTI": "AUTO",
    "M&M": "AUTO",
    "BAJAJ-AUTO": "AUTO",
    "EICHERMOT": "AUTO",
    "HEROMOTOCO": "AUTO",
    # Pharma / Healthcare
    "SUNPHARMA": "PHARMA",
    "DRREDDY": "PHARMA",
    "CIPLA": "PHARMA",
    "APOLLOHOSP": "HEALTHCARE",
    # Metals
    "TATASTEEL": "METALS",
    "HINDALCO": "METALS",
    "JSWSTEEL": "METALS",
    # FMCG & Consumer
    "ITC": "FMCG",
    "HINDUNILVR": "FMCG",
    "NESTLEIND": "FMCG",
    "BRITANNIA": "FMCG",
    "TATACONSUM": "FMCG",
    "TITAN": "CONSUMER",
    "ASIANPAINT": "CONSUMER",
    "TRENT": "RETAIL",
    # Infra / Capital Goods / Defence / Telecom / Cement / Ports
    "LT": "INFRA",
    "HAL": "DEFENCE",
    "BEL": "DEFENCE",
    "ADANIPORTS": "PORTS",
    "ADANIENT": "CONGLOMERATE",
    "BHARTIARTL": "TELECOM",
    "ULTRACEMCO": "CEMENT",
    "GRASIM": "CEMENT",
}


def get_universe_symbols() -> List[str]:
    return list(NIFTY50_SECTORS.keys())


def get_sector(symbol: str) -> str:
    clean = symbol.upper().replace(".NS", "").replace("-EQ", "").strip()
    return NIFTY50_SECTORS.get(clean, "OTHER")


def verify_against_scrip_master(token_map: Dict[str, str]) -> Tuple[List[str], List[str]]:
    """Return (valid_symbols, missing_or_renamed_symbols) against Angel Scrip Master."""
    valid: List[str] = []
    missing: List[str] = []
    for sym in get_universe_symbols():
        if sym in token_map:
            valid.append(sym)
        else:
            missing.append(sym)
    return valid, missing
