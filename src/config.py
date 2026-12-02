"""Central config: paths, tickers, event types. Change scope here, nowhere else."""
from pathlib import Path
import os
from dotenv import load_dotenv

load_dotenv()

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
CHROMA_DIR = ROOT / "chroma_db"

START_DATE = "2000-01-01"

# Phase 0 scope: two event types, a handful of assets
FRED_SERIES = {
    "CPI": "CPIAUCSL",          # CPI, all urban consumers, SA
    "FED_FUNDS_UPPER": "DFEDTARU",  # fed funds target, upper bound
}
MARKET_TICKERS = {
    "SPY": "SPY",       # S&P 500 ETF
    "US10Y": "^TNX",    # 10-year Treasury yield (x10 quoting)
    "DXY": "DX-Y.NYB",  # US dollar index
    "GOLD": "GLD",      # gold ETF
}
REACTION_WINDOWS = [0, 1, 5, 20]  # trading days after event

FRED_API_KEY = os.getenv("FRED_API_KEY")
ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY")

LLM_PROVIDER = os.getenv("LLM_PROVIDER", "gemini")
LLM_MODEL = os.getenv("LLM_MODEL", "gemini-3.5-flash")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
