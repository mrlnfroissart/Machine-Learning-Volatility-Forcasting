"""Project-wide settings: universe, dates, paths and seeds.

Every other module imports from here, so changing a date or a ticker
happens in one place only.
"""
from pathlib import Path

# ---------------------------------------------------------------- paths
# All paths are relative to the project root (the folder containing src/),
# so the code runs the same on any machine.
ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
FIGURES = ROOT / "report" / "figures"
RESULTS = ROOT / "results"

RAW_PRICES = DATA_RAW / "etf_prices.csv"
RAW_VIX = DATA_RAW / "vix.csv"
CLEAN_PANEL = DATA_PROCESSED / "panel_clean.csv"
QUALITY_REPORT = DATA_PROCESSED / "quality_report.csv"
FEATURES = DATA_PROCESSED / "features.csv"

# ---------------------------------------------------------------- universe
# 10 ETFs, at most two per asset class (reduced from 22 in the spec).
ASSET_CLASS = {
    "SPY": "US equity",
    "QQQ": "US equity",
    "IWM": "US equity",
    "EFA": "International equity",
    "EEM": "International equity",
    "XLF": "US sector",
    "XLE": "US sector",
    "TLT": "Bonds",
    "HYG": "Bonds",
    "GLD": "Commodities",
}
TICKERS = list(ASSET_CLASS)
VIX_TICKER = "^VIX"

# ---------------------------------------------------------------- dates
# Download starts early so the 22-day features exist by February 2008.
DOWNLOAD_START = "2007-12-01"
DOWNLOAD_END = "2026-11-01"  # yfinance treats `end` as exclusive

TRAIN_END = "2018-12-31"
VAL_START = "2019-01-01"
VAL_END = "2021-12-31"
TEST_START = "2022-01-01"

HORIZON = 5        # forecast horizon in trading days (target = days t+1..t+5)
WALL_DAYS = 5      # trading days dropped at each split boundary
HAR_WINDOWS = (1, 5, 22)

# ---------------------------------------------------------------- reproducibility
SEED = 42
