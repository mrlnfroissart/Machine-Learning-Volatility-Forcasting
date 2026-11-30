"""Step 1: download raw daily prices once and save them to data/raw/.

Run from the project root:  python -m src.download

The rest of the pipeline only reads the saved CSV files, so results stay
reproducible even if Yahoo Finance changes or goes offline later.
Yahoo Finance data is for personal / academic use only (see report).
"""
import pandas as pd
import yfinance as yf

from src import config

COLUMNS = {
    "Open": "open",
    "High": "high",
    "Low": "low",
    "Close": "close",
    "Adj Close": "adj_close",
    "Volume": "volume",
}


def download_one(ticker: str) -> pd.DataFrame:
    """Daily OHLC, adjusted close and volume for one ticker, in long format."""
    raw = yf.download(
        ticker,
        start=config.DOWNLOAD_START,
        end=config.DOWNLOAD_END,
        auto_adjust=False,   # keep both raw close and adjusted close
        progress=False,
    )
    if raw.empty:
        raise RuntimeError(f"No data returned for {ticker}")
    # Recent yfinance versions return (field, ticker) MultiIndex columns
    # even for a single ticker: keep only the field level.
    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = raw.columns.get_level_values(0)
    out = raw.rename(columns=COLUMNS)[list(COLUMNS.values())].copy()
    out.index = pd.to_datetime(out.index).tz_localize(None)
    out = out.rename_axis("date").reset_index()
    out.insert(1, "ticker", ticker)
    return out


def main() -> None:
    config.DATA_RAW.mkdir(parents=True, exist_ok=True)

    prices = pd.concat([download_one(t) for t in config.TICKERS], ignore_index=True)
    prices.to_csv(config.RAW_PRICES, index=False)
    print(f"Saved {len(prices):,} rows for {prices.ticker.nunique()} ETFs -> {config.RAW_PRICES}")

    vix = download_one(config.VIX_TICKER)[["date", "close"]].rename(columns={"close": "vix"})
    vix.to_csv(config.RAW_VIX, index=False)
    print(f"Saved {len(vix):,} VIX rows -> {config.RAW_VIX}")


if __name__ == "__main__":
    main()
