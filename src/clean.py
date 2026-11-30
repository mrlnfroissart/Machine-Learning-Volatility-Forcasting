"""Step 2: data-quality checks and cleaning.

Run from the project root:  python -m src.clean

Every rule here is fixed in advance (no threshold is estimated from the
data), so cleaning cannot leak information from the validation or test
periods into training.
"""
import numpy as np
import pandas as pd

from src import config

PRICE_COLS = ["open", "high", "low", "close", "adj_close"]


def load_raw() -> tuple[pd.DataFrame, pd.DataFrame]:
    prices = pd.read_csv(config.RAW_PRICES, parse_dates=["date"])
    vix = pd.read_csv(config.RAW_VIX, parse_dates=["date"])
    return prices, vix


def bad_bar_flags(df: pd.DataFrame) -> pd.DataFrame:
    """One boolean column per cleaning rule (True = the row breaks the rule)."""
    return pd.DataFrame(
        {
            "missing_price": df[PRICE_COLS].isna().any(axis=1),
            "non_positive_price": (df[PRICE_COLS] <= 0).any(axis=1),
            "high_below_low": df["high"] < df["low"],
            "high_below_open_close": df["high"] < df[["open", "close"]].max(axis=1),
            "low_above_open_close": df["low"] > df[["open", "close"]].min(axis=1),
            # high == low gives a zero Garman-Klass variance and log(0) = -inf later
            "zero_range": df["high"] == df["low"],
        },
        index=df.index,
    )


def quality_report(prices: pd.DataFrame, flags: pd.DataFrame) -> pd.DataFrame:
    """Per-ticker summary: coverage, duplicates, missing days and broken rules."""
    # Reference calendar = dates on which SPY traded.
    calendar = set(prices.loc[prices.ticker == "SPY", "date"])
    rows = []
    for ticker, g in prices.groupby("ticker", sort=False):
        f = flags.loc[g.index]
        rows.append(
            {
                "ticker": ticker,
                "first_date": g.date.min().date(),
                "last_date": g.date.max().date(),
                "rows": len(g),
                "duplicate_dates": int(g.date.duplicated().sum()),
                "days_missing_vs_spy": len(calendar - set(g.date)),
                "zero_volume_days": int((g.volume == 0).sum()),
                **{rule: int(f[rule].sum()) for rule in f.columns},
                "rows_removed": int(f.any(axis=1).sum()),
            }
        )
    return pd.DataFrame(rows)


def clean(prices: pd.DataFrame, vix: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    # Count duplicates BEFORE removing them, otherwise the report always shows 0.
    dup_counts = prices.duplicated(["date", "ticker"]).groupby(prices["ticker"]).sum()
    prices = (
        prices.drop_duplicates(["date", "ticker"])
        .sort_values(["ticker", "date"])
        .reset_index(drop=True)
    )
    flags = bad_bar_flags(prices)
    report = quality_report(prices, flags)
    report["duplicate_dates"] = report["ticker"].map(dup_counts).fillna(0).astype(int)
    panel = prices.loc[~flags.any(axis=1)].copy()

    # Attach VIX by date. Forward-fill at most 2 days: it only uses past
    # values, so it cannot leak future information.
    vix = vix.drop_duplicates("date").sort_values("date")
    panel = panel.merge(vix, on="date", how="left")
    panel = panel.sort_values(["ticker", "date"])
    panel["vix"] = panel.groupby("ticker")["vix"].ffill(limit=2)
    vix_missing = panel["vix"].isna().groupby(panel["ticker"]).sum()
    report["vix_missing_after_ffill"] = report["ticker"].map(vix_missing).fillna(0).astype(int)
    panel = panel.dropna(subset=["vix"])

    panel["asset_class"] = panel["ticker"].map(config.ASSET_CLASS)
    return panel.reset_index(drop=True), report


def main() -> None:
    prices, vix = load_raw()
    panel, report = clean(prices, vix)
    config.DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
    panel.to_csv(config.CLEAN_PANEL, index=False)
    report.to_csv(config.QUALITY_REPORT, index=False)
    print(report.to_string(index=False))
    print(f"\nClean panel: {len(panel):,} rows -> {config.CLEAN_PANEL}")


if __name__ == "__main__":
    main()
