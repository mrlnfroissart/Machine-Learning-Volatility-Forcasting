"""Synthetic market data with the same format as src/download.py output.

Used by the tests (and to run the pipeline offline). Volatility follows a
persistent AR(1) process in logs, so the data has the clustering that HAR
is designed to capture. A few broken bars and a duplicate are injected on
purpose to check that the cleaning rules catch them.
"""
import numpy as np
import pandas as pd

from src import config


def make_fake_raw(n_days: int = 1500, seed: int = config.SEED) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2007-12-03", periods=n_days)
    frames = []
    spy_sigma = None
    for i, ticker in enumerate(config.TICKERS):
        mean_logvol = np.log(0.01 * (0.6 + 0.15 * i))
        logvol = np.empty(n_days)
        logvol[0] = mean_logvol
        for t in range(1, n_days):
            logvol[t] = mean_logvol + 0.97 * (logvol[t - 1] - mean_logvol) + 0.15 * rng.standard_normal()
        sigma = np.exp(logvol)
        if ticker == "SPY":
            spy_sigma = sigma
        ret = sigma * rng.standard_normal(n_days)
        overnight = 0.2 * sigma * rng.standard_normal(n_days)
        close = 100 * np.exp(np.cumsum(ret + overnight))
        open_ = close / np.exp(ret)
        high = np.maximum(open_, close) * np.exp(0.5 * sigma * np.abs(rng.standard_normal(n_days)))
        low = np.minimum(open_, close) * np.exp(-0.5 * sigma * np.abs(rng.standard_normal(n_days)))
        df = pd.DataFrame(
            {
                "date": dates,
                "ticker": ticker,
                "open": open_,
                "high": high,
                "low": low,
                "close": close,
                "adj_close": close * 0.9,  # constant factor: returns unchanged
                "volume": rng.integers(1_000_000, 5_000_000, n_days),
            }
        )
        frames.append(df)
    prices = pd.concat(frames, ignore_index=True)

    # Inject known problems: 2 zero-range bars, 1 high<low bar, 1 duplicate row.
    idx = prices.index[prices.ticker == "QQQ"]
    prices.loc[idx[100], ["high", "low"]] = prices.loc[idx[100], "open"]
    prices.loc[idx[100], "close"] = prices.loc[idx[100], "open"]
    prices.loc[idx[200], ["high", "low"]] = prices.loc[idx[200], "open"]
    prices.loc[idx[200], "close"] = prices.loc[idx[200], "open"]
    # Copy before assigning: `.values` can be a view that the assignment overwrites
    # half-way, which turns the swap into a zero-range bar (caught by the tests).
    swapped = prices.loc[idx[300], ["low", "high"]].to_numpy(copy=True)
    prices.loc[idx[300], ["high", "low"]] = swapped
    prices = pd.concat([prices, prices.loc[[idx[400]]]], ignore_index=True)

    vix = pd.DataFrame({"date": dates, "vix": 100 * np.sqrt(252) * spy_sigma * 1.15})
    vix = vix.drop(index=[50, 51]).reset_index(drop=True)  # two missing VIX days
    return prices, vix
