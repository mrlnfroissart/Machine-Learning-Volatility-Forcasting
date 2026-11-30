"""Step 3: volatility measure, HAR features, other features and the target.

Run from the project root:  python -m src.features

Timing convention (the whole project depends on it):
  - every feature on row t uses information up to and including the close of day t;
  - the target on row t uses days t+1 to t+5 only.
tests/test_features.py checks both rules.
"""
import numpy as np
import pandas as pd

from src import config

FEATURE_COLS = [
    "har_d", "har_w", "har_m",   # log volatility over the last 1, 5, 22 days
    "ret", "neg_ret",            # daily log return and its negative part
    "log_vix", "vix_chg5",       # VIX level and 5-day change (in logs)
    "asset_class",               # categorical, one-hot encoded inside the models
]
TARGET = "y"


def garman_klass(df: pd.DataFrame) -> pd.Series:
    """Daily Garman-Klass (1980) variance from open, high, low, close.

    Uses ratios within one day, so split / dividend adjustments cancel out.
    Strictly positive whenever high > low (zero-range days are removed in clean.py).
    """
    hl = np.log(df["high"] / df["low"])
    co = np.log(df["close"] / df["open"])
    return 0.5 * hl**2 - (2 * np.log(2) - 1) * co**2


def add_har_and_target(df: pd.DataFrame, horizon: int = config.HORIZON) -> pd.DataFrame:
    """HAR terms and target from the `gk` column, computed per ticker.

    Expects one row per (ticker, trading day), sorted by date within ticker.
    """
    out = df.copy()
    g = out.groupby("ticker", sort=False)["gk"]
    d, w, m = config.HAR_WINDOWS

    # Backward-looking windows ending at day t (day t itself is known at its close).
    for name, window in (("har_d", d), ("har_w", w), ("har_m", m)):
        var = g.transform(lambda s, k=window: s.rolling(k).mean())
        out[name] = 0.5 * np.log(var)  # log volatility = 0.5 * log variance

    # Forward window t+1..t+H: rolling mean over t-H+1..t, then shifted up by H rows.
    fwd_var = g.transform(lambda s: s.rolling(horizon).mean().shift(-horizon))
    out[TARGET] = 0.5 * np.log(fwd_var)
    return out


def add_other_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["ret"] = out.groupby("ticker", sort=False)["adj_close"].transform(lambda s: np.log(s).diff())
    out["neg_ret"] = out["ret"].clip(upper=0)  # leverage effect: only losses

    # VIX features at date level (one value per day), then merged back.
    vix = out[["date", "vix"]].drop_duplicates("date").sort_values("date")
    vix["log_vix"] = np.log(vix["vix"])
    vix["vix_chg5"] = vix["log_vix"].diff(5)
    out = out.drop(columns=["vix"]).merge(vix, on="date", how="left")
    return out


def build_features(panel: pd.DataFrame) -> pd.DataFrame:
    df = panel.sort_values(["ticker", "date"]).reset_index(drop=True)
    df["gk"] = garman_klass(df)
    df = add_har_and_target(df)
    df = add_other_features(df)
    df = df.sort_values(["ticker", "date"]).reset_index(drop=True)

    # Annualised volatility (%) for plots and interpretation only.
    df["vol_ann"] = 100 * np.sqrt(252 * df["gk"])

    # Drop the warm-up rows (first 22 days: no monthly HAR term) and the last
    # 5 rows per ticker (no target yet).
    keep = ["date", "ticker", "gk", "vol_ann", *FEATURE_COLS, TARGET]
    return df[keep].dropna().reset_index(drop=True)


def main() -> None:
    panel = pd.read_csv(config.CLEAN_PANEL, parse_dates=["date"])
    feats = build_features(panel)
    feats.to_csv(config.FEATURES, index=False)
    print(feats.groupby("ticker").date.agg(["min", "max", "count"]))
    print(f"\nFeatures: {len(feats):,} rows -> {config.FEATURES}")


if __name__ == "__main__":
    main()
