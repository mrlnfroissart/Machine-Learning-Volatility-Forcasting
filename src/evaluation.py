"""Phase 3: date-based splits, the 5-day wall, grid-search folds and metrics.

Everything here works on DATES, never on row positions: with 10 ETFs per
date, "5 rows" would only be half a trading day.
"""
import numpy as np
import pandas as pd
from sklearn.metrics import make_scorer

from src import config


# ---------------------------------------------------------------- splits
def _drop_last_dates(mask: pd.Series, dates: pd.Series, n: int) -> pd.Series:
    """Remove the last `n` trading dates of a period (the wall)."""
    last = np.sort(dates[mask].unique())[-n:]
    return mask & ~dates.isin(last)


def split_masks(df: pd.DataFrame, wall: int = config.WALL_DAYS) -> dict[str, pd.Series]:
    """Boolean masks for train / validation / test, with a wall after train and validation.

    The target on day t covers t+1..t+5, so the last 5 days of a period have
    targets that reach into the next period. Dropping them stops any training
    target from overlapping validation (and validation from overlapping test).
    """
    d = df["date"]
    train = d <= config.TRAIN_END
    val = (d >= config.VAL_START) & (d <= config.VAL_END)
    test = d >= config.TEST_START
    return {
        "train": _drop_last_dates(train, d, wall),
        "val": _drop_last_dates(val, d, wall),
        "test": test,
    }


def grid_folds(train_df: pd.DataFrame, years=(2016, 2017, 2018), wall: int = config.WALL_DAYS):
    """Expanding-window folds inside the training period, for GridSearchCV(cv=...).

    Fold k trains on every date before 1 January of years[k] (minus the last
    `wall` dates) and validates on that year. Returns positional indices
    into `train_df`, which must be the exact frame passed to GridSearchCV.
    """
    d = train_df["date"].reset_index(drop=True)
    folds = []
    for year in years:
        before = d < pd.Timestamp(f"{year}-01-01")
        fit_mask = _drop_last_dates(before, d, wall)
        val_mask = d.dt.year == year
        folds.append((np.flatnonzero(fit_mask), np.flatnonzero(val_mask)))
    return folds


# ---------------------------------------------------------------- metrics
# Models predict LOG volatility. QLIKE is defined on variance = exp(2 * log-vol).
def qlike(y_true, y_pred) -> float:
    """QLIKE loss (Patton, 2011). 0 for a perfect forecast; penalises under-prediction more."""
    ratio = np.exp(2 * (np.asarray(y_true) - np.asarray(y_pred)))  # true variance / predicted variance
    return float(np.mean(ratio - np.log(ratio) - 1))


def rmse(y_true, y_pred) -> float:
    return float(np.sqrt(np.mean((np.asarray(y_true) - np.asarray(y_pred)) ** 2)))


def mae(y_true, y_pred) -> float:
    return float(np.mean(np.abs(np.asarray(y_true) - np.asarray(y_pred))))


def oos_r2_vs(y_true, y_pred, y_ref) -> float:
    """Share of the reference model's squared error removed (positive = beats the reference)."""
    y_true, y_pred, y_ref = map(np.asarray, (y_true, y_pred, y_ref))
    return float(1 - np.sum((y_true - y_pred) ** 2) / np.sum((y_true - y_ref) ** 2))


# GridSearchCV maximises its score, so the loss is negated.
qlike_scorer = make_scorer(qlike, greater_is_better=False)


def results_table(df: pd.DataFrame, preds: dict[str, np.ndarray], ref: str = "HAR") -> pd.DataFrame:
    """One row per model: QLIKE, RMSE, MAE and out-of-sample R² versus `ref`."""
    y = df["y"].to_numpy()
    rows = []
    for name, p in preds.items():
        rows.append(
            {
                "model": name,
                "QLIKE": qlike(y, p),
                "RMSE": rmse(y, p),
                "MAE": mae(y, p),
                f"R2_vs_{ref}": oos_r2_vs(y, p, preds[ref]),
            }
        )
    return pd.DataFrame(rows).set_index("model")


def qlike_by_group(df: pd.DataFrame, preds: dict[str, np.ndarray], group: str = "asset_class") -> pd.DataFrame:
    """QLIKE per model (columns) and per group, e.g. asset class (rows)."""
    out = {}
    for name, p in preds.items():
        tmp = pd.DataFrame({"g": df[group].to_numpy(), "y": df["y"].to_numpy(), "p": p})
        out[name] = tmp.groupby("g").apply(lambda t: qlike(t.y, t.p), include_groups=False)
    return pd.DataFrame(out)
