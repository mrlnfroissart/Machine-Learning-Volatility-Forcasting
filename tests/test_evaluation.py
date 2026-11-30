"""Tests for the splits, the wall, the grid-search folds and the metrics."""
import numpy as np
import pandas as pd
import pytest

from src import config
from src.evaluation import grid_folds, oos_r2_vs, qlike, split_masks


def panel(start="2014-01-01", end="2022-03-01", tickers=("A", "B")):
    dates = pd.bdate_range(start, end)
    return pd.DataFrame(
        [(d, t) for d in dates for t in tickers], columns=["date", "ticker"]
    ).assign(y=0.0)


def test_wall_between_train_and_validation():
    df = panel()
    m = split_masks(df)
    dates = np.sort(df.date.unique())
    last_train = df.loc[m["train"], "date"].max()
    first_val = df.loc[m["val"], "date"].min()
    # Last training target covers the next 5 trading days: all must fall before validation.
    pos = np.searchsorted(dates, last_train)
    assert dates[pos + config.HORIZON] < first_val


def test_splits_do_not_overlap():
    df = panel()
    m = split_masks(df)
    assert not (m["train"] & m["val"]).any()
    assert not (m["val"] & m["test"]).any()
    assert not (m["train"] & m["test"]).any()


def test_wall_counts_dates_not_rows():
    df = panel(tickers=("A", "B", "C", "D", "E"))
    m = split_masks(df)
    period = df.date <= config.TRAIN_END
    removed = df.loc[period & ~m["train"], "date"].nunique()
    assert removed == config.WALL_DAYS  # 5 trading dates, i.e. 25 rows here


def test_grid_folds_are_expanding_and_gapped():
    df = panel()
    train = df[df.date <= config.TRAIN_END].reset_index(drop=True)
    for fit_idx, val_idx in grid_folds(train):
        fit_dates, val_dates = train.date[fit_idx], train.date[val_idx]
        assert fit_dates.max() < val_dates.min()
        gap = pd.bdate_range(fit_dates.max(), val_dates.min()).size - 2
        assert gap >= config.WALL_DAYS - 1  # 5 dates removed before the fold's year


def test_qlike_is_zero_for_perfect_forecast_and_asymmetric():
    y = np.array([-4.5, -4.0, -5.0])
    assert qlike(y, y) == pytest.approx(0)
    under = qlike(y, y - 0.3)  # forecast too low
    over = qlike(y, y + 0.3)   # forecast too high by the same amount
    assert under > over > 0    # under-predicting risk costs more


def test_oos_r2_against_reference():
    y = np.array([1.0, 2.0, 3.0])
    assert oos_r2_vs(y, y, y + 1) == pytest.approx(1.0)
    assert oos_r2_vs(y, y + 1, y + 1) == pytest.approx(0.0)
