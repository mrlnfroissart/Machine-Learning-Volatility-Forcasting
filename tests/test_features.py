"""Leakage and correctness tests.  Run from the project root:  python -m pytest -q

The two key tests are the perturbation tests: changing the future must not
change today's features, and changing today must not change today's target.
"""
import numpy as np
import pandas as pd
import pytest

from src import config
from src.clean import clean
from src.features import FEATURE_COLS, TARGET, add_har_and_target, build_features, garman_klass
from tests.fake_data import make_fake_raw

H = config.HORIZON


def toy_gk(n: int = 40) -> pd.DataFrame:
    """Two tickers with gk = 1, 2, ..., n and 101, 102, ... (easy to check by hand)."""
    a = pd.DataFrame({"ticker": "A", "gk": np.arange(1, n + 1, dtype=float)})
    b = pd.DataFrame({"ticker": "B", "gk": np.arange(101, 101 + n, dtype=float)})
    return pd.concat([a, b], ignore_index=True)


def test_garman_klass_by_hand():
    bar = pd.DataFrame({"open": [100.0], "high": [102.0], "low": [99.0], "close": [101.0]})
    expected = 0.5 * np.log(102 / 99) ** 2 - (2 * np.log(2) - 1) * np.log(101 / 100) ** 2
    assert garman_klass(bar).iloc[0] == pytest.approx(expected)


def test_target_is_mean_of_next_five_days():
    out = add_har_and_target(toy_gk())
    a = out[out.ticker == "A"].reset_index(drop=True)
    for t in [0, 10, 25]:
        expected = 0.5 * np.log(np.mean(a.gk[t + 1 : t + 1 + H]))
        assert a[TARGET][t] == pytest.approx(expected)
    # The last H rows have no complete future window.
    assert a[TARGET].tail(H).isna().all()
    assert a[TARGET].iloc[: -H].notna().all()


def test_har_terms_end_at_day_t():
    out = add_har_and_target(toy_gk())
    a = out[out.ticker == "A"].reset_index(drop=True)
    t = 30
    assert a.har_d[t] == pytest.approx(0.5 * np.log(a.gk[t]))
    assert a.har_w[t] == pytest.approx(0.5 * np.log(a.gk[t - 4 : t + 1].mean()))
    assert a.har_m[t] == pytest.approx(0.5 * np.log(a.gk[t - 21 : t + 1].mean()))


def test_changing_the_future_does_not_change_features():
    base = add_har_and_target(toy_gk())
    shocked = toy_gk()
    t = 30
    shocked.loc[(shocked.ticker == "A") & (shocked.index > t), "gk"] *= 50
    after = add_har_and_target(shocked)
    for col in ["har_d", "har_w", "har_m"]:
        assert after.loc[t, col] == pytest.approx(base.loc[t, col])


def test_changing_today_does_not_change_todays_target():
    base = add_har_and_target(toy_gk())
    shocked = toy_gk()
    t = 20
    shocked.loc[t, "gk"] *= 50
    after = add_har_and_target(shocked)
    assert after.loc[t, TARGET] == pytest.approx(base.loc[t, TARGET])      # target excludes day t
    assert after.loc[t - 1, TARGET] != pytest.approx(base.loc[t - 1, TARGET])  # but day t-1's target includes it


def test_no_bleed_between_tickers():
    out = add_har_and_target(toy_gk())
    b = out[out.ticker == "B"].reset_index(drop=True)
    # B's first 21 rows cannot have a 22-day window: values from A must not fill it.
    assert b.har_m.iloc[:21].isna().all()
    # A's last target must not use B's first values.
    a = out[out.ticker == "A"].reset_index(drop=True)
    assert a[TARGET].tail(H).isna().all()


def test_cleaning_catches_injected_problems():
    prices, vix = make_fake_raw()
    panel, report = clean(prices, vix)
    qqq = report.set_index("ticker").loc["QQQ"]
    assert qqq.zero_range == 2
    assert qqq.high_below_low == 1
    assert qqq.rows_removed == 3      # each broken row counted once
    assert qqq.duplicate_dates == 1   # counted before de-duplication
    assert not panel.duplicated(["date", "ticker"]).any()
    assert panel.vix.notna().all()


def test_end_to_end_output():
    prices, vix = make_fake_raw()
    panel, _ = clean(prices, vix)
    feats = build_features(panel)
    assert set(FEATURE_COLS + [TARGET]).issubset(feats.columns)
    assert feats[FEATURE_COLS + [TARGET]].notna().all().all()
    assert np.isfinite(feats.select_dtypes("number")).all().all()
    assert set(feats.ticker) == set(config.TICKERS)
