"""Week 2 experiment: baselines, grid search, Voting, evaluation on VALIDATION only.

Run from the project root:  python -m src.week2

The test period (2022-2026) is not used here at all.
Outputs go to results/ (tables) and report/figures/ (figures).
"""
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import GridSearchCV

from src import config
from src.eda import AQUA, AXIS, BLUE, INK2, ORANGE, save  # shared plot style
from src.evaluation import grid_folds, qlike_by_group, qlike_scorer, results_table, split_masks
from src.models import GRIDS, X_COLS, HARPerAsset, make_voting, naive_forecast


def tune(name, factory, grid, X, y, folds):
    search = GridSearchCV(factory(), grid, scoring=qlike_scorer, cv=folds, refit=True, n_jobs=1)
    search.fit(X, y)
    cv = pd.DataFrame(search.cv_results_)
    cols = [c for c in cv.columns if c.startswith("param_")] + ["mean_test_score", "std_test_score", "rank_test_score"]
    cv = cv[cols].sort_values("rank_test_score")
    cv["mean_test_score"] *= -1  # back to QLIKE (lower is better)
    cv = cv.rename(columns={"mean_test_score": "mean_QLIKE", "std_test_score": "std_QLIKE"})
    cv.to_csv(config.RESULTS / f"grid_search_{name.lower().replace(' ', '_')}.csv", index=False)
    print(f"{name}: best {search.best_params_}  CV QLIKE {-search.best_score_:.4f}")
    return search.best_estimator_, search.best_params_


def fig_qlike_bars(table: pd.DataFrame) -> None:
    t = table.sort_values("QLIKE", ascending=False)
    colors = [ORANGE if m == "HAR" else (AXIS if m == "Naive" else BLUE) for m in t.index]
    fig, ax = plt.subplots(figsize=(5.5, 2.8))
    ax.barh(t.index, t["QLIKE"], color=colors, height=0.6)
    for i, v in enumerate(t["QLIKE"]):
        ax.text(v, i, f" {v:.4f}", va="center", color=INK2, fontsize=8)
    ax.set(xlabel="QLIKE on validation 2019-2021 (lower is better)")
    ax.grid(axis="y", visible=False)
    ax.set_title("Validation loss by model (orange = HAR benchmark)", loc="left")
    save(fig, "fig5_validation_qlike")


def fig_forecast_path(val_df: pd.DataFrame, preds: dict, ticker: str = "SPY") -> None:
    m = (val_df["ticker"] == ticker).to_numpy()
    d = val_df.loc[m, "date"]
    to_pct = lambda v: 100 * np.sqrt(252) * np.exp(v)
    fig, ax = plt.subplots(figsize=(7, 2.8))
    ax.plot(d, to_pct(val_df.loc[m, "y"]), color=AXIS, linewidth=1.0, label="Realised (target)")
    ax.plot(d, to_pct(preds["HAR"][m]), color=ORANGE, label="HAR")
    ax.plot(d, to_pct(preds["Voting"][m]), color=BLUE, label="Voting")
    ax.set(ylabel="Next-week volatility (annualised %)")
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=3, borderaxespad=0.2)
    ax.set_title(f"{ticker}: forecasts versus realised volatility, validation period", loc="left", pad=22)
    save(fig, "fig6_forecast_path_spy")


def main() -> None:
    config.RESULTS.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(config.FEATURES, parse_dates=["date"])
    masks = split_masks(df)
    train = df[masks["train"]].reset_index(drop=True)
    val = df[masks["val"]].reset_index(drop=True)
    print(f"Train {len(train):,} rows ({train.date.min().date()} to {train.date.max().date()}), "
          f"validation {len(val):,} rows ({val.date.min().date()} to {val.date.max().date()})")

    X_tr, y_tr = train[X_COLS], train["y"]
    X_va = val[X_COLS]
    folds = grid_folds(train)

    preds, best_params = {}, {}
    preds["Naive"] = naive_forecast(X_va)

    har = HARPerAsset().fit(X_tr, y_tr)
    preds["HAR"] = har.predict(X_va)
    har.coefficients().round(3).to_csv(config.RESULTS / "har_coefficients.csv")

    tuned = {}
    for name, (factory, grid) in GRIDS.items():
        est, params = tune(name, factory, grid, X_tr, y_tr, folds)
        tuned[name] = est
        best_params[name] = {k: (v.item() if hasattr(v, "item") else v) for k, v in params.items()}
        preds[name] = est.predict(X_va)

    voting = make_voting(HARPerAsset(), clone(tuned["Ridge"]), clone(tuned["Random forest"]))
    voting.fit(X_tr, y_tr)
    preds["Voting"] = voting.predict(X_va)

    table = results_table(val, preds).sort_values("QLIKE")
    by_class = qlike_by_group(val, preds)
    table.round(4).to_csv(config.RESULTS / "validation_results.csv")
    by_class.round(4).to_csv(config.RESULTS / "validation_qlike_by_asset_class.csv")
    with open(config.RESULTS / "best_params.json", "w") as f:
        json.dump(best_params, f, indent=2)

    fig_qlike_bars(table)
    fig_forecast_path(val, preds)

    print("\nValidation results (2019-2021):")
    print(table.round(4).to_string())
    print("\nQLIKE by asset class:")
    print(by_class.round(4).to_string())


if __name__ == "__main__":
    main()
