"""Step 4: exploratory data analysis -> report/figures/ and results/eda_summary.csv

Run from the project root:  python -m src.eda

Distribution, autocorrelation and correlation statistics use the TRAINING
period only, so no modelling choice is informed by validation or test data.
Only the time-series plot shows the full history (descriptive, with the
split boundaries drawn on it).
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

from src import config

# Reference palette (categorical order is fixed, never cycled).
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"

plt.rcParams.update(
    {
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "font.size": 9,
        "axes.edgecolor": AXIS,
        "axes.labelcolor": INK2,
        "axes.titlesize": 10,
        "axes.titlecolor": INK,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.6,
        "xtick.color": INK2,
        "ytick.color": INK2,
        "lines.linewidth": 1.2,
        "legend.frameon": False,
    }
)


def save(fig, name: str) -> None:
    config.FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(config.FIGURES / f"{name}.pdf")   # vector, for LaTeX
    fig.savefig(config.FIGURES / f"{name}.png")
    plt.close(fig)


def fig_target_distribution(train: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(7, 2.6))
    vol = 100 * np.sqrt(252) * np.exp(train["y"])   # target back to annualised %
    axes[0].hist(vol, bins=80, color=BLUE, edgecolor="white", linewidth=0.3)
    axes[0].set(title="Next-week volatility", xlabel="Annualised volatility (%)", ylabel="Asset-days")
    axes[1].hist(train["y"], bins=80, color=BLUE, edgecolor="white", linewidth=0.3)
    axes[1].set(title="Log of next-week volatility (model target)", xlabel="log daily volatility")
    fig.suptitle("Target distribution, training period 2008-2018, all assets", x=0.01, y=1.06, ha="left", color=INK)
    save(fig, "fig1_target_distribution")


def fig_vol_over_time(feats: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(7, 2.8))
    for ticker, color in (("SPY", BLUE), ("TLT", ORANGE), ("GLD", AQUA)):
        s = feats[feats.ticker == ticker].set_index("date")
        vol22 = 100 * np.sqrt(252 * s["gk"].rolling(22).mean())
        ax.plot(vol22.index, vol22, color=color, label=ticker)
    for start, end, label in (
        (feats.date.min(), pd.Timestamp(config.TRAIN_END), "Train"),
        (pd.Timestamp(config.VAL_START), pd.Timestamp(config.VAL_END), "Validation"),
        (pd.Timestamp(config.TEST_START), feats.date.max(), "Test"),
    ):
        ax.axvline(start, color=AXIS, linewidth=0.8)
        ax.text(start, 1.0, f" {label}", transform=ax.get_xaxis_transform(),
                va="top", color=INK2, fontsize=8)
    ax.set(ylabel="22-day volatility (annualised %)")
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=3, borderaxespad=0.2)
    ax.set_title("Volatility clusters: calm and turbulent periods persist", loc="left", pad=22)
    save(fig, "fig2_volatility_over_time")


def fig_autocorrelation(train: pd.DataFrame, max_lag: int = 60) -> None:
    fig, ax = plt.subplots(figsize=(7, 2.6))
    lags = np.arange(1, max_lag + 1)
    for ticker, color in (("SPY", BLUE), ("TLT", ORANGE), ("GLD", AQUA)):
        s = train.loc[train.ticker == ticker, "har_d"].reset_index(drop=True)
        acf = [s.autocorr(lag) for lag in lags]
        ax.plot(lags, acf, color=color, label=ticker, marker="o", markersize=2.5)
    ax.axhline(0, color=AXIS, linewidth=0.8)
    ax.set(xlabel="Lag (trading days)", ylabel="Autocorrelation", ylim=(0, 1))
    ax.legend(loc="upper right", ncol=3)
    ax.set_title("Autocorrelation of daily log volatility decays slowly (long memory)", loc="left")
    save(fig, "fig3_autocorrelation")


def fig_correlation(train: pd.DataFrame) -> None:
    cols = ["har_d", "har_w", "har_m", "ret", "neg_ret", "log_vix", "vix_chg5", "y"]
    corr = train[cols].corr()
    cmap = LinearSegmentedColormap.from_list("div", [BLUE, "#efefef", ORANGE])
    fig, ax = plt.subplots(figsize=(4.8, 4.2))
    im = ax.imshow(corr, cmap=cmap, vmin=-1, vmax=1)
    ax.set_xticks(range(len(cols)), cols, rotation=45, ha="right")
    ax.set_yticks(range(len(cols)), cols)
    ax.grid(False)
    for i in range(len(cols)):
        for j in range(len(cols)):
            ax.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center", fontsize=7, color=INK)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Pearson correlation")
    ax.set_title("Feature correlations, training period", loc="left")
    save(fig, "fig4_correlation")


def fig_rows_removed(report: pd.DataFrame) -> None:
    # rows_removed counts each row once; summing the rule columns would double
    # count rows that break several rules (high < low also breaks two others).
    r = report.set_index("ticker")["rows_removed"].sort_values()
    fig, ax = plt.subplots(figsize=(5, 2.8))
    ax.barh(r.index, r.values, color=BLUE, height=0.6)
    for y, v in enumerate(r.values):
        ax.text(v, y, f" {int(v)}", va="center", color=INK2, fontsize=8)
    ax.set(xlabel="Rows removed by the cleaning rules")
    ax.xaxis.get_major_locator().set_params(integer=True)
    ax.grid(axis="y", visible=False)
    ax.set_title("Bad bars removed per ETF", loc="left")
    save(fig, "fig5_rows_removed")


def summary_table(feats: pd.DataFrame, train: pd.DataFrame) -> pd.DataFrame:
    vol = np.exp(train["y"])
    rows = {
        "skewness (volatility)": vol.skew(),
        "skewness (log volatility)": train["y"].skew(),
        "excess kurtosis (volatility)": vol.kurt(),
        "excess kurtosis (log volatility)": train["y"].kurt(),
    }
    vix = np.exp(feats["log_vix"])
    for name, mask in (
        ("train", feats.date <= config.TRAIN_END),
        ("validation", (feats.date >= config.VAL_START) & (feats.date <= config.VAL_END)),
        ("test", feats.date >= config.TEST_START),
    ):
        days = feats.loc[mask].drop_duplicates("date")
        rows[f"share of days with VIX > 30 ({name})"] = (vix[days.index] > 30).mean()
    return pd.Series(rows, name="value").round(3).to_frame()


def main() -> None:
    feats = pd.read_csv(config.FEATURES, parse_dates=["date"])
    report = pd.read_csv(config.QUALITY_REPORT)
    train = feats[feats.date <= config.TRAIN_END]

    fig_target_distribution(train)
    fig_vol_over_time(feats)
    fig_autocorrelation(train)
    fig_correlation(train)
    fig_rows_removed(report)

    config.RESULTS.mkdir(parents=True, exist_ok=True)
    table = summary_table(feats, train)
    table.to_csv(config.RESULTS / "eda_summary.csv")
    print(table.to_string())
    print(f"\nFigures saved to {config.FIGURES}")


if __name__ == "__main__":
    main()
