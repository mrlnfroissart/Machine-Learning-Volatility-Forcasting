# Forecasting Realized Volatility: Can Machine Learning Beat the HAR Model?

ESILV A4 Machine Learning project. We forecast next-week volatility of 10 ETFs
and compare machine learning models with the HAR-RV benchmark.

## Setup (once)

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Run the pipeline (from the project root)

| Step | Command | Output |
| --- | --- | --- |
| 1. Download raw data (needs internet, run once) | `python -m src.download` | `data/raw/etf_prices.csv`, `data/raw/vix.csv` |
| 2. Tests (leakage, cleaning, splits, metrics) | `python -m pytest -q` | 14 tests pass |
| 3. Quality report and cleaning | `python -m src.clean` | `data/processed/panel_clean.csv`, `quality_report.csv` |
| 4. Target and features | `python -m src.features` | `data/processed/features.csv` |
| 5. Exploratory analysis | `python -m src.eda` | `report/figures/fig1..fig4`, `results/eda_summary.csv` |
| 6. Week 2 models (about 4 min) | `python -m src.week2` | `results/validation_results.csv`, grid-search tables, `fig5`, `fig6` |

The tests run on synthetic data (`tests/fake_data.py`), so they do not need internet.

## Timing convention

- Every feature on row *t* uses information up to the close of day *t*.
- The target on row *t* is the log of average Garman-Klass volatility over days *t+1* to *t+5*.
- `tests/test_features.py` checks both rules with perturbation tests.

## Splits (by date)

| Set | Period |
| --- | --- |
| Train | 2008 - 2018 |
| Validation | 2019 - 2021 |
| Test | 2022 - Oct 2026 (used once, at the end) |

A 5-trading-day wall is dropped at each boundary because the target looks 5 days ahead.

## Layout

```
src/            pipeline modules (config, download, clean, features, eda, evaluation, models, week2)
tests/          unit tests and synthetic data generator
notebooks/      exploration notebooks (optional)
data/raw/       downloaded files (never edited by hand)
data/processed/ cleaned panel and features
report/         report sources and figures
results/        tables produced by the scripts
ai_governance/  CONTRIBUTIONS.md, PROMPT_LOG.md, AI_AUDIT.md
```

Data: Yahoo Finance via yfinance, for personal and academic use only.
