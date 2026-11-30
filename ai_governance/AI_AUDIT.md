# AI_AUDIT.md: flaws caught in AI-generated outputs

Each entry: what the AI produced, how the flaw was detected, root cause, fix, and how the fix was verified.
Target: at least 4 entries in total, at least 1 authored by each student.

---

## Entry 1: test fixture silently corrupted by an in-place swap (pandas copy/view)

- **Module:** M1 (data and cleaning), `tests/fake_data.py`
- **AI output:** to inject a "high below low" bar into synthetic data, the AI wrote
  `prices.loc[i, ["high", "low"]] = prices.loc[i, ["low", "high"]].values`.
- **Detection:** the cleaning test expected 2 zero-range bars and 1 high-below-low bar, but found 3 zero-range bars and 0 high-below-low.
- **Root cause:** `.values` returned a view of the same memory. The first assignment overwrote `high`, so `low` was then set to the new value: both became equal, producing a zero-range bar instead of an inverted one.
- **Fix:** take an explicit copy before assigning (`.to_numpy(copy=True)`).
- **Verification:** the test now finds exactly 2 zero-range bars and 1 high-below-low bar.
- **Why it matters:** a broken fixture means the cleaning rule for inverted bars was never actually tested.

## Entry 2: duplicate count measured after de-duplication

- **Module:** M1, `src/clean.py`
- **AI output:** the quality report counted duplicate dates per ticker after `drop_duplicates()` had already run.
- **Detection:** the synthetic data contains one injected duplicate row, but the report showed `duplicate_dates = 0` for every ticker.
- **Root cause:** order of operations: the statistic was computed on the cleaned data, so it could only ever be 0.
- **Fix:** count duplicates on the raw data before removing them.
- **Verification:** new test assertion `duplicate_dates == 1` for the injected ticker.

## Entry 3: rows removed double-counted in the EDA figure

- **Module:** M1/M4, `src/eda.py`
- **AI output:** the "rows removed per ETF" bar chart summed the six rule columns of the quality report.
- **Detection:** the chart showed 5 removed rows for QQQ while the report said 3 rows were removed.
- **Root cause:** one bar with high below low also breaks "high below open/close" and "low above open/close", so it was counted three times.
- **Fix:** plot the `rows_removed` column, which counts each row once.
- **Verification:** new test assertion `rows_removed == 3`; the figure matches the report.

---

<!-- Template for new entries
## Entry N: <short title>
- **Module / author:**
- **AI output:**
- **Detection:**
- **Root cause:**
- **Fix:**
- **Verification:**
-->
