# PROMPT_LOG.md: high-stakes prompts

Required: 4-6 entries in total, at least 1 per student. Only log high-stakes decisions
(feature engineering and leakage, statistical tests and assumptions, model selection,
hyperparameter tuning, metric choice). Each entry shows how the prompt was constrained.

---

<!-- Template: copy for each entry and fill with the real prompts you used.

## Entry N: <decision, e.g. target construction without leakage>

- **Author / module:**
- **Date:**
- **Bare prompt (first attempt):**
  > ...
- **What was wrong with the answer:** (missing assumption, leakage, wrong metric, ...)
- **Constrained prompt:**
  > Data schema: one row per (date, ticker), columns ...
  > Leakage boundary: features may use data up to the close of day t only; the target uses t+1..t+5.
  > Assumptions to check: ...
  > Fallback if an assumption fails: ...
  > Output required: ...
- **What changed in the output:**
- **How we verified it:** (unit test, manual check, comparison)
-->
