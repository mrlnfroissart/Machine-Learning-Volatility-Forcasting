# CONTRIBUTIONS.md: module ownership

| Module | Owner | Files | PROMPT_LOG entries | AI_AUDIT entries |
| --- | --- | --- | --- | --- |
| M1: Data and features | Marlon Froissart | `src/download.py`, `src/clean.py`, `src/features.py`, `tests/` | | 1, 2, 3 |
| M2: Baselines and evaluation framework | Thomas Delgrange | `src/evaluation.py`, `tests/test_evaluation.py`, HAR in `src/models.py` | | 4 |
| M3: ML models | Joseph Gardon | `src/models.py` (grids, Voting), `src/week2.py` | | 5 |
| M4: Analysis and reporting | Daniil | `src/eda.py`, report | | |

Each owner must be able to explain every function and hyperparameter in their module at the oral defense,
and must author at least one entry in both PROMPT_LOG.md and AI_AUDIT.md.
