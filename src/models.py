"""Phase 4: baselines (naive, HAR), tuned standard models and the Voting ensemble.

Every model is a scikit-learn estimator that takes the same DataFrame X
(feature columns + ticker), so they can all be tuned by GridSearchCV and
combined by VotingRegressor.
"""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor, VotingRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeRegressor

from src import config

NUM_COLS = ["har_d", "har_w", "har_m", "ret", "neg_ret", "log_vix", "vix_chg5"]
CAT_COLS = ["asset_class"]
HAR_COLS = ["har_d", "har_w", "har_m"]
X_COLS = NUM_COLS + CAT_COLS + ["ticker"]


# ---------------------------------------------------------------- baselines
def naive_forecast(X: pd.DataFrame) -> np.ndarray:
    """Persistence: next week's log volatility = last week's (har_w). Nothing to fit."""
    return X["har_w"].to_numpy()


class HARPerAsset(RegressorMixin, BaseEstimator):
    """HAR-RV (Corsi, 2009): one OLS regression per ticker on the 3 HAR terms.

    The mixin must come BEFORE BaseEstimator: recent scikit-learn reads the
    estimator type from the first base class, and VotingRegressor rejects it otherwise.
    """

    def fit(self, X: pd.DataFrame, y):
        y = pd.Series(np.asarray(y), index=X.index)
        self.models_ = {
            t: LinearRegression().fit(g[HAR_COLS], y.loc[g.index])
            for t, g in X.groupby("ticker")
        }
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        out = pd.Series(np.nan, index=X.index)
        for t, g in X.groupby("ticker"):
            out.loc[g.index] = self.models_[t].predict(g[HAR_COLS])
        return out.to_numpy()

    def coefficients(self) -> pd.DataFrame:
        return pd.DataFrame(
            {t: [m.intercept_, *m.coef_] for t, m in self.models_.items()},
            index=["intercept", "beta_d", "beta_w", "beta_m"],
        ).T


# ---------------------------------------------------------------- tuned models
def _preprocess(scale: bool) -> ColumnTransformer:
    """Numeric features (scaled for Ridge, raw for trees) + one-hot asset class.

    Inside a Pipeline, the scaler is refitted on each grid-search fold,
    so validation data never sets the scaling.
    """
    num = StandardScaler() if scale else "passthrough"
    return ColumnTransformer(
        [
            ("num", num, NUM_COLS),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT_COLS),
        ]
    )


def make_ridge() -> Pipeline:
    return Pipeline([("prep", _preprocess(scale=True)), ("model", Ridge())])


def make_tree() -> Pipeline:
    return Pipeline([("prep", _preprocess(scale=False)),
                     ("model", DecisionTreeRegressor(random_state=config.SEED))])


def make_forest() -> Pipeline:
    return Pipeline([("prep", _preprocess(scale=False)),
                     ("model", RandomForestRegressor(n_estimators=200, n_jobs=-1,
                                                     random_state=config.SEED))])


GRIDS = {
    # Grids widened after a first run where every optimum sat on the grid edge
    # (alpha = 100, max_depth = 10, min_samples_leaf = 200): see AI_AUDIT.md.
    "Ridge": (make_ridge, {"model__alpha": np.logspace(-2, 4, 7)}),
    "Decision tree": (make_tree, {"model__max_depth": [6, 8, 10, 14, 18],
                                  "model__min_samples_leaf": [50, 100, 200, 500]}),
    "Random forest": (make_forest, {"model__max_depth": [12, 16, 24],
                                    "model__min_samples_leaf": [20, 50, 100],
                                    "model__max_features": [0.2, 0.33, 0.5]}),
}


def make_voting(har: HARPerAsset, ridge: Pipeline, forest: Pipeline) -> VotingRegressor:
    """Equal-weight average of HAR, the tuned Ridge and the tuned random forest."""
    return VotingRegressor([("har", har), ("ridge", ridge), ("forest", forest)])
