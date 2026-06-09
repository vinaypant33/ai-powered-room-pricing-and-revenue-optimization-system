"""Price-response (demand) models: rooms sold as a function of price and context.

The regressors predict the mean of an uncapped Poisson demand; the reported
rooms sold is E[min(capacity, demand)]. Capping the mean instead (min(C, mean))
over-states sales near capacity, because on some of those nights demand falls
short, and it made the optimiser chase a kink at exactly full occupancy.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import PoissonRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBRegressor

from .features import FEATURES, MONOTONE, SLOPES, build
from .hotel import expected_capped


class DemandModel:
    name = "base"

    def fit(self, df: pd.DataFrame) -> "DemandModel":
        X = build(df)
        self._fit(X[FEATURES], X["sold"].to_numpy(float))
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        X = build(df)
        return expected_capped(np.clip(self._predict(X[FEATURES]), 0, None), X["rooms"].to_numpy())


class PoissonGLM(DemandModel):
    """Log-linear demand with its own price elasticity per room type.

    A single shared price coefficient was off by up to 0.5 against the true
    elasticities (standard guests are more price-sensitive than suite guests),
    so the price term is interacted with the room type.
    """
    name = "poisson_glm"

    def __init__(self, alpha: float = 1e-4):
        prep = ColumnTransformer([
            ("cat", OneHotEncoder(handle_unknown="ignore"), ["dow", "month", "room_code"]),
            ("num", StandardScaler(), ["log_price_comp", "doy_sin", "doy_cos", "event", "log_rooms"]),
            ("slopes", "passthrough", SLOPES),
        ])
        self.pipe = make_pipeline(prep, PoissonRegressor(alpha=alpha, max_iter=3000))

    def _fit(self, X, y):
        self.pipe.fit(X, y)

    def _predict(self, X):
        return self.pipe.predict(X)

    def fit(self, df: pd.DataFrame) -> "PoissonGLM":
        X = build(df)
        self._fit(X[FEATURES + SLOPES], X["sold"].to_numpy(float))
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        X = build(df)
        return expected_capped(np.clip(self._predict(X[FEATURES + SLOPES]), 0, None), X["rooms"].to_numpy())


class XGBDemand(DemandModel):
    """Gradient-boosted Poisson model, monotone decreasing in price."""
    name = "xgboost"

    def __init__(self, n_estimators: int = 400, max_depth: int = 4, learning_rate: float = 0.05):
        constraints = tuple(MONOTONE.get(f, 0) for f in FEATURES)
        self.model = XGBRegressor(objective="count:poisson", n_estimators=n_estimators, max_depth=max_depth,
                                  learning_rate=learning_rate, subsample=0.8, colsample_bytree=0.9,
                                  monotone_constraints=constraints, n_jobs=4, random_state=0)

    def _fit(self, X, y):
        self.model.fit(X, y)

    def _predict(self, X):
        return self.model.predict(X)


MODELS = {"poisson_glm": PoissonGLM, "xgboost": XGBDemand}


def make_model(name: str, **params) -> DemandModel:
    return MODELS[name](**params)


def evaluate(model: DemandModel, test: pd.DataFrame) -> dict:
    pred = model.predict(test)
    y = test["sold"].to_numpy(float)
    return {"model": model.name, "mae": float(np.mean(np.abs(y - pred))),
            "wape": float(np.abs(y - pred).sum() / y.sum()),
            "bias": float((pred.sum() - y.sum()) / y.sum())}
