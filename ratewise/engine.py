"""Ties the pieces together for the app and the CLI: history, model, evaluation, recommendations."""
from __future__ import annotations

from functools import cached_property

import numpy as np
import pandas as pd

from .demand import evaluate, make_model
from .elasticity import compare as compare_elasticity
from .evaluate import compare as compare_policies, rate_card_prices
from .features import time_split
from .hotel import ROOM_TYPES
from .optimize import Rules, price_curve, recommend
from .simulate import competitor_rates, simulate


class Engine:
    def __init__(self, history: pd.DataFrame | None = None, model_name: str = "poisson_glm",
                 holdout_start: str = "2025-04-01", seed: int = 4, rules: Rules | None = None):
        self.history = history if history is not None else simulate(seed=seed)
        self.model_name, self.holdout_start, self.seed = model_name, holdout_start, seed
        self.rules = rules or Rules()
        self.train, self.test = time_split(self.history, holdout_start)
        self.model = make_model(model_name).fit(self.history)

    @property
    def last_night(self) -> pd.Timestamp:
        return self.history["date"].max()

    @cached_property
    def validation(self) -> dict:
        """Out-of-time checks: models trained before the holdout, scored on it."""
        fitted = {name: make_model(name).fit(self.train) for name in ("poisson_glm", "xgboost")}
        return {
            "accuracy": pd.DataFrame([evaluate(m, self.test) for m in fitted.values()]),
            "elasticity": compare_elasticity(fitted[self.model_name], self.test),
            "policies": compare_policies(self.test, fitted[self.model_name], self.rules),
        }

    def competitor_feed(self, start: pd.Timestamp, days: int) -> pd.DataFrame:
        """Stand-in for a rate-shopping feed: competitor rates for upcoming nights."""
        dates = pd.date_range(start, periods=days, freq="D")
        rng = np.random.default_rng(self.seed + int(start.strftime("%Y%m%d")))
        return pd.concat([pd.DataFrame({"date": dates, "room_type": rt.name,
                                        "competitor_rate": competitor_rates(rt, dates, rng)})
                          for rt in ROOM_TYPES], ignore_index=True)

    def recommendations(self, start: pd.Timestamp | None = None, days: int = 28) -> pd.DataFrame:
        start = start or self.last_night + pd.Timedelta(days=1)
        nights = self.competitor_feed(start, days)
        rec = recommend(nights, self.model.predict, self.rules)
        card = rate_card_prices(nights)[["date", "room_type", "price"]].rename(columns={"price": "rate_card"})
        rec = rec.merge(card, on=["date", "room_type"])
        rec["vs_rate_card"] = rec["price"] / rec["rate_card"] - 1
        return rec

    def curve(self, date: pd.Timestamp, room_type: str) -> tuple[pd.DataFrame, dict]:
        feed = self.competitor_feed(date, 1)
        row = feed[feed["room_type"] == room_type].iloc[0].to_dict()
        curve = price_curve(row, self.model.predict, self.rules)
        card = float(rate_card_prices(feed[feed["room_type"] == room_type])["price"].iloc[0])
        return curve, {"competitor_rate": row["competitor_rate"], "rate_card": card}
