"""Check the learned price response against the simulator's true one.

For each night the model's arc elasticity of rooms sold is measured between
-5% and +5% of the actual price, and compared with the same quantity computed
from the true expected-sales curve. Getting the slope right matters more for
pricing than getting the level right: the optimiser moves along the curve.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .hotel import expected_sold, room_type


def arc_elasticity(lo_q, hi_q, step: float = 0.05) -> np.ndarray:
    lo_q, hi_q = np.asarray(lo_q, float), np.asarray(hi_q, float)
    dq = (hi_q - lo_q) / ((hi_q + lo_q) / 2 + 1e-9)
    dp = (2 * step) / 1.0
    return dq / dp


def model_elasticity(model, nights: pd.DataFrame, step: float = 0.05) -> np.ndarray:
    lo = model.predict(nights.assign(price=nights["price"] * (1 - step)))
    hi = model.predict(nights.assign(price=nights["price"] * (1 + step)))
    return arc_elasticity(lo, hi, step)


def true_elasticity(nights: pd.DataFrame, step: float = 0.05) -> np.ndarray:
    vals = []
    for _, r in nights.iterrows():
        rt = room_type(r["room_type"])
        d = pd.DatetimeIndex([r["date"]])
        lo = expected_sold(rt, d, [r["price"] * (1 - step)], [r["competitor_rate"]])[0]
        hi = expected_sold(rt, d, [r["price"] * (1 + step)], [r["competitor_rate"]])[0]
        vals.append(float(arc_elasticity(lo, hi, step)))
    return np.array(vals)


def compare(model, nights: pd.DataFrame) -> pd.DataFrame:
    """Median true and learned elasticity per room type, on nights not at capacity."""
    open_nights = nights[nights["sold"] < nights["rooms"]]
    e_model = model_elasticity(model, open_nights)
    e_true = true_elasticity(open_nights)
    res = open_nights[["room_type"]].assign(model=e_model, true=e_true)
    out = res.groupby("room_type").median().reset_index()
    out["error"] = out["model"] - out["true"]
    return out
