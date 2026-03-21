"""Rate recommendations: pick the price that maximises expected contribution.

For each night and room type, a grid of candidate rates is scored with the
demand model. Guard rails keep the answer commercially sane:

- floor: variable cost plus a minimum margin, and never below 60% of the reference rate
- ceiling: twice the reference rate
- competitor band: within 75%-140% of the competitor set's rate
- rate fences: deluxe at least 15 above standard, suite at least 40 above deluxe
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .hotel import ROOM_TYPES, room_type


@dataclass
class Rules:
    objective: str = "contribution"     # or "revenue"
    step: float = 5.0
    min_margin: float = 0.5             # price >= variable cost x 1.5
    floor_ref: float = 0.6
    ceiling_ref: float = 2.0
    comp_band: tuple = (0.75, 1.40)
    fences: tuple = (("standard", "deluxe", 15.0), ("deluxe", "suite", 40.0))


def candidate_grid(nights: pd.DataFrame, rules: Rules) -> pd.DataFrame:
    rows = []
    for r in nights.itertuples(index=False):
        rt = room_type(r.room_type)
        lo = max(rt.variable_cost * (1 + rules.min_margin), rt.ref_rate * rules.floor_ref,
                 r.competitor_rate * rules.comp_band[0])
        hi = min(rt.ref_rate * rules.ceiling_ref, r.competitor_rate * rules.comp_band[1])
        if hi < lo:  # band and floor conflict: the floor wins
            hi = lo
        prices = np.arange(np.ceil(lo / rules.step) * rules.step, hi + 1e-9, rules.step)
        if len(prices) == 0:
            prices = np.array([np.ceil(lo / rules.step) * rules.step])
        rows.append(pd.DataFrame({"date": r.date, "room_type": r.room_type, "rooms": rt.rooms,
                                  "competitor_rate": r.competitor_rate, "price": prices}))
    return pd.concat(rows, ignore_index=True)


def score(grid: pd.DataFrame, predict_sold, rules: Rules) -> pd.DataFrame:
    g = grid.copy()
    g["exp_sold"] = predict_sold(g)
    var = g["room_type"].map(lambda n: room_type(n).variable_cost)
    g["exp_revenue"] = g["price"] * g["exp_sold"]
    g["exp_contribution"] = (g["price"] - var) * g["exp_sold"]
    g["objective"] = g["exp_revenue"] if rules.objective == "revenue" else g["exp_contribution"]
    return g


def _apply_fences(scored: pd.DataFrame, best: pd.DataFrame, rules: Rules) -> pd.DataFrame:
    best = best.set_index(["date", "room_type"])
    for low, high, gap in rules.fences:
        for day in best.index.get_level_values("date").unique():
            if (day, low) not in best.index or (day, high) not in best.index:
                continue
            need = best.at[(day, low), "price"] + gap
            if best.at[(day, high), "price"] >= need:
                continue
            options = scored[(scored["date"] == day) & (scored["room_type"] == high) & (scored["price"] >= need)]
            if options.empty:  # the high type is already at its ceiling: pull the low type down instead
                options = scored[(scored["date"] == day) & (scored["room_type"] == low)
                                 & (scored["price"] <= best.at[(day, high), "price"] - gap)]
                if not options.empty:
                    best.loc[(day, low)] = options.loc[options["objective"].idxmax()].drop(["date", "room_type"])
                continue
            best.loc[(day, high)] = options.loc[options["objective"].idxmax()].drop(["date", "room_type"])
    return best.reset_index()


def recommend(nights: pd.DataFrame, predict_sold, rules: Rules | None = None) -> pd.DataFrame:
    """`nights` has date, room_type, competitor_rate. `predict_sold(frame)` returns rooms sold
    for each row (frame has date, room_type, rooms, competitor_rate, price)."""
    rules = rules or Rules()
    scored = score(candidate_grid(nights, rules), predict_sold, rules)
    best = scored.loc[scored.groupby(["date", "room_type"])["objective"].idxmax()]
    best = _apply_fences(scored, best, rules)
    order = {rt.name: i for i, rt in enumerate(ROOM_TYPES)}
    best["occupancy"] = best["exp_sold"] / best["rooms"]
    return best.sort_values(["date", "room_type"], key=lambda s: s.map(order) if s.name == "room_type" else s
                            ).reset_index(drop=True)


def price_curve(night: dict, predict_sold, rules: Rules | None = None) -> pd.DataFrame:
    """Expected sales, revenue and contribution across the candidate grid for one night."""
    rules = rules or Rules()
    grid = candidate_grid(pd.DataFrame([night]), rules)
    return score(grid, predict_sold, rules)
