"""Score pricing policies on held-out nights against the simulator's true demand.

Three policies over the same nights and competitor rates:

- rate_card: what the hotel charges today
- model: the optimiser driven by a demand model trained only on earlier nights
- oracle: the optimiser driven by the true demand curve (the ceiling on what
  better pricing could earn under the same guard rails)

Outcomes use the exact expected rooms sold under the true curve, so the
comparison has no sampling noise.
"""
from __future__ import annotations

import pandas as pd

from .hotel import FIXED_COST_PER_ROOM_NIGHT, ROOM_TYPES, expected_sold, room_type
from .optimize import Rules, recommend
from .simulate import rate_card


def true_sold(frame: pd.DataFrame) -> pd.Series:
    out = pd.Series(0.0, index=frame.index)
    for name, part in frame.groupby("room_type"):
        rt = room_type(name)
        out.loc[part.index] = expected_sold(rt, pd.DatetimeIndex(part["date"]), part["price"],
                                            part["competitor_rate"])
    return out


def outcomes(priced: pd.DataFrame, policy: str) -> pd.DataFrame:
    p = priced[["date", "room_type", "competitor_rate", "price"]].copy()
    p["rooms"] = p["room_type"].map(lambda n: room_type(n).rooms)
    p["sold"] = true_sold(p)
    var = p["room_type"].map(lambda n: room_type(n).variable_cost)
    p["revenue"] = p["price"] * p["sold"]
    p["contribution"] = (p["price"] - var) * p["sold"] - FIXED_COST_PER_ROOM_NIGHT * p["rooms"]
    p["policy"] = policy
    return p


def rate_card_prices(nights: pd.DataFrame) -> pd.DataFrame:
    out = []
    for rt in ROOM_TYPES:
        part = nights[nights["room_type"] == rt.name].copy()
        part["price"] = rate_card(rt, pd.DatetimeIndex(part["date"]))
        out.append(part)
    return pd.concat(out, ignore_index=True)


def compare(nights: pd.DataFrame, model, rules: Rules | None = None) -> dict:
    rules = rules or Rules()
    nights = nights[["date", "room_type", "competitor_rate"]].reset_index(drop=True)
    runs = [
        outcomes(rate_card_prices(nights), "rate_card"),
        outcomes(recommend(nights, model.predict, rules), "model"),
        outcomes(recommend(nights, lambda g: true_sold(g).to_numpy(), rules), "oracle"),
    ]
    detail = pd.concat(runs, ignore_index=True)
    g = detail.groupby("policy")
    summary = pd.DataFrame({
        "revenue": g["revenue"].sum(), "contribution": g["contribution"].sum(),
        "occupancy": g["sold"].sum() / g["rooms"].sum(), "adr": g["revenue"].sum() / g["sold"].sum(),
        "revpar": g["revenue"].sum() / g["rooms"].sum(),
    })
    base = summary.loc["rate_card"]
    summary["revenue_lift"] = summary["revenue"] / base["revenue"] - 1
    summary["contribution_lift"] = summary["contribution"] / base["contribution"] - 1
    gap = summary.loc["oracle", "contribution"] - base["contribution"]
    summary["share_of_oracle_gain"] = (summary["contribution"] - base["contribution"]) / gap if gap else float("nan")
    by_type = detail.groupby(["policy", "room_type"]).agg(
        revenue=("revenue", "sum"), contribution=("contribution", "sum"), sold=("sold", "sum"),
        rooms=("rooms", "sum"), avg_price=("price", "mean")).reset_index()
    by_type["occupancy"] = by_type["sold"] / by_type["rooms"]
    order = ["rate_card", "model", "oracle"]
    return {"summary": summary.reindex(order).reset_index(), "by_room_type": by_type, "detail": detail}
