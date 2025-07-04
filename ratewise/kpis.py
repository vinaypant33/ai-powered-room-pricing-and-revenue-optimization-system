"""Hotel revenue KPIs: occupancy, ADR, RevPAR and contribution per available room."""
from __future__ import annotations

import pandas as pd

from .hotel import FIXED_COST_PER_ROOM_NIGHT


def summarize(df: pd.DataFrame, by: list[str] | None = None) -> pd.DataFrame:
    """KPIs over nightly rows (date, room_type, rooms, sold, revenue, variable_cost).

    ADR = revenue / rooms sold; RevPAR = revenue / rooms available;
    CPAR = (revenue - variable cost - fixed cost) / rooms available.
    """
    by = by or []
    g = df.groupby(by) if by else df.assign(_all=1).groupby("_all")
    out = pd.DataFrame({
        "room_nights_available": g["rooms"].sum(),
        "room_nights_sold": g["sold"].sum(),
        "revenue": g["revenue"].sum(),
        "variable_cost": g["variable_cost"].sum(),
    })
    out["occupancy"] = out["room_nights_sold"] / out["room_nights_available"]
    out["adr"] = out["revenue"] / out["room_nights_sold"]
    out["revpar"] = out["revenue"] / out["room_nights_available"]
    out["contribution"] = out["revenue"] - out["variable_cost"] - FIXED_COST_PER_ROOM_NIGHT * out["room_nights_available"]
    out["cpar"] = out["contribution"] / out["room_nights_available"]
    out = out.reset_index()
    return out.drop(columns="_all") if not by else out


def monthly(df: pd.DataFrame, room_type: str | None = None) -> pd.DataFrame:
    d = df if room_type is None else df[df["room_type"] == room_type]
    return summarize(d.assign(month=d["date"].dt.to_period("M").astype(str)), ["month"])


def by_room_type(df: pd.DataFrame) -> pd.DataFrame:
    return summarize(df, ["room_type"])


def demand_lost(df: pd.DataFrame) -> pd.DataFrame:
    """Sold-out nights and the requests turned away on them, by room type."""
    g = df.groupby("room_type")
    return pd.DataFrame({"sold_out_nights": g["sold_out"].sum(), "turned_away": g["turned_away"].sum(),
                         "avg_price_when_sold_out": g.apply(lambda p: p.loc[p["sold_out"] == 1, "price"].mean(),
                                                            include_groups=False)}).reset_index()
