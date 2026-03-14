"""Model features for a (night, room type, price) row.

Everything here is known when the rate is set: the calendar, published city
events, the competitor set's rate (from a rate-shopping feed) and the price
being considered. Price enters as log ratios to the room type's reference rate
and to the competitor rate, so one model serves all room types.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .hotel import ROOM_TYPES, event_nights, room_type

ROOM_CODES = {rt.name: i for i, rt in enumerate(ROOM_TYPES)}
FEATURES = ["log_price_ref", "log_price_comp", "dow", "is_weekend", "month", "doy_sin", "doy_cos",
            "event", "room_code", "log_rooms"]
# price slope per room type, for models that cannot find interactions themselves
SLOPES = [f"log_price_ref_{rt.name}" for rt in ROOM_TYPES]
# bookings can only fall as our price rises, whatever the other features say
MONOTONE = {"log_price_ref": -1, "log_price_comp": -1}


def build(df: pd.DataFrame) -> pd.DataFrame:
    """`df` needs date, room_type, price and competitor_rate."""
    out = df.copy()
    ref = out["room_type"].map(lambda n: room_type(n).ref_rate)
    out["log_price_ref"] = np.log(out["price"] / ref)
    out["log_price_comp"] = np.log(out["price"] / out["competitor_rate"])
    d = out["date"].dt
    out["dow"] = d.dayofweek
    out["is_weekend"] = d.dayofweek.isin([4, 5]).astype(int)
    out["month"] = d.month
    out["doy_sin"] = np.sin(2 * np.pi * d.dayofyear / 365.25)
    out["doy_cos"] = np.cos(2 * np.pi * d.dayofyear / 365.25)
    out["event"] = out["date"].isin(list(event_nights())).astype(int)
    out["room_code"] = out["room_type"].map(ROOM_CODES)
    out["log_rooms"] = np.log(out["room_type"].map(lambda n: room_type(n).rooms))
    for rt in ROOM_TYPES:
        out[f"log_price_ref_{rt.name}"] = out["log_price_ref"] * (out["room_type"] == rt.name)
    return out


def time_split(df: pd.DataFrame, holdout_start: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    cut = pd.Timestamp(holdout_start)
    return df[df["date"] < cut].copy(), df[df["date"] >= cut].copy()
