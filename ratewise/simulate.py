"""Booking history under the hotel's current pricing policy.

The current policy is a seasonal rate card: the reference rate scaled by the
month, a 10% weekend premium and an event surcharge, then rounded. Revenue
managers also ran occasional price tests (about a third of nights moved up or
down by up to 15%), which is what makes the price response learnable.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .hotel import CANCEL_RATE, MONTH_SEASON, ROOM_TYPES, RoomType, event_nights, expected_requests


def competitor_rates(rt: RoomType, dates: pd.DatetimeIndex, rng: np.random.Generator) -> np.ndarray:
    month = np.array([MONTH_SEASON[m] for m in dates.month])
    weekend = np.where(dates.dayofweek.isin([4, 5]), 1.08, 1.0)
    events = np.where(dates.isin(list(event_nights())), 1.25, 1.0)
    return np.round(rt.ref_rate * month ** 0.7 * weekend * events * rng.lognormal(0, 0.06, len(dates)), 0)


def rate_card(rt: RoomType, dates: pd.DatetimeIndex) -> np.ndarray:
    """The policy in use today, before any optimisation."""
    month = np.array([MONTH_SEASON[m] for m in dates.month])
    weekend = np.where(dates.dayofweek.isin([4, 5]), 1.10, 1.0)
    events = np.where(dates.isin(list(event_nights())), 1.15, 1.0)
    return np.round(rt.ref_rate * (0.6 + 0.4 * month) * weekend * events / 5) * 5


def simulate(start: str = "2024-01-01", end: str = "2025-06-30", seed: int = 4,
             test_share: float = 0.35) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.date_range(start, end, freq="D")
    frames = []
    for rt in ROOM_TYPES:
        comp = competitor_rates(rt, dates, rng)
        price = rate_card(rt, dates)
        tested = rng.random(len(dates)) < test_share
        price = np.where(tested, np.round(price * rng.uniform(0.85, 1.15, len(dates))), price)
        lam = expected_requests(rt, dates, price, comp)
        requests = rng.poisson(lam)
        cancelled = rng.binomial(requests, CANCEL_RATE)
        net = requests - cancelled
        sold = np.minimum(net, rt.rooms)
        frames.append(pd.DataFrame({
            "date": dates, "room_type": rt.name, "rooms": rt.rooms, "price": price,
            "competitor_rate": comp, "price_test": tested.astype(int), "requests": requests,
            "cancelled": cancelled, "sold": sold, "turned_away": net - sold,
            "revenue": sold * price, "variable_cost": sold * rt.variable_cost,
        }))
    df = pd.concat(frames, ignore_index=True)
    df["occupancy"] = df["sold"] / df["rooms"]
    df["sold_out"] = (df["sold"] == df["rooms"]).astype(int)
    return df.sort_values(["date", "room_type"]).reset_index(drop=True)
