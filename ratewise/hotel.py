"""The simulated hotel: room types, costs, seasonality and the true demand curve.

The true demand curve lives here so the simulator can generate history and the
evaluation can score any pricing policy against the same ground truth. The
models never see it; they learn from the booking history alone.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class RoomType:
    name: str
    rooms: int
    ref_rate: float        # typical rate the hotel anchors on
    variable_cost: float   # housekeeping, laundry, amenities, OTA commission share per occupied night
    base_demand: float     # expected requests per night at the reference rate in an average week
    elasticity: float      # % demand change for a 1% price change, around the reference rate


ROOM_TYPES = [
    RoomType("standard", 60, 110.0, 24.0, 52.0, 1.9),
    RoomType("deluxe", 30, 165.0, 33.0, 24.0, 1.5),
    RoomType("suite", 10, 290.0, 58.0, 7.0, 1.1),
]

MONTH_SEASON = {1: 0.72, 2: 0.78, 3: 0.92, 4: 1.02, 5: 1.08, 6: 1.18, 7: 1.3, 8: 1.28, 9: 1.08,
                10: 1.05, 11: 0.85, 12: 1.0}
DOW_EFFECT = {0: 0.88, 1: 0.86, 2: 0.9, 3: 0.97, 4: 1.18, 5: 1.25, 6: 0.86}  # Fri/Sat leisure peak
EVENTS = {  # city events that lift demand for a few nights
    "2024-03-15": 3, "2024-05-24": 2, "2024-07-04": 3, "2024-09-20": 4, "2024-12-28": 4,
    "2025-03-14": 3, "2025-05-23": 2, "2025-07-04": 3, "2025-09-19": 4, "2025-12-27": 4,
}
FIXED_COST_PER_ROOM_NIGHT = 18.0   # allocated per available room, sold or not
CANCEL_RATE = 0.08


def room_type(name: str) -> RoomType:
    for rt in ROOM_TYPES:
        if rt.name == name:
            return rt
    raise KeyError(name)


def event_nights() -> set[pd.Timestamp]:
    nights = set()
    for start, length in EVENTS.items():
        nights.update(pd.date_range(start, periods=length, freq="D"))
    return nights


def season_index(dates: pd.DatetimeIndex) -> np.ndarray:
    month = np.array([MONTH_SEASON[m] for m in dates.month])
    dow = np.array([DOW_EFFECT[d] for d in dates.dayofweek])
    event = np.where(dates.isin(list(event_nights())), 1.7, 1.0)
    return month * dow * event


def expected_requests(rt: RoomType, dates: pd.DatetimeIndex, price, competitor_rate) -> np.ndarray:
    """True mean booking requests: constant-elasticity in our price, plus a pull
    towards (or away from) us when the competitor set is dearer (or cheaper)."""
    price = np.asarray(price, float)
    comp = np.asarray(competitor_rate, float)
    own = (price / rt.ref_rate) ** (-rt.elasticity)
    relative = (price / comp) ** (-0.6)
    return rt.base_demand * season_index(dates) * own * relative


def expected_capped(lam, capacity) -> np.ndarray:
    """E[min(C, X)] for X ~ Poisson(lam): sum over k = 0..C-1 of P(X > k), per element."""
    lam = np.atleast_1d(np.asarray(lam, float))
    caps = np.broadcast_to(np.asarray(capacity, int), lam.shape)
    out = np.empty_like(lam)
    for i, (l, c) in enumerate(zip(lam, caps)):
        k = np.arange(c)
        log_fact = np.cumsum(np.log(np.maximum(k, 1)))
        pmf = np.exp(-l + k * np.log(max(l, 1e-12)) - log_fact)
        out[i] = np.sum(1 - np.cumsum(pmf))
    return out


def expected_sold(rt: RoomType, dates: pd.DatetimeIndex, price, competitor_rate) -> np.ndarray:
    """Expected rooms sold: capacity-capped Poisson requests after cancellations."""
    return expected_capped(expected_requests(rt, dates, price, competitor_rate) * (1 - CANCEL_RATE), rt.rooms)
