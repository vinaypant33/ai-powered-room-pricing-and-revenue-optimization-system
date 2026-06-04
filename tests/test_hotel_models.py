import numpy as np
import pandas as pd
import pytest

from ratewise.demand import evaluate, make_model
from ratewise.features import FEATURES, build, time_split
from ratewise.hotel import ROOM_TYPES, expected_requests, expected_sold, room_type
from ratewise.kpis import summarize
from ratewise.simulate import rate_card


def test_expected_sold_matches_monte_carlo():
    rt = room_type("deluxe")
    d = pd.DatetimeIndex(["2024-03-12"])
    exact = expected_sold(rt, d, [150.0], [160.0])[0]
    lam = expected_requests(rt, d, [150.0], [160.0])[0] * 0.92
    mc = np.minimum(np.random.default_rng(0).poisson(lam, 200_000), rt.rooms).mean()
    assert exact == pytest.approx(mc, abs=0.05)


def test_expected_sold_never_exceeds_capacity_and_falls_with_price():
    rt = room_type("standard")
    d = pd.DatetimeIndex(["2024-07-06"] * 4)
    sold = expected_sold(rt, d, [80, 110, 150, 220], [115] * 4)
    assert (sold <= rt.rooms + 1e-9).all() and (np.diff(sold) <= 1e-9).all()


def test_history_is_consistent(history):
    assert (history["sold"] <= history["rooms"]).all()
    assert (history["sold"] + history["turned_away"] + history["cancelled"] == history["requests"]).all()
    assert set(history["room_type"]) == {rt.name for rt in ROOM_TYPES}


def test_rate_card_has_weekend_premium():
    rt = room_type("standard")
    d = pd.DatetimeIndex(["2024-03-12", "2024-03-15"])  # Tue, Fri, no events
    tue, fri = rate_card(rt, d)
    assert fri > tue


def test_kpis(history):
    k = summarize(history).iloc[0]
    assert k["adr"] == pytest.approx(history["revenue"].sum() / history["sold"].sum())
    assert k["revpar"] == pytest.approx(k["occupancy"] * k["adr"])


def test_features_complete(history):
    assert not build(history)[FEATURES].isna().any().any()


@pytest.mark.parametrize("name", ["poisson_glm", "xgboost"])
def test_models_predict_within_capacity_and_decrease_with_price(history, name):
    train, test = time_split(history, "2024-10-01")
    model = make_model(name).fit(train)
    pred = model.predict(test)
    assert (pred >= 0).all() and (pred <= test["rooms"].to_numpy() + 1e-9).all()
    low = model.predict(test.assign(price=test["price"] * 0.9))
    high = model.predict(test.assign(price=test["price"] * 1.1))
    assert (high <= low + 1e-6).all()
    assert evaluate(model, test)["wape"] < 0.3
