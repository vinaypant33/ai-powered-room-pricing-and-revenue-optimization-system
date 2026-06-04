import pandas as pd
import pytest

from ratewise.app import create_app
from ratewise.hotel import room_type
from ratewise.optimize import Rules, candidate_grid, recommend


def test_candidate_grid_respects_guard_rails():
    nights = pd.DataFrame({"date": pd.to_datetime(["2025-01-07"]), "room_type": ["standard"],
                           "competitor_rate": [100.0]})
    rules = Rules()
    grid = candidate_grid(nights, rules)
    rt = room_type("standard")
    assert grid["price"].min() >= max(rt.variable_cost * 1.5, rt.ref_rate * 0.6, 75)
    assert grid["price"].max() <= min(rt.ref_rate * 2, 140)
    assert (grid["price"] % 5 == 0).all()


def test_optimiser_finds_the_known_best_price():
    nights = pd.DataFrame({"date": pd.to_datetime(["2025-01-07"]), "room_type": ["suite"],
                           "competitor_rate": [300.0]})
    # demand falls linearly: contribution (p - 58) * (40 - p / 10) peaks at p = 229
    rec = recommend(nights, lambda g: (40 - g["price"] / 10).clip(lower=0).to_numpy(), Rules(step=1))
    best = rec.iloc[0]["price"]
    lo = candidate_grid(nights, Rules(step=1))["price"].min()
    assert best == max(229, lo)


def test_rate_fences_hold(engine):
    rec = engine.recommendations(days=10)
    wide = rec.pivot(index="date", columns="room_type", values="price")
    assert (wide["deluxe"] >= wide["standard"] + 15).all()
    assert (wide["suite"] >= wide["deluxe"] + 40).all()


def test_model_policy_beats_rate_card_on_holdout(engine):
    s = engine.validation["policies"]["summary"].set_index("policy")
    assert s.loc["oracle", "contribution"] >= s.loc["model", "contribution"] - 1e-6
    assert s.loc["model", "contribution"] > s.loc["rate_card", "contribution"]


@pytest.fixture(scope="module")
def client(engine):
    app = create_app(engine)
    app.config["TESTING"] = True
    return app.test_client()


@pytest.mark.parametrize("url", ["/", "/pricing", "/pricing?days=5", "/curve?room=suite", "/impact"])
def test_pages(client, url):
    r = client.get(url)
    assert r.status_code == 200 and (b"<svg" in r.data or b"<table" in r.data)


def test_api(client):
    rec = client.get("/api/recommendations?days=3").get_json()
    assert len(rec) == 9 and {"price", "rate_card", "exp_sold"} <= set(rec[0])
    assert client.get("/api/recommendations?start=2024-02-01").status_code == 400
    assert client.get("/api/kpis?by=nope").status_code == 400
    assert client.get("/curve?room=penthouse").status_code == 404
