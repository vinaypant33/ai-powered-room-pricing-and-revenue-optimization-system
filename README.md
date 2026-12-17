# AI-Powered Room Pricing & Revenue Optimization System

A dynamic room-pricing system for a 100-room hotel: it learns how bookings
respond to price, season, events and competitor rates from booking history,
recommends a nightly rate per room type that maximises expected contribution
within commercial guard rails, and shows the results in a Flask app for the
revenue team (performance KPIs, a pricing calendar, price-response curves and
measured impact).

**My role:** Machine Learning Engineer

## What it does

- **Booking history** (`ratewise/simulate.py`): 18 months of nightly bookings
  for standard, deluxe and suite rooms under the hotel's seasonal rate card,
  with occasional price tests, competitor rates, cancellations and sell-outs.
  The true demand curve is known (`ratewise/hotel.py`), which is what makes the
  evaluation below possible.
- **Demand models** (`ratewise/demand.py`): a Poisson GLM with a price
  elasticity per room type, and a Poisson XGBoost model constrained to be
  non-increasing in price. Rooms sold is the capacity-capped expectation.
- **Elasticity check** (`ratewise/elasticity.py`): learned vs true price
  response on held-out nights.
- **Optimiser** (`ratewise/optimize.py`): scores a rate grid per night and room
  type; floors from cost, reference rate and competitor rate; ceilings; rate
  fences between room types.
- **Evaluation** (`ratewise/evaluate.py`): rate card vs model-driven pricing vs
  an oracle with the true demand curve, on nights the model never saw.
- **App** (`python -m ratewise serve`): Performance (occupancy, ADR, RevPAR,
  contribution per available room, vs last year), Pricing calendar (next
  weeks, colour = expected occupancy, change vs rate card), Price response (per
  night and room type) and Impact. JSON endpoints: `/api/recommendations`,
  `/api/kpis`, `/api/impact`. Charts are server-rendered SVG; no JavaScript
  libraries or CDNs.

Details: [`docs/pricing_model.md`](docs/pricing_model.md).

## Run it

Python 3.9+ with numpy, pandas, scikit-learn, xgboost and Flask (pytest for tests).

```bash
python -m ratewise evaluate                        # accuracy, elasticity check, policy comparison
python -m ratewise recommend --days 14             # recommendations.csv
python -m ratewise serve                           # http://127.0.0.1:5000
python -m ratewise simulate --out history.csv      # the booking history
python -m pytest -q
```

`evaluate` scores policies with the simulator's true demand, so it is only
meaningful on simulated history. On a real hotel the same comparison needs an
A/B or switchback test.

## Layout

```
ratewise/hotel.py         room types, costs, seasonality, true demand curve
ratewise/simulate.py      rate card, competitor rates, booking history
ratewise/kpis.py          occupancy, ADR, RevPAR, CPAR, lost demand
ratewise/features.py      pricing features
ratewise/demand.py        Poisson GLM and monotone XGBoost
ratewise/elasticity.py    learned vs true elasticity
ratewise/optimize.py      rate grid, guard rails, fences, price curves
ratewise/evaluate.py      policy comparison against true demand
ratewise/engine.py        history + model + recommendations for the app and CLI
ratewise/app.py, charts.py, templates/, static/   Flask app
tests/                    pytest suite (18 tests)
```

## Results on the simulated hotel (seed 4)

History, 2024-01-01 to 2025-06-30: occupancy 71.4%, ADR $146, RevPAR $105;
each room type sold out on 53-62 nights.

Out-of-time check, trained on nights before 2025-04-01 and scored on the 91
nights to 2025-06-30:

| Demand model | MAE (rooms per night and type) | WAPE | Bias |
|---|---|---|---|
| Poisson GLM | 3.42 | 14.2% | +2.0% |
| XGBoost (monotone) | 3.50 | 14.5% | +1.9% |

The GLM's learned elasticities are about 0.4 points flatter than the truth for
every room type (standard -2.02 vs -2.43, deluxe -1.61 vs -1.99, suite -1.14
vs -1.52). A first version with one shared price slope gave every room type
the same -1.92 and was off by up to 0.5.

Policies on the same held-out nights, scored with the true demand curve:

| Policy | Occupancy | ADR | RevPAR | Contribution | vs rate card |
|---|---|---|---|---|---|
| Rate card | 74.0% | $153 | $113 | $666,062 | |
| Model-driven (GLM) | 88.8% | $136 | $121 | $706,827 | **+6.1%** (revenue +7.1%) |
| Oracle (true curve) | 91.5% | $135 | $124 | $718,067 | +7.8% |

Model-driven pricing captures 78% of the gain the oracle shows is available
under the same guard rails. With XGBoost driving the optimiser the lift is
+3.5%: its flatter price response makes it too cautious. The current rate card
is too high for standard and deluxe on most nights and too low for suites,
whose guests are the least price-sensitive; the next three weeks'
recommendations are on average 8% below the card for standard, 7% below for
deluxe and 22% above for suites.

Switching rooms-sold predictions from min(capacity, mean) to the
capacity-capped Poisson expectation made them less biased near capacity (bias
+3.0% to +2.0%) but lowered the measured lift from +6.5% to +6.1%; the honest
forecast was kept.

All figures come from the simulator, not from a real hotel.

## Next steps

- Correct for sell-out censoring when fitting (a censored Poisson likelihood),
  which should steepen the learned price response
- Booking-curve model: re-price as the stay date approaches, by lead time
- Length-of-stay controls and overbooking against the cancellation rate
- Run as an A/B or switchback test before trusting the lift on real data
