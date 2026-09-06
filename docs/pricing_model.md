# Pricing model

## The simulated hotel

100 rooms in three types (`ratewise/hotel.py`):

| Type | Rooms | Reference rate | Variable cost / occupied night | True own-price elasticity |
|---|---|---|---|---|
| standard | 60 | $110 | $24 | 1.9 |
| deluxe | 30 | $165 | $33 | 1.5 |
| suite | 10 | $290 | $58 | 1.1 |

Nightly booking requests are Poisson with a mean set by month, weekday, city
events, our price relative to the reference rate (constant elasticity) and
relative to the competitor set (elasticity 0.6). 8% of requests cancel. Rooms
sold = min(capacity, requests after cancellations). A fixed cost of $18 per
available room night is allocated for contribution reporting.

The hotel's current policy is a seasonal rate card (month factor, 10% weekend
premium, 15% event surcharge). About a third of historical nights carry a price
test of up to +/-15%; without that variation no model could separate the
effect of price from the effect of season.

## Demand model

Rows are (night, room type). Features: log price / reference rate, log price /
competitor rate, weekday, weekend flag, month, day-of-year terms, event flag,
room type and capacity. All are known when a rate is set.

- **Poisson GLM** (in use): log-linear demand with a price slope per room type.
  A first version shared one slope across types and was off by up to 0.5
  elasticity points per type.
- **XGBoost** with a Poisson objective and monotone (non-increasing) constraints
  on both price features.

The regressors predict the mean demand; rooms sold is reported as
E[min(capacity, Poisson(mean))], computed exactly.

Validation is out of time: trained on nights before 2025-04-01, scored on the
91 nights after. Besides accuracy, the learned arc elasticity at +/-5% of the
night's price is compared with the true one on nights below capacity, because
the optimiser depends on the slope more than on the level.

## Optimiser

For each night and room type, candidate rates on a $5 grid are scored with the
demand model and the rate with the highest expected contribution
((rate - variable cost) x expected rooms sold) is chosen, subject to:

- floor: variable cost x 1.5, 60% of the reference rate, and 75% of the competitor rate
- ceiling: 200% of the reference rate and 140% of the competitor rate
- fences: deluxe >= standard + $15, suite >= deluxe + $40

## Evaluation

On the held-out nights three policies get the same competitor rates: the rate
card, the optimiser with the trained model, and the optimiser with the true
demand curve ("oracle", the best any model could do under the same rules).
Outcomes are exact expectations under the true curve, so there is no sampling
noise. This only works because the data is simulated; on real data the
equivalent is an A/B or switchback test.

## Known gaps

- Learned elasticities are 0.3-0.4 points flatter than the truth; the
  optimiser therefore leaves some money on the table (see the README).
- No length-of-stay, booking-curve or overbooking logic: one decision per night.
- Competitor rates for future nights come from a simulated feed.
