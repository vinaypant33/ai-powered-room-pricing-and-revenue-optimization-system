"""Flask app: performance reporting, the pricing calendar, price-response curves and impact."""
from __future__ import annotations

import pandas as pd
from flask import Flask, jsonify, render_template, request

from .charts import grouped_columns, policy_bars, response_curve
from .engine import Engine
from .hotel import FIXED_COST_PER_ROOM_NIGHT, ROOM_TYPES
from .kpis import by_room_type, demand_lost, monthly, summarize

NAV = [("performance", "Performance"), ("pricing", "Pricing calendar"), ("curve", "Price response"), ("impact", "Impact")]


def create_app(engine: Engine | None = None) -> Flask:
    app = Flask(__name__)
    eng = engine or Engine()
    app.config["ENGINE"] = eng

    @app.context_processor
    def nav():
        return {"nav": NAV}

    @app.route("/")
    def performance():
        h = eng.history
        window = 90
        last = eng.last_night
        cur = h[h["date"] > last - pd.Timedelta(days=window)]
        prev = h[(h["date"] > last - pd.Timedelta(days=window + 364)) & (h["date"] <= last - pd.Timedelta(days=364))]
        a, b = summarize(cur).iloc[0], summarize(prev).iloc[0] if len(prev) else None

        def card(label, key, fmt):
            delta = None if b is None else float(a[key] / b[key] - 1)
            return {"label": label, "value": fmt.format(a[key]), "delta": delta}

        cards = [card("Occupancy", "occupancy", "{:.1%}"), card("ADR", "adr", "${:,.0f}"),
                 card("RevPAR", "revpar", "${:,.0f}"), card("CPAR", "cpar", "${:,.0f}")]
        months = monthly(h)["month"].tolist()
        series = {rt.name: monthly(h, rt.name)["revpar"].tolist() for rt in ROOM_TYPES}
        types = by_room_type(h).merge(demand_lost(h), on="room_type")
        types["rooms"] = types["room_type"].map({rt.name: rt.rooms for rt in ROOM_TYPES})
        return render_template("performance.html", cards=cards, window=window, last_night=last.date(),
                               first_night=h["date"].min().date(), by_type=types.to_dict("records"),
                               revpar_chart=grouped_columns([m[2:] for m in months], series),
                               fixed_cost=FIXED_COST_PER_ROOM_NIGHT)

    def shade(occ: float) -> str:
        """Sand at low expected occupancy to sage-green when full."""
        t = max(0.0, min((occ - 0.4) / 0.6, 1.0))
        r, g, b = (round(a + (c - a) * t) for a, c in zip((250, 240, 225), (165, 205, 190)))
        return f"rgb({r},{g},{b})"

    def parse_start(value: str | None) -> pd.Timestamp:
        default = eng.last_night + pd.Timedelta(days=1)
        if not value:
            return default
        start = pd.Timestamp(value)
        if start <= eng.last_night:
            raise ValueError("pricing is for nights after the booking history ends")
        return start

    @app.route("/pricing")
    def pricing():
        try:
            start = parse_start(request.args.get("start"))
        except ValueError as exc:
            return render_template("base.html"), 400
        days = min(max(int(request.args.get("days", 21)), 1), 60)
        rec = eng.recommendations(start, days)
        cells = {(r["room_type"], r["date"]): r for r in rec.to_dict("records")}
        totals = {"occupancy": rec["exp_sold"].sum() / rec["rooms"].sum(), "revenue": rec["exp_revenue"].sum(),
                  "adr": rec["exp_revenue"].sum() / rec["exp_sold"].sum(),
                  "above": int((rec["vs_rate_card"] > 0).sum()), "cells": len(rec)}
        return render_template("pricing.html", start=start.date(), days=days, cells=cells, totals=totals,
                               dates=sorted(rec["date"].unique()), room_types=[rt.name for rt in ROOM_TYPES],
                               shade=shade)

    @app.route("/curve")
    def curve():
        room = request.args.get("room", "standard")
        if room not in {rt.name for rt in ROOM_TYPES}:
            return render_template("base.html"), 404
        try:
            date = parse_start(request.args.get("date"))
        except ValueError:
            date = eng.last_night + pd.Timedelta(days=1)
        c, context = eng.curve(date, room)
        best = c.loc[c["objective"].idxmax()]
        chart = response_curve(c["price"].tolist(), c["exp_sold"].tolist(), c["exp_contribution"].tolist(),
                               int(c["rooms"].iloc[0]), {"recommended": best["price"], "rate card": context["rate_card"],
                                                         "competitor": context["competitor_rate"]})
        return render_template("curve.html", room=room, date=date, chart=chart, best=best, context=context,
                               lo=c["price"].min(), hi=c["price"].max(), room_types=[rt.name for rt in ROOM_TYPES])

    @app.route("/api/recommendations")
    def api_recommendations():
        try:
            start = parse_start(request.args.get("start"))
        except ValueError as exc:
            return jsonify(error=str(exc)), 400
        days = min(max(int(request.args.get("days", 14)), 1), 60)
        rec = eng.recommendations(start, days)
        rec["date"] = rec["date"].dt.strftime("%Y-%m-%d")
        cols = ["date", "room_type", "price", "rate_card", "competitor_rate", "exp_sold", "occupancy",
                "exp_revenue", "exp_contribution"]
        return jsonify(rec[cols].round(2).to_dict("records"))

    @app.route("/impact")
    def impact():
        v = eng.validation
        summary = v["policies"]["summary"]
        rows = summary.set_index("policy")
        return render_template(
            "impact.html", summary=summary.to_dict("records"), model=rows.loc["model"], card=rows.loc["rate_card"],
            bars=policy_bars([p.replace("_", " ") for p in summary["policy"]], summary["contribution"].tolist()),
            accuracy=v["accuracy"].to_dict("records"), elasticity=v["elasticity"].to_dict("records"),
            model_name=eng.model_name, holdout_start=eng.holdout_start, last_night=eng.last_night.date(),
            n_nights=eng.test["date"].nunique())

    @app.route("/api/impact")
    def api_impact():
        return jsonify(eng.validation["policies"]["summary"].to_dict("records"))

    @app.route("/api/kpis")
    def api_kpis():
        by = request.args.get("by", "room_type")
        if by == "month":
            df = monthly(eng.history)
        elif by == "room_type":
            df = by_room_type(eng.history)
        else:
            return jsonify(error="by must be month or room_type"), 400
        return jsonify(df.to_dict("records"))

    return app
