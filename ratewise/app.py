"""Flask app: performance reporting, the pricing calendar, price-response curves and impact."""
from __future__ import annotations

import pandas as pd
from flask import Flask, jsonify, render_template, request

from .charts import grouped_columns
from .engine import Engine
from .hotel import FIXED_COST_PER_ROOM_NIGHT, ROOM_TYPES
from .kpis import by_room_type, demand_lost, monthly, summarize

NAV = [("performance", "Performance")]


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
