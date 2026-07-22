"""Command line: python -m ratewise {simulate,evaluate,recommend,serve}."""
from __future__ import annotations

import argparse
import sys

import pandas as pd


def _engine(args):
    from .engine import Engine
    history = None
    if getattr(args, "history", None):
        history = pd.read_csv(args.history, parse_dates=["date"])
    return Engine(history=history, model_name=args.model, holdout_start=args.holdout, seed=args.seed)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="ratewise", description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("simulate", help="write the simulated booking history to CSV")
    s.add_argument("--out", default="history.csv")
    s.add_argument("--seed", type=int, default=4)

    for name, text in (("evaluate", "out-of-time accuracy, elasticity check and policy comparison"),
                       ("recommend", "recommended rates for upcoming nights"),
                       ("serve", "run the web app")):
        p = sub.add_parser(name, help=text)
        p.add_argument("--history", help="booking history CSV (default: simulate one)")
        p.add_argument("--model", default="poisson_glm", choices=["poisson_glm", "xgboost"])
        p.add_argument("--holdout", default="2025-04-01", help="first held-out night")
        p.add_argument("--seed", type=int, default=4)
        if name == "recommend":
            p.add_argument("--days", type=int, default=14)
            p.add_argument("--out", default="recommendations.csv")
        if name == "serve":
            p.add_argument("--host", default="127.0.0.1")
            p.add_argument("--port", type=int, default=5000)

    args = parser.parse_args(argv)

    if args.cmd == "simulate":
        from .simulate import simulate
        df = simulate(seed=args.seed)
        df.to_csv(args.out, index=False)
        print(f"wrote {len(df):,} night x room-type rows to {args.out}")
        return 0

    eng = _engine(args)
    if args.cmd == "evaluate":
        v = eng.validation
        fmt = lambda df: df.to_string(index=False, float_format=lambda x: f"{x:,.3f}")
        print("Demand model accuracy on held-out nights\n" + fmt(v["accuracy"]) + "\n")
        print(f"Price elasticity, {eng.model_name} vs true\n" + fmt(v["elasticity"]) + "\n")
        cols = ["policy", "revenue", "contribution", "occupancy", "adr", "revpar", "revenue_lift",
                "contribution_lift", "share_of_oracle_gain"]
        print("Policies on held-out nights (scored with true demand)\n" + fmt(v["policies"]["summary"][cols]))
        return 0

    if args.cmd == "recommend":
        rec = eng.recommendations(days=args.days)
        rec.to_csv(args.out, index=False)
        print(f"wrote {len(rec)} recommendations from {rec['date'].min().date()} to {args.out}")
        return 0

    from .app import create_app
    create_app(eng).run(host=args.host, port=args.port)
    return 0


if __name__ == "__main__":
    sys.exit(main())
