"""Export one evaluation run as the data behind the project site.

``python -m src.export_site`` runs the full backtest (baselines included, about
15 minutes) and writes ``site/data/swish.js``. Like ``src.report``, it exists
so that every number on the site is generated, never typed: the game you are
shown, the probability Swish gave it and the score it ended with all come from
the same held-out predictions the README reports.
"""

from __future__ import annotations

import json

import pandas as pd

from .config import ROOT, TIER_EDGES
from .evaluate import calibration_table
from .features import build_feature_frame, load_games
from .predict import make_model, run

# A script rather than JSON, so the page also works opened straight from disk.
SITE_DATA = ROOT / "site" / "data" / "swish.js"

STATS = {
    "fg": "field goals made",
    "fga": "field goal attempts",
    "fg%": "field goal %",
    "3p": "threes made",
    "3p%": "three-point %",
    "fta": "free throw attempts",
    "ftr": "free throw rate",
    "ts%": "true shooting %",
    "efg%": "effective FG %",
    "usg%": "usage %",
    "ast": "assists",
    "pts": "points",
    "stl": "steals",
    "stl%": "steal %",
    "tov": "turnovers",
    "tov%": "turnover %",
    "drb": "defensive rebounds",
    "ortg": "offensive rating",
    "drtg": "defensive rating",
    "gmsc": "game score",
}


def describe_feature(name: str) -> dict:
    """Turn a column like ``stl%_max_opp_10_x`` into words a reader can follow.

    Suffixes, read from the right: ``_x`` the team's own form, ``_y`` the
    upcoming opponent's; ``_10`` a 10-game average (none means the last game
    alone); ``_opp`` the stat its opponents put up; ``_max`` the best individual
    figure on the floor that night rather than the team total.
    """
    if name == "home_next":
        return {"side": "venue", "window": "next game", "label": "playing at home"}
    parts = name.split("_")
    side = "team"
    if parts[-1] in ("x", "y"):
        side = "team" if parts.pop() == "x" else "opponent"
    window = "last game"
    if parts[-1] == "10":
        parts.pop()
        window = "last 10"
    allowed = parts[-1] == "opp"
    if allowed:
        parts.pop()
    best = parts[-1] == "max"
    if best:
        parts.pop()
    stat = STATS.get(parts[0], parts[0])
    label = stat
    if best:
        label = f"best player's {stat}"
    if allowed:
        label = f"{label} allowed"
    return {"side": side, "window": window, "label": label}


def game_context(games: pd.DataFrame) -> pd.DataFrame:
    """Each team's score and the last 10 results on record going into every game."""
    df = games.sort_values("date").copy()
    df["won"] = df["won"].astype(bool)
    rows = []
    for (_, _), g in df.groupby(["Team", "season"], sort=False):
        results = g["won"].tolist()
        for i, (idx, row) in enumerate(g.iterrows()):
            before = results[:i]
            rows.append(
                {"idx": idx, "form": "".join("W" if r else "L" for r in before[-10:])}
            )
    ctx = pd.DataFrame(rows).set_index("idx")
    return df.join(ctx)[["Team", "date", "pts", "pts_opp", "form"]]


def export(results: dict) -> dict:
    reconciled = results["reconciled"]
    home = reconciled[reconciled["home_next"] == 1].copy()

    ctx = game_context(load_games()).set_index(["Team", "date"])
    games = []
    for _, r in home.sort_values("date_next").iterrows():
        h = ctx.loc[(r["Team_x"], r["date_next"])]
        a = ctx.loc[(r["Team_opp_next_x"], r["date_next"])]
        games.append(
            [
                r["date_next"],
                int(r["season"]),
                r["Team_x"],
                r["Team_opp_next_x"],
                round(float(r["prob"]), 4),
                int(h["pts"]),
                int(a["pts"]),
                h["form"],
                a["form"],
            ]
        )

    # The weights of the model as it stands after the last season: trained on
    # every season, the one that would be used to call next season's games.
    full_model = make_model()
    full = build_feature_frame()
    full = full[full["target"] != 2]
    full_model.fit(full[results["predictors"]], full["target"])
    weights = [
        {"feature": f, "weight": round(float(w), 4), **describe_feature(f)}
        for f, w in zip(results["predictors"], full_model.coef_[0])
    ]

    calib = calibration_table(reconciled)
    pre, post = results["pre_reconciliation"], results["post_reconciliation"]
    ladder = [
        {"model": "Coin flip", "accuracy": 0.5},
        {"model": "Last game's box score", "accuracy": results["raw_features"]["accuracy"]},
        {"model": "Always pick the home team", "accuracy": results["home_court"]},
        *[
            {"model": f"XGBoost, {label}", "accuracy": s["accuracy"], "auc": s["auc"]}
            for label, s in results["xgboost"].items()
        ],
        {"model": "Logistic regression", **pre},
        {"model": "Swish (reconciled)", **post},
    ]

    return {
        "summary": {
            "games": len(games),
            "predictions": pre["n"],
            "team_games": len(load_games()),
            "rows": results["n_rows"],
            "candidates": results["n_candidates"],
            "accuracy": post["accuracy"],
            "auc": post["auc"],
            "brier": post["brier"],
            "ece": results["ece_post"],
            "home_court": results["home_court"],
            "contradictions_before": results["contradiction_rate_before"],
            "contradictions_after": results["contradiction_rate_after"],
            "tier_edges": list(TIER_EDGES),
        },
        "ladder": ladder,
        "tiers": [
            {"tier": t["tier"].split()[0], "n": int(t["n"]), "accuracy": float(t["accuracy"])}
            for _, t in results["tiers"].iterrows()
        ],
        "calibration": [
            {
                "n": int(c["n"]),
                "predicted": round(float(c["mean_predicted"]), 4),
                "observed": round(float(c["observed"]), 4),
            }
            for _, c in calib.iterrows()
        ],
        "seasons": [
            {
                "season": int(s["season"]),
                "n": int(s["n"]),
                "accuracy": float(s["accuracy"]),
                "home_court": float(s["home_court"]),
                "auc": float(s["auc"]),
            }
            for _, s in results["seasons"].iterrows()
        ],
        "weights": weights,
        "games_columns": [
            "date", "season", "home", "away", "p_home",
            "home_pts", "away_pts", "home_form", "away_form",
        ],
        "games": games,
    }


def main() -> None:
    data = export(run())
    SITE_DATA.parent.mkdir(parents=True, exist_ok=True)
    SITE_DATA.write_text("window.SWISH = " + json.dumps(data, separators=(",", ":")) + ";\n")
    print(f"Wrote {SITE_DATA.relative_to(ROOT)} ({len(data['games']):,} games)")


if __name__ == "__main__":
    main()
