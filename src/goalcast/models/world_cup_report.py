"""Score the World Cup forecast against what happened.

Everything is trained on matches played before the opening game, and nothing is updated
during the tournament: team ratings, form and goals model stay as they were that morning.

Run after ``make ingest``::

    python -m goalcast.models.world_cup_report
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from goalcast.api.predictor import Predictor
from goalcast.config import ROOT, settings
from goalcast.features.build import FEATURE_COLUMNS, build_features
from goalcast.features.elo import current_ratings
from goalcast.logging_conf import get_logger
from goalcast.models.baseline import EloBaseline, MajorityBaseline
from goalcast.models.bundle import ModelBundle, build_team_snapshot
from goalcast.models.classifier import train_classifier
from goalcast.models.dataset import time_split
from goalcast.models.evaluate import classification_metrics, poisson_proba
from goalcast.models.poisson import PoissonGoals
from goalcast.simulation.monte_carlo import simulate_world_cup

log = get_logger(__name__)
OPENING_DAY, FINAL_DAY = "2026-06-11", "2026-07-19"
RESULTS_PATH = ROOT / "docs" / "results" / "world_cup_2026.json"
N_SIMS = 100_000


def compare_models(
    train: pd.DataFrame, test: pd.DataFrame, test_features: pd.DataFrame, poisson: PoissonGoals
) -> dict[str, np.ndarray]:
    """Every model's win/draw/loss probabilities for the test matches."""
    X, y = train[FEATURE_COLUMNS], train["outcome"]
    return {
        "Always guess the usual rates": MajorityBaseline().fit(X, y).predict_proba(test_features),
        "Elo rating only": EloBaseline().fit(X, y).predict_proba(test_features),
        "XGBoost": train_classifier(X, y).predict_proba(test_features),
        "Goals model": poisson_proba(poisson, test),
    }


def gain_interval(y: np.ndarray, proba: np.ndarray, baseline: np.ndarray) -> list[float]:
    """95% interval for how much lower the log loss is than the baseline's (bootstrap)."""
    rows = np.arange(len(y))
    gain = np.log(proba[rows, y].clip(1e-15)) - np.log(baseline[rows, y].clip(1e-15))
    picks = np.random.default_rng(0).integers(0, len(y), (5000, len(y)))
    return [round(float(v), 4) for v in np.percentile(gain[picks].mean(axis=1), [2.5, 97.5])]


def score_table(y: pd.Series, probabilities: dict[str, np.ndarray]) -> list[dict]:
    outcomes, elo = y.to_numpy(), probabilities["Elo rating only"]
    return [
        {"model": name}
        | {k: round(v, 6) for k, v in classification_metrics(outcomes, proba).items()}
        | {"gain_over_elo_95": gain_interval(outcomes, proba, elo)}
        for name, proba in probabilities.items()
    ]


def world_cup_report(matches: pd.DataFrame) -> dict:
    before = matches[matches["match_date"] < OPENING_DAY]
    played = matches[
        (matches["tournament"] == "FIFA World Cup")
        & matches["match_date"].between(OPENING_DAY, FINAL_DAY)
    ].reset_index(drop=True)
    if len(played) != 104:
        raise ValueError(f"Expected 104 World Cup matches, found {len(played)}. Run `make ingest`.")

    poisson = PoissonGoals().fit(before)
    frozen = Predictor(ModelBundle(
        version="pre-tournament", feature_columns=FEATURE_COLUMNS, classifier=None, poisson=poisson,
        elo_ratings=current_ratings(before), team_snapshot=build_team_snapshot(before),
        teams=poisson.teams,
    ))
    features = pd.concat([
        frozen.feature_row(r.home_team, r.away_team, bool(r.neutral))
        for r in played.itertuples(index=False)
    ], ignore_index=True)
    probabilities = compare_models(before, played, features, poisson)

    forecast = simulate_world_cup(poisson, n_sims=N_SIMS, seed=2026)
    return {
        "trained_on_matches_before": OPENING_DAY,
        "matches": len(played),
        "scores": score_table(played["outcome"], probabilities),
        "simulations": N_SIMS,
        "forecast": forecast.round(4).to_dict(orient="records"),
    }


def main() -> None:
    matches = build_features()
    split = time_split(matches)
    report = world_cup_report(matches)
    probabilities = compare_models(
        split.train, split.test, split.X_test, PoissonGoals().fit(split.train)
    )
    report["recent_matches"] = {
        "from": settings.test_split_date,
        "to": str(split.test["match_date"].max().date()),
        "matches": len(split.test),
        "scores": score_table(split.y_test, probabilities),
    }
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    for title, scores in (
        ("World Cup 2026", report["scores"]),
        ("All matches since " + settings.test_split_date, report["recent_matches"]["scores"]),
    ):
        log.info("%s\n%s", title, pd.DataFrame(scores).to_string(index=False))
    log.info("Saved %s", RESULTS_PATH)


if __name__ == "__main__":
    main()
