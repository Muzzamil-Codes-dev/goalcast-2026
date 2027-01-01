"""Tests for the classifier, Poisson model, and predictor."""
from __future__ import annotations

import numpy as np
import pandas as pd

from goalcast.models.poisson import PoissonGoals


def test_classifier_probs_sum_to_one(predictor):
    pred = predictor.predict_match("Brazil", "Qatar", neutral=True) if \
        "Brazil" in predictor.teams else predictor.predict_match(
            predictor.teams[0], predictor.teams[1], neutral=True)
    total = pred["p_home_win"] + pred["p_draw"] + pred["p_away_win"]
    assert abs(total - 1.0) < 1e-6


def test_poisson_expected_goals_positive(bundle):
    a, b = bundle.teams[0], bundle.teams[1]
    lam_h, lam_a = bundle.poisson.expected_goals(a, b)
    assert lam_h > 0 and lam_a > 0


def test_scoreline_matrix_normalised(bundle):
    a, b = bundle.teams[0], bundle.teams[1]
    mat = bundle.poisson.scoreline_matrix(a, b)
    assert abs(mat.sum() - 1.0) < 1e-6
    probs = bundle.poisson.outcome_probs(a, b)
    assert abs(sum(probs.values()) - 1.0) < 1e-6


def test_stronger_team_more_likely_to_win(bundle):
    # team[0] has highest synthetic strength among the kept teams
    strong, weak = bundle.teams[0], bundle.teams[-1]
    p_strong = bundle.poisson.outcome_probs(strong, weak)["p_home_win"]
    p_weak = bundle.poisson.outcome_probs(weak, strong)["p_home_win"]
    assert p_strong > p_weak


def test_predict_scoreline_top_scores(predictor):
    res = predictor.predict_scoreline(predictor.teams[0], predictor.teams[1], neutral=True)
    probs = [s["prob"] for s in res["top_scores"]]
    assert len(probs) > 0
    assert probs == sorted(probs, reverse=True)  # ranked most-likely first
    assert all(0 <= p <= 1 for p in probs)


def test_recent_matches_count_more():
    # Alpha beat Beta 3-0 every week long ago, then lost 0-3 every week recently.
    old = pd.date_range("2000-01-01", periods=40, freq="7D")
    recent = pd.date_range("2024-01-01", periods=40, freq="7D")
    matches = pd.DataFrame({
        "match_date": [*old, *recent], "home_team": "Alpha", "away_team": "Beta",
        "home_score": [3] * 40 + [0] * 40, "away_score": [0] * 40 + [3] * 40, "neutral": True,
    })
    forgets = PoissonGoals(half_life_years=3).fit(matches).outcome_probs("Alpha", "Beta", True)
    remembers = PoissonGoals(half_life_years=1000).fit(matches).outcome_probs("Alpha", "Beta", True)
    assert forgets["p_away_win"] > 0.9
    assert remembers["p_away_win"] < 0.6


def test_goals_model_learns_the_draw_correction():
    rng = np.random.default_rng(0)
    goals = rng.poisson(1.1, (4000, 2))
    # Turn some 1-0 and 0-1 results into 0-0 and 1-1, which plain Poisson cannot explain.
    narrow = (goals.sum(axis=1) == 1) & (rng.random(4000) < 0.3)
    goals[narrow] = rng.integers(0, 2, narrow.sum())[:, None]
    matches = pd.DataFrame({
        "match_date": pd.Timestamp("2024-01-01"), "home_team": rng.choice(["A", "B"], 4000),
        "away_team": rng.choice(["C", "D"], 4000), "home_score": goals[:, 0],
        "away_score": goals[:, 1], "neutral": True,
    })
    assert PoissonGoals().fit(matches).rho < -0.03
