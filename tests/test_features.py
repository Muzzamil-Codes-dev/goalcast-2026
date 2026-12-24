"""Tests for feature engineering — correctness and leakage safety."""
from __future__ import annotations

import pandas as pd

from goalcast.features.build import FEATURE_COLUMNS
from goalcast.features.elo import EloEngine, add_elo_features
from goalcast.models.bundle import build_team_snapshot


def test_elo_winner_gains_points():
    eng = EloEngine()
    eng.update("A", "B", 3, 0, "Friendly", neutral=True)
    assert eng.get("A") > 1500 > eng.get("B")


def test_elo_expected_symmetry():
    assert abs(EloEngine.expected(1500, 1500) - 0.5) < 1e-9


def test_elo_features_are_pre_match():
    # First match for both teams must use the base rating (no leakage from its own result).
    df = pd.DataFrame({
        "match_date": pd.to_datetime(["2020-01-01", "2020-02-01"]),
        "home_team": ["A", "A"], "away_team": ["B", "B"],
        "home_score": [5, 0], "away_score": [0, 0],
        "tournament": ["Friendly", "Friendly"], "neutral": [True, True],
    })
    out = add_elo_features(df)
    assert out.iloc[0]["home_elo"] == 1500
    # second match should reflect the first result
    assert out.iloc[1]["home_elo"] > 1500


def test_build_features_has_no_nans(features: pd.DataFrame):
    assert set(FEATURE_COLUMNS).issubset(features.columns)
    assert features[FEATURE_COLUMNS].isna().sum().sum() == 0
    assert features["outcome"].isin([0, 1, 2]).all()


def test_team_snapshot_uses_the_latest_match_home_or_away():
    older_away = {"match_date": "2024-01-01", "home_team": "B", "away_team": "A"}
    newer_home = {"match_date": "2024-02-01", "home_team": "A", "away_team": "B"}
    stats = ("home_form", "home_gf", "home_ga", "away_form", "away_gf", "away_ga")
    feat = pd.DataFrame([  # newest first, so the function has to sort
        newer_home | dict.fromkeys(stats, 2.0),
        older_away | dict.fromkeys(stats, 1.0),
    ])

    snap = build_team_snapshot(feat)

    assert snap["A"] == {"form": 2.0, "gf": 2.0, "ga": 2.0}
    assert snap["B"] == {"form": 2.0, "gf": 2.0, "ga": 2.0}


def test_team_snapshot_keeps_the_table_order_for_same_day_matches():
    stats = ("home_form", "home_gf", "home_ga", "away_form", "away_gf", "away_ga")
    feat = pd.DataFrame([
        {"match_date": pd.Timestamp(2024, 1, 15 - i % 2), "home_team": "A", "away_team": "B"}
        | dict.fromkeys(stats, float(i))
        for i in range(100)
    ])

    # The last row dated the 15th, the later of the two days.
    assert build_team_snapshot(feat)["A"]["form"] == 98.0
