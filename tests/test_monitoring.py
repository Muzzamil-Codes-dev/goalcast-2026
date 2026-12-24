"""Tests for realized performance and drift."""
from __future__ import annotations

import numpy as np

from goalcast.data.db import Prediction, get_session, init_db
from goalcast.models.evaluate import classification_metrics
from goalcast.monitoring.drift import _psi, realized_performance


def test_realized_performance_matches_the_evaluation_metrics():
    settled = [((0.7, 0.2, 0.1), "home_win"), ((0.6, 0.3, 0.1), "away_win")]
    init_db()
    session = get_session()
    for (p_home, p_draw, p_away), outcome in settled:
        session.add(Prediction(
            home_team="A", away_team="B", model_name="m", model_version="v",
            p_home_win=p_home, p_draw=p_draw, p_away_win=p_away, actual_outcome=outcome,
        ))
    session.commit()
    session.close()

    expected = classification_metrics(np.array([0, 2]), np.array([p for p, _ in settled]))
    assert realized_performance() == {"n_scored": 2} | expected


def test_psi_counts_values_outside_the_reference_range():
    reference = np.arange(100.0)
    current = np.array([-50.0] * 30 + [500.0] * 70)

    psi = _psi(reference, current)
    assert psi > 0.2
    assert psi == _psi(reference, current.clip(0, 99))


def test_psi_sees_a_shift_in_a_two_valued_feature():
    reference = np.array([1.0] * 75 + [0.0] * 25)
    current = np.array([1.0] * 10 + [0.0] * 90)

    assert _psi(reference, current) > 0.2
    assert _psi(reference, reference) == 0.0
