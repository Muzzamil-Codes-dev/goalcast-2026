"""Monitoring: realized performance (predicted vs actual) and data drift.

Realized performance only counts predictions that have a result filled in. Nothing fills
those in automatically yet.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from goalcast.data.db import Prediction, get_session
from goalcast.models.evaluate import classification_metrics

_OUTCOME_IDX = {"home_win": 0, "draw": 1, "away_win": 2}


def realized_performance() -> dict:
    """Log loss / Brier / accuracy on predictions whose real result is now known."""
    session = get_session()
    rows = session.query(Prediction).filter(Prediction.actual_outcome.isnot(None)).all()
    session.close()
    if not rows:
        return {"n_scored": 0, "message": "No settled predictions yet."}

    probs = np.array([[r.p_home_win, r.p_draw, r.p_away_win] for r in rows])
    probs /= probs.sum(axis=1, keepdims=True)
    y = np.array([_OUTCOME_IDX[r.actual_outcome] for r in rows])
    return {"n_scored": len(rows)} | classification_metrics(y, probs)


def _psi(reference: np.ndarray, current: np.ndarray, bins: int = 10) -> float:
    """Population Stability Index, with bins taken from the reference quantiles.

    A feature with only two values, such as home advantage, gets one bin for each.
    """
    values = np.unique(reference)
    if len(values) < 2:
        return 0.0
    if len(values) == 2:
        edges = np.array([values[0], values.mean(), values[1]])
    else:
        edges = np.unique(np.quantile(reference, np.linspace(0, 1, bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf  # count current values outside the reference range
    ref_pct = np.histogram(reference, bins=edges)[0] / len(reference) + 1e-6
    cur_pct = np.histogram(current, bins=edges)[0] / max(len(current), 1) + 1e-6
    return float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))


def data_drift(reference: pd.DataFrame, current: pd.DataFrame, columns: list[str]) -> dict:
    """PSI for each feature, and which ones are over the 0.2 drift threshold."""
    psi = {c: round(_psi(reference[c].to_numpy(), current[c].to_numpy()), 4) for c in columns}
    drifted = [c for c, v in psi.items() if v > 0.2]
    return {"psi": psi, "drifted_features": drifted}
