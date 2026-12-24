"""Serializable model bundle — everything the API needs to score any matchup offline."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from goalcast.config import ARTIFACT_DIR
from goalcast.models.poisson import PoissonGoals

BUNDLE_PATH = ARTIFACT_DIR / "model_bundle.joblib"


@dataclass
class ModelBundle:
    version: str
    feature_columns: list[str]
    classifier: Any  # CalibratedClassifierCV
    poisson: PoissonGoals
    elo_ratings: dict[str, float]
    team_snapshot: dict[str, dict[str, float]]
    teams: list[str]
    metrics: dict[str, float] = field(default_factory=dict)

    def save(self, path: Path | None = None) -> Path:
        path = path or BUNDLE_PATH
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)
        return path

    @staticmethod
    def load(path: Path | None = None) -> ModelBundle:
        return joblib.load(path or BUNDLE_PATH)

    @staticmethod
    def exists(path: Path | None = None) -> bool:
        return (path or BUNDLE_PATH).exists()


def build_team_snapshot(feat: pd.DataFrame) -> dict[str, dict[str, float]]:
    """Each team's form and goal averages from its latest match, home or away.

    These are the values going into that match, so its own result is not included.
    """
    snap: dict[str, dict[str, float]] = {}
    # A stable sort keeps the table's order for matches played on the same day.
    for r in feat.sort_values("match_date", kind="stable").itertuples(index=False):
        snap[r.home_team] = {
            "form": float(r.home_form), "gf": float(r.home_gf), "ga": float(r.home_ga),
        }
        snap[r.away_team] = {
            "form": float(r.away_form), "gf": float(r.away_gf), "ga": float(r.away_ga),
        }
    return snap
