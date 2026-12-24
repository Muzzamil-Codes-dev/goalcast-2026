"""Decide whether a newly trained model replaces the one being served.

``train`` saves a candidate. ``promote`` makes it the production model if it beats the
Elo-only baseline and its log loss is at most 0.002 worse than the current production model's
on the held-out matches both were scored on. The very first model is always promoted, so there
is something to serve.
The API and dashboard only ever load the production model.
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

from goalcast.config import ARTIFACT_DIR
from goalcast.data.db import ModelRun, get_session, init_db
from goalcast.logging_conf import get_logger
from goalcast.models.bundle import BUNDLE_PATH

log = get_logger(__name__)

CANDIDATE_PATH = ARTIFACT_DIR / "candidate.joblib"
TOLERANCE = 0.002  # a fresher model may be this much worse in log loss and still replace it


def scorecard_path(bundle_path: Path) -> Path:
    return bundle_path.with_suffix(".json")


def save_scorecard(
    bundle_path: Path, version: str, log_loss: float, elo_log_loss: float, losses: dict[str, float]
) -> None:
    """Keep the held-out loss of every test match, so two models can be compared fairly."""
    scorecard_path(bundle_path).write_text(json.dumps({
        "version": version, "log_loss": log_loss, "elo_log_loss": elo_log_loss, "losses": losses,
    }))


def rejection_reason(candidate: dict, production: dict) -> str | None:
    """Why the candidate should not be promoted, or None if it should."""
    if candidate["log_loss"] >= candidate["elo_log_loss"]:
        return "it does not beat the Elo-only baseline"
    shared = candidate["losses"].keys() & production["losses"].keys()
    if not shared:
        return "it shares no test matches with the production model"
    new = sum(candidate["losses"][m] for m in shared) / len(shared)
    current = sum(production["losses"][m] for m in shared) / len(shared)
    log.info("On %d shared matches: candidate %.4f, production %.4f", len(shared), new, current)
    if new > current + TOLERANCE:
        return f"its log loss is {new:.4f}, against {current:.4f} for the production model"
    return None


def promote(candidate_path: Path = CANDIDATE_PATH, production_path: Path = BUNDLE_PATH) -> str | None:
    """Promote the candidate if it is good enough. Returns its version, or None."""
    if not candidate_path.exists():
        log.info("No candidate to promote. Run `make train` first.")
        return None
    candidate = json.loads(scorecard_path(candidate_path).read_text())
    current = scorecard_path(production_path)
    production = json.loads(current.read_text()) if current.exists() else None

    reason = rejection_reason(candidate, production) if production else None
    if production is None and candidate["log_loss"] >= candidate["elo_log_loss"]:
        log.warning("This first model does not beat the Elo-only baseline.")
    if reason:
        log.warning("Kept the production model. Rejected %s: %s.", candidate["version"], reason)
        return None

    shutil.copy2(candidate_path, production_path)
    shutil.copy2(scorecard_path(candidate_path), current)
    _record_promotion(candidate["version"])
    log.info("Promoted %s to production.", candidate["version"])
    return candidate["version"]


def _record_promotion(version: str) -> None:
    init_db()
    session = get_session()
    session.query(ModelRun).filter(ModelRun.stage == "production").update({"stage": "archived"})
    session.query(ModelRun).filter(ModelRun.version == version).update({"stage": "production"})
    session.commit()
    session.close()


def get_production() -> ModelRun | None:
    session = get_session()
    row = session.query(ModelRun).filter(ModelRun.stage == "production").first()
    session.close()
    return row


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--promote", action="store_true")
    args = parser.parse_args()
    if args.promote:
        promote()
