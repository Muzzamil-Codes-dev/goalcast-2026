"""Tests for deciding which model is served."""
from __future__ import annotations

import json

import pytest

from goalcast.data import ingest
from goalcast.models import registry


def scorecard(losses: dict[str, float], log_loss: float = 0.85, elo: float = 0.87) -> dict:
    return {"version": "new", "log_loss": log_loss, "elo_log_loss": elo, "losses": losses}


def test_candidate_must_beat_elo():
    production = scorecard({"m": 0.5})
    assert "Elo" in registry.rejection_reason(scorecard({"m": 0.5}, log_loss=0.9), production)
    assert registry.rejection_reason(scorecard({"m": 0.5}), production) is None


def test_models_are_compared_on_the_same_matches():
    production = scorecard({"a": 0.8, "b": 0.8})
    # Match c was hard to call, but production was never scored on it.
    assert registry.rejection_reason(scorecard({"a": 0.8, "b": 0.8, "c": 3.0}), production) is None
    assert "log loss" in registry.rejection_reason(scorecard({"a": 0.9, "b": 0.9}), production)
    assert "no test matches" in registry.rejection_reason(scorecard({"z": 0.1}), production)


def test_promote_replaces_only_with_a_good_model(tmp_path, monkeypatch):
    monkeypatch.setattr(registry, "_record_promotion", lambda version: None)
    candidate, production = tmp_path / "candidate.joblib", tmp_path / "production.joblib"
    assert registry.promote(candidate, production) is None

    def train(name: str, loss: float) -> None:
        candidate.write_text(name)
        registry.save_scorecard(candidate, name, loss, 0.9, {"m": loss})

    # The first model is served even if it is weak, or the app would have nothing to load.
    train("weak", 0.95)
    assert registry.promote(candidate, production) == "weak"
    train("first", 0.80)
    assert registry.promote(candidate, production) == "first"
    train("worse", 0.85)
    assert registry.promote(candidate, production) is None
    assert production.read_text() == "first"
    train("better", 0.75)
    assert registry.promote(candidate, production) == "better"
    assert json.loads(registry.scorecard_path(production).read_text())["version"] == "better"


def test_made_up_data_can_be_refused(monkeypatch):
    monkeypatch.setattr(ingest, "_download_public", lambda: None)
    monkeypatch.setattr(ingest.settings, "allow_synthetic", False)
    with pytest.raises(RuntimeError, match="unavailable"):
        ingest.load_raw()
