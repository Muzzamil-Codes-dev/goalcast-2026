"""API tests using FastAPI's TestClient with a dependency-overridden predictor."""
from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from goalcast.api.deps import get_predictor
from goalcast.api.main import app
from goalcast.config import settings
from goalcast.data.db import Prediction, get_session
from goalcast.models.bundle import ModelBundle
from goalcast.simulation.world_cup import GROUPS_2026


@pytest.fixture()
def client(predictor):
    app.dependency_overrides[get_predictor] = lambda: predictor
    yield TestClient(app)
    app.dependency_overrides.clear()


def test_health():
    assert TestClient(app).get("/health").json()["status"] == "ok"


def test_predict_match(client, predictor):
    home, away = predictor.teams[0], predictor.teams[1]
    r = client.post("/predict/match", json={"home_team": home, "away_team": away, "neutral": True})
    assert r.status_code == 200
    body = r.json()
    assert abs(body["p_home_win"] + body["p_draw"] + body["p_away_win"] - 1.0) < 1e-6


def test_predict_scoreline(client, predictor):
    r = client.post("/predict/scoreline",
                    json={"home_team": predictor.teams[0], "away_team": predictor.teams[1]})
    assert r.status_code == 200
    assert "top_scores" in r.json()


def test_simulate_group(client, predictor):
    r = client.post("/simulate/group", json={"teams": predictor.teams[:4], "n_sims": 200})
    assert r.status_code == 200
    assert len(r.json()["results"]) == 4


def test_simulate_tournament(client):
    r = client.post("/simulate/tournament", json={"n_sims": 100})
    assert r.status_code == 200
    assert len(r.json()["results"]) == 48


def test_simulate_tournament_rejects_wrong_groups(client):
    r = client.post("/simulate/tournament", json={"groups": {"A": ["Spain"]}, "n_sims": 100})
    assert r.status_code == 422


def test_predictions_are_logged_to_a_temporary_database(client, predictor, tmp_path):
    assert str(tmp_path) in settings.database_url
    client.post("/predict/match",
                json={"home_team": predictor.teams[0], "away_team": predictor.teams[1]})
    session = get_session()
    assert session.query(Prediction).count() == 1
    session.close()


@pytest.mark.parametrize("path", ["/predict/match", "/predict/scoreline", "/explain"])
@pytest.mark.parametrize("home,away", [("Brazzil", "Argentina"), ("Argentina", "Brazzil")])
def test_match_endpoints_reject_unknown_teams(client, path, home, away):
    r = client.post(path, json={"home_team": home, "away_team": away})
    assert r.status_code == 422
    assert "Brazzil" in r.json()["detail"]


@pytest.mark.parametrize("path", ["/predict/match", "/predict/scoreline", "/explain"])
def test_match_endpoints_reject_a_team_against_itself(client, path):
    r = client.post(path, json={"home_team": "Argentina", "away_team": "Argentina"})
    assert r.status_code == 422
    assert "Argentina" in r.json()["detail"]


@pytest.mark.parametrize("teams,problem", [
    (["Argentina", "Brazil", "Brazzil"], "Brazzil"),
    (["Argentina", "Brazil", "Brazil"], "Brazil"),
])
def test_simulate_group_rejects_bad_teams(client, teams, problem):
    r = client.post("/simulate/group", json={"teams": teams, "n_sims": 100})
    assert r.status_code == 422
    assert problem in r.json()["detail"]


def test_simulate_tournament_rejects_unknown_teams(client):
    groups = {name: list(teams) for name, teams in GROUPS_2026.items()}
    groups["C"][0] = "Brazzil"
    r = client.post("/simulate/tournament", json={"groups": groups, "n_sims": 100})
    assert r.status_code == 422
    assert "Brazzil" in r.json()["detail"]


def test_missing_model_message_gives_a_command_that_fixes_it(monkeypatch):
    monkeypatch.setattr(ModelBundle, "exists", staticmethod(lambda path=None: False))
    get_predictor.cache_clear()

    detail = TestClient(app).get("/teams").json()["detail"]

    assert "make pipeline" in detail
    assert "goalcast.models.train" not in detail


@pytest.mark.parametrize("path", ["/metrics", "/model/info"])
def test_database_endpoints_work_on_an_empty_database(client, path):
    assert client.get(path).status_code == 200
