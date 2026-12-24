"""Tests for the dashboard's shared match pickers."""
from __future__ import annotations

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

DASHBOARD = Path(__file__).resolve().parents[1] / "dashboard"


def picker_page(teams):
    from types import SimpleNamespace

    from _shared import pick_match

    pick_match(SimpleNamespace(teams=teams))


@pytest.fixture(autouse=True)
def dashboard_on_path(monkeypatch):
    monkeypatch.syspath_prepend(str(DASHBOARD))


def run_pickers(teams: list[str]) -> AppTest:
    return AppTest.from_function(picker_page, args=(teams,)).run()


@pytest.mark.parametrize("teams,expected", [
    (["Abkhazia", "Argentina", "Spain"], ["Spain", "Argentina"]),
    (["Abkhazia", "Afghanistan"], ["Abkhazia", "Afghanistan"]),
    (["Argentina", "Brazil"], ["Argentina", "Brazil"]),
    (["Brazil", "Spain"], ["Brazil", "Spain"]),
])
def test_pickers_start_on_the_final_when_both_teams_exist(teams, expected):
    assert [box.value for box in run_pickers(teams).selectbox] == expected


def test_pickers_stop_when_a_team_plays_itself():
    at = run_pickers(["Abkhazia", "Argentina", "Spain"])
    at.selectbox[1].select("Spain").run()

    assert at.info[0].value == "Pick two different teams."
