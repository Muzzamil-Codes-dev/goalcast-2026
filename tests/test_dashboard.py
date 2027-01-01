"""Tests for the dashboard."""
from __future__ import annotations

from pathlib import Path

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from goalcast.api.predictor import Predictor
from goalcast.models import dataset
from goalcast.models.bundle import ModelBundle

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


@pytest.mark.parametrize("page", ["5_Model_Performance.py", "6_Monitoring.py"])
def test_database_pages_work_on_an_empty_database(page, predictor, monkeypatch):
    def no_feature_table():
        raise FileNotFoundError("not needed for this test")

    monkeypatch.setattr(ModelBundle, "exists", staticmethod(lambda path=None: True))
    monkeypatch.setattr(Predictor, "load", classmethod(lambda cls: predictor))
    monkeypatch.setattr(dataset, "time_split", no_feature_table)  # the drift table
    st.cache_resource.clear()

    at = AppTest.from_file(str(DASHBOARD / "pages" / page), default_timeout=30).run()
    st.cache_resource.clear()

    assert not at.exception
