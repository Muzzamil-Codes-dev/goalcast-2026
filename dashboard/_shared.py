"""Shared helpers for the Streamlit dashboard."""
from __future__ import annotations

import streamlit as st

from goalcast.api.predictor import Predictor
from goalcast.models.bundle import ModelBundle


@st.cache_resource
def get_predictor() -> Predictor | None:
    if not ModelBundle.exists():
        return None
    return Predictor.load()


def require_model() -> Predictor:
    predictor = get_predictor()
    if predictor is None:
        st.warning("No trained model found. Run `make pipeline` first, then refresh.")
        st.stop()
    return predictor


def pick_match(predictor: Predictor) -> tuple[str, str, bool]:
    """Two team pickers and a neutral-venue box. Stops the page if the teams are the same."""
    teams = predictor.teams
    # Start on the 2026 final; fall back to the first two teams.
    first = teams.index("Spain") if "Spain" in teams else 0
    second = teams.index("Argentina") if "Argentina" in teams else 1
    c1, c2, c3 = st.columns([2, 2, 1])
    home = c1.selectbox("Home team", teams, index=first)
    away = c2.selectbox("Away team", teams, index=second)
    neutral = c3.checkbox("Neutral venue", value=True)
    if home == away:
        st.info("Pick two different teams.")
        st.stop()
    return home, away, neutral
