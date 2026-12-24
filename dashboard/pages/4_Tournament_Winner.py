"""The World Cup forecast, how it did, and a fresh simulation."""
from __future__ import annotations

import json

import pandas as pd
import plotly.express as px
import streamlit as st

from _shared import require_model
from goalcast.models.world_cup_report import RESULTS_PATH
from goalcast.simulation.monte_carlo import simulate_world_cup

STAGES = {
    "p_champion": "Win the tournament",
    "p_final": "Reach the final",
    "p_semi_final": "Reach the semi-finals",
    "p_quarter_final": "Reach the quarter-finals",
    "p_round_of_16": "Reach the last 16",
    "p_round_of_32": "Get out of the group",
}


def show_forecast(forecast: pd.DataFrame, key: str) -> None:
    stage = st.selectbox("Chance to", list(STAGES), format_func=STAGES.get, key=key)
    top = forecast.sort_values(stage, ascending=False).head(12)
    fig = px.bar(top, x=stage, y="team", orientation="h", text_auto=".1%")
    fig.update_traces(marker_color="#2a78d6", textposition="outside", cliponaxis=False)
    fig.update_layout(
        height=460, yaxis=dict(autorange="reversed", title=None),
        xaxis=dict(tickformat=".0%", title=None, range=[0, top[stage].max() * 1.1]),
    )
    st.plotly_chart(fig, use_container_width=True, key=f"{key}_chart")
    with st.expander("All 48 teams"):
        table = forecast.rename(columns=STAGES | {"team": "Team", "group": "Group"})
        st.dataframe(
            table.style.format({name: "{:.1%}" for name in STAGES.values()}), hide_index=True
        )


predictor = require_model()
st.title("🏆 World Cup 2026 Forecast")

before, now = st.tabs(["Before the tournament", "Simulate again"])

with before:
    if RESULTS_PATH.exists():
        report = json.loads(RESULTS_PATH.read_text())
        st.caption(
            "Made only from matches played before the opening game. Spain beat Argentina 1-0 "
            "in the final."
        )
        show_forecast(pd.DataFrame(report["forecast"]), "before")
        st.subheader("How the predictions did")
        scores = pd.DataFrame(report["scores"])[["model", "log_loss", "brier", "accuracy"]]
        st.dataframe(
            scores.rename(columns={
                "model": "Model", "log_loss": "Log loss", "brier": "Brier",
                "accuracy": "Correct result",
            }).style.format({"Log loss": "{:.3f}", "Brier": "{:.3f}", "Correct result": "{:.0%}"}),
            hide_index=True,
        )
        st.caption(f"{report['matches']} matches. Lower log loss and Brier are better.")
    else:
        st.info("Run `make report` to create the forecast and score it.")

with now:
    st.caption("The same groups, using the latest model. It has now seen the tournament's results.")
    n_sims = st.slider("Simulations", 1_000, 50_000, 10_000, step=1_000)
    if st.button("Run simulation", type="primary"):
        st.session_state["simulation"] = simulate_world_cup(predictor.b.poisson, n_sims=n_sims)
    if "simulation" in st.session_state:
        show_forecast(st.session_state["simulation"], "now")
