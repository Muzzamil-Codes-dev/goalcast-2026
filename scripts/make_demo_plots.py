"""Draw the README charts from the pre-tournament forecast.

``winner.png`` comes from docs/results/world_cup_2026.json (``make report``).
``scoreline.png`` shows the final, as forecast from matches before the opening game.
``calibration.png`` is drawn by ``make evaluate``.

Run after ``make ingest`` and ``make report``::

    python scripts/make_demo_plots.py
"""
from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from goalcast.features.build import build_features  # noqa: E402
from goalcast.models.evaluate import PLOT_DIR  # noqa: E402
from goalcast.models.poisson import PoissonGoals  # noqa: E402
from goalcast.models.world_cup_report import OPENING_DAY, RESULTS_PATH  # noqa: E402

BLUE, GREY = "#2a78d6", "#b9b8b2"
INK, MUTED = "#0b0b0b", "#52514e"
CHAMPION = "Spain"


def winner_plot(forecast: pd.DataFrame, path) -> None:
    top = forecast.nlargest(10, "p_champion").iloc[::-1]
    fig, ax = plt.subplots(figsize=(6, 5))
    colors = [BLUE if team == CHAMPION else GREY for team in top["team"]]
    bars = ax.barh(top["team"], top["p_champion"], color=colors, height=0.62)
    labels = [
        f"{p:.1%}" + ("  won it" if team == CHAMPION else "")
        for team, p in zip(top["team"], top["p_champion"], strict=True)
    ]
    ax.bar_label(bars, labels=labels, padding=4, fontsize=9, color=INK)
    ax.set_title("Chance of winning, before the first match", loc="left", fontsize=12, color=INK)
    ax.set_xticks([])
    ax.tick_params(axis="y", length=0, labelcolor=MUTED)
    ax.spines[["top", "right", "bottom"]].set_visible(False)
    ax.spines["left"].set_color("#d6d5cf")
    ax.margins(x=0.18)
    fig.tight_layout()
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)


def scoreline_plot(poisson: PoissonGoals, home: str, away: str, path, maxg: int = 5) -> None:
    mat = poisson.scoreline_matrix(home, away, neutral=True)[: maxg + 1, : maxg + 1]
    fig, ax = plt.subplots(figsize=(5.6, 5))
    ax.imshow(mat, cmap="Blues", origin="upper")
    for (i, j), p in [((i, j), mat[i, j]) for i in range(maxg + 1) for j in range(maxg + 1)]:
        ax.text(j, i, f"{p:.0%}", ha="center", va="center", fontsize=9,
                color="white" if p > mat.max() * 0.6 else INK)
    ax.set(xticks=range(maxg + 1), yticks=range(maxg + 1),
           xlabel=f"{away} goals", ylabel=f"{home} goals")
    ax.set_title(f"{home} v {away}: chance of each score", loc="left", fontsize=12, color=INK)
    ax.tick_params(length=0)
    ax.spines[:].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    PLOT_DIR.mkdir(parents=True, exist_ok=True)
    forecast = pd.DataFrame(json.loads(RESULTS_PATH.read_text())["forecast"])
    winner_plot(forecast, PLOT_DIR / "winner.png")
    matches = build_features()
    poisson = PoissonGoals().fit(matches[matches["match_date"] < OPENING_DAY])
    scoreline_plot(poisson, "Spain", "Argentina", PLOT_DIR / "scoreline.png")
    print(f"Saved winner.png and scoreline.png to {PLOT_DIR}")


if __name__ == "__main__":
    main()
