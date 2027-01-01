"""Tests for the group and World Cup simulations."""
from __future__ import annotations

import numpy as np
import pytest

from goalcast.models.poisson import PoissonGoals
from goalcast.simulation.monte_carlo import _play_group, simulate_group, simulate_world_cup
from goalcast.simulation.world_cup import GROUPS_2026, ROUND_OF_32, third_place_slots

TEAMS = [team for group in GROUPS_2026.values() for team in group]


def even_model(**attack: float) -> PoissonGoals:
    """A model where every team is equal, apart from any attack strengths given."""
    strengths = dict.fromkeys(TEAMS, 0.0) | {k.replace("_", " "): v for k, v in attack.items()}
    return PoissonGoals(teams=TEAMS, attack=strengths, defense=dict.fromkeys(TEAMS, 0.0))


class FixedScores:
    """Stands in for the random scores, to test the tables with known results."""

    def __init__(self, results: dict[tuple[int, int], tuple[int, int]]) -> None:
        self.results, self.rng = results, np.random.default_rng(0)

    def draw(self, a, b, n, a_at_home=False):
        goals = self.results[(a, b)]
        return np.full(n, goals[0]), np.full(n, goals[1])


def test_group_probabilities_valid(bundle):
    df = simulate_group(bundle.poisson, bundle.teams[:4], n_sims=500, seed=0)
    assert df["p_advance"].between(0, 1).all()
    assert df["p_advance"].sum() == pytest.approx(2)
    assert df["p_win_group"].sum() == pytest.approx(1)


def test_head_to_head_comes_before_goal_difference():
    # Teams 0 and 1 both finish on 6 points. Team 1 has far more goals, but lost to team 0.
    scores = FixedScores({
        (0, 1): (1, 0), (0, 2): (0, 1), (0, 3): (1, 0),
        (1, 2): (5, 0), (1, 3): (5, 0), (2, 3): (0, 1),
    })
    order, points, difference, _ = _play_group(scores, [0, 1, 2, 3], 1)
    assert points[0].tolist() == [6, 6, 3, 3]
    assert difference[0][1] > difference[0][0]
    # Teams 2 and 3 are level on 3 points too, and team 3 won their match.
    assert order[0].tolist() == [0, 1, 3, 2]


def test_world_cup_has_the_right_number_of_teams_at_each_stage():
    df = simulate_world_cup(even_model(), n_sims=300, seed=0)
    assert len(df) == 48
    totals = df.filter(like="p_").sum()
    assert totals.round(6).tolist() == [32, 16, 8, 4, 2, 1]
    # Nobody can be likelier to reach a later stage than an earlier one.
    assert (df.filter(like="p_").diff(axis=1).iloc[:, 1:] <= 1e-9).all().all()


def test_stronger_team_and_hosts_do_better():
    strong = simulate_world_cup(even_model(Spain=1.0), n_sims=2000, seed=0)
    assert strong.iloc[0]["team"] == "Spain"

    model = even_model()
    model.home_coef = 0.8
    advance = simulate_world_cup(model, n_sims=2000, seed=0).set_index("team")["p_round_of_32"]
    assert set(advance.nlargest(3).index) == {"United States", "Mexico", "Canada"}


def test_same_seed_gives_same_forecast():
    first, second = (simulate_world_cup(even_model(), n_sims=200, seed=7) for _ in range(2))
    assert first.equals(second)


def test_every_third_place_combination_has_a_valid_bracket():
    slots = third_place_slots()
    assert len(slots) == 495
    for combo, matches in slots.items():
        assert sorted(matches.values()) == sorted(combo)
        assert all(group in ROUND_OF_32[match][1] for match, group in matches.items())


def test_bracket_matches_the_real_round_of_32():
    top_two = {
        "A": ("Mexico", "South Africa"), "B": ("Switzerland", "Canada"), "C": ("Brazil", "Morocco"),
        "D": ("United States", "Australia"), "E": ("Germany", "Ivory Coast"),
        "F": ("Netherlands", "Japan"), "G": ("Belgium", "Egypt"), "H": ("Spain", "Cape Verde"),
        "I": ("France", "Norway"), "J": ("Argentina", "Austria"), "K": ("Colombia", "Portugal"),
        "L": ("England", "Croatia"),
    }
    drawn = {
        tuple(top_two[slot[1]][int(slot[0]) - 1] for slot in pair)
        for pair in ROUND_OF_32.values() if not pair[1].startswith("3:")
    }
    assert drawn == {
        ("South Africa", "Canada"), ("Netherlands", "Morocco"), ("Brazil", "Japan"),
        ("Ivory Coast", "Norway"), ("Portugal", "Croatia"), ("Spain", "Austria"),
        ("Argentina", "Cape Verde"), ("Australia", "Egypt"),
    }


def test_wrong_groups_are_rejected():
    with pytest.raises(ValueError, match="12 groups"):
        simulate_world_cup(even_model(), {"A": TEAMS[:4]})
    with pytest.raises(ValueError, match="one group"):
        simulate_world_cup(even_model(), GROUPS_2026 | {"A": GROUPS_2026["B"]})
