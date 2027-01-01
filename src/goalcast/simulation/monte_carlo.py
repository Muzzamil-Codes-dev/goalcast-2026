"""Monte Carlo simulation of a group or the whole 2026 World Cup.

Scores are drawn from the goals model's scoreline probabilities. Every simulated tournament
is a row in a numpy array, so 10,000 tournaments take about a second.
"""
from __future__ import annotations

from itertools import combinations

import numpy as np
import pandas as pd

from goalcast.models.poisson import MAX_GOALS, PoissonGoals
from goalcast.simulation.world_cup import (
    GROUPS_2026,
    HOSTS,
    LATER_ROUNDS,
    ROUND_OF_32,
    third_place_slots,
    validate_groups,
    venue_country,
)

EXTRA_TIME = 30 / 90  # share of a normal match
STAGES = ["round_of_32", "round_of_16", *LATER_ROUNDS]


class _Scores:
    """Draws scores, keeping each matchup's probabilities so they are computed once."""

    def __init__(self, poisson: PoissonGoals, teams: list[str], rng: np.random.Generator) -> None:
        self.poisson, self.teams, self.rng = poisson, teams, rng
        self._cache: dict[tuple[int, int, bool], tuple[np.ndarray, tuple[float, float]]] = {}

    def _matchup(self, a: int, b: int, a_at_home: bool) -> tuple[np.ndarray, tuple[float, float]]:
        key = (a, b, a_at_home)
        if key not in self._cache:
            names = (self.teams[a], self.teams[b])
            cumulative = self.poisson.scoreline_matrix(*names, neutral=not a_at_home).cumsum()
            expected = self.poisson.expected_goals(*names, neutral=not a_at_home)
            self._cache[key] = (cumulative, expected)
        return self._cache[key]

    def draw(self, a: int, b: int, n: int, a_at_home: bool = False) -> tuple[np.ndarray, np.ndarray]:
        cumulative, _ = self._matchup(a, b, a_at_home)
        cell = np.searchsorted(cumulative, self.rng.random(n) * cumulative[-1], side="right")
        return np.divmod(cell, MAX_GOALS + 1)

    def knockout(self, a: np.ndarray, b: np.ndarray, host: int | None) -> np.ndarray:
        """Winners of one knockout match. a and b hold a team for every simulation."""
        winners = np.empty_like(a)
        pairs, which = np.unique(np.stack([a, b], axis=1), axis=0, return_inverse=True)
        which = which.ravel()
        order = np.argsort(which, kind="stable")
        edges = np.searchsorted(which[order], np.arange(len(pairs) + 1))
        for k, (first, second) in enumerate(pairs):
            rows = order[edges[k]:edges[k + 1]]
            if second == host:  # the model's home side always comes first
                first, second = second, first
            winners[rows] = self._decide(int(first), int(second), len(rows), first == host)
        return winners

    def _decide(self, a: int, b: int, n: int, a_at_home: bool) -> np.ndarray:
        goals_a, goals_b = self.draw(a, b, n, a_at_home)
        margin = goals_a - goals_b
        level = np.flatnonzero(margin == 0)
        _, (expected_a, expected_b) = self._matchup(a, b, a_at_home)
        margin[level] = (
            self.rng.poisson(expected_a * EXTRA_TIME, len(level))
            - self.rng.poisson(expected_b * EXTRA_TIME, len(level))
        )
        level = np.flatnonzero(margin == 0)
        margin[level] = self.rng.choice([-1, 1], len(level))  # penalties: a coin toss
        return np.where(margin > 0, a, b)


def _play_group(
    scores: _Scores, group: list[int], n: int, hosts: frozenset[int] = frozenset()
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Returns finishing order, points, goal difference and goals, each (simulations, teams)."""
    size = len(group)
    points = np.zeros((n, size, size), dtype=int)  # points[s, i, j]: i's points against j
    goals = np.zeros((n, size, size), dtype=int)
    for i, j in combinations(range(size), 2):
        if group[j] in hosts:
            i, j = j, i
        goals_i, goals_j = scores.draw(group[i], group[j], n, group[i] in hosts)
        goals[:, i, j], goals[:, j, i] = goals_i, goals_j
        points[:, i, j] = 3 * (goals_i > goals_j) + (goals_i == goals_j)
        points[:, j, i] = 3 * (goals_j > goals_i) + (goals_i == goals_j)
    difference = goals - goals.transpose(0, 2, 1)

    # 2026 rules: points, then results between the tied teams (applied again to any teams
    # still level), then overall goal difference and goals. FIFA then uses cards and its
    # ranking, which this model does not have, so the last step is random.
    keys = [points.sum(axis=2)]
    for _ in range(2):
        tied = np.ones((n, size, size), dtype=bool)
        for key in keys:
            tied &= key[:, :, None] == key[:, None, :]
        keys += [(table * tied).sum(axis=2) for table in (points, difference, goals)]
    keys += [difference.sum(axis=2), goals.sum(axis=2), scores.rng.random((n, size))]
    order = np.lexsort(keys[::-1], axis=1)[:, ::-1]
    return order, points.sum(axis=2), difference.sum(axis=2), goals.sum(axis=2)


def simulate_group(
    poisson: PoissonGoals, teams: list[str], n_sims: int = 5000, seed: int = 0
) -> pd.DataFrame:
    """One group on neutral ground: chance of a top-2 finish, of winning it, and points."""
    scores = _Scores(poisson, teams, np.random.default_rng(seed))
    order, points, _, _ = _play_group(scores, list(range(len(teams))), n_sims)
    place = order.argsort(axis=1)
    return (
        pd.DataFrame({
            "team": teams,
            "p_advance": (place < 2).mean(axis=0),
            "p_win_group": (place == 0).mean(axis=0),
            "exp_points": points.mean(axis=0),
        })
        .sort_values("p_advance", ascending=False)
        .reset_index(drop=True)
    )


def simulate_world_cup(
    poisson: PoissonGoals,
    groups: dict[str, list[str]] | None = None,
    n_sims: int = 10_000,
    seed: int = 0,
) -> pd.DataFrame:
    """The full 48-team tournament: each team's chance of reaching every stage."""
    groups = groups or GROUPS_2026
    validate_groups(groups)
    names = sorted(groups)
    teams = [team for name in names for team in groups[name]]
    hosts = {team: teams.index(team) for team in HOSTS if team in teams}
    rng = np.random.default_rng(seed)
    scores = _Scores(poisson, teams, rng)
    sims = np.arange(n_sims)

    slot: dict[str, np.ndarray] = {}  # "1A" -> the team in that place, per simulation
    thirds, third_keys = [], []
    for g, name in enumerate(names):
        ids = np.arange(4 * g, 4 * g + 4)
        order, *stats = _play_group(scores, ids.tolist(), n_sims, frozenset(hosts.values()))
        slot[f"1{name}"], slot[f"2{name}"] = ids[order[:, 0]], ids[order[:, 1]]
        thirds.append(ids[order[:, 2]])
        third_keys.append([stat[sims, order[:, 2]] for stat in stats])

    # The best 8 of the 12 third-placed teams: points, goal difference, then goals.
    third = np.stack(thirds, axis=1)
    points, difference, goals = (np.stack(k, axis=1) for k in zip(*third_keys, strict=True))
    best = np.lexsort((rng.random(points.shape), goals, difference, points), axis=1)[:, ::-1][:, :8]
    combos, which = np.unique(np.sort(best, axis=1), axis=0, return_inverse=True)
    which = which.ravel()
    for match, (_, label) in ROUND_OF_32.items():
        if label.startswith("3:"):
            chosen = np.array([
                names.index(third_place_slots()["".join(names[i] for i in combo)][match])
                for combo in combos
            ])
            slot[f"3@{match}"] = third[sims, chosen[which]]

    reached = {stage: np.zeros(len(teams)) for stage in STAGES}
    winner: dict[int, np.ndarray] = {}

    def play(match: int, a: np.ndarray, b: np.ndarray, stage: str) -> None:
        winner[match] = scores.knockout(a, b, hosts.get(venue_country(match)))
        reached[stage] += np.bincount(winner[match], minlength=len(teams))

    for match, (first, second) in ROUND_OF_32.items():
        a, b = slot[first], slot[f"3@{match}" if second.startswith("3:") else second]
        reached["round_of_32"] += np.bincount(np.concatenate([a, b]), minlength=len(teams))
        play(match, a, b, "round_of_16")
    for stage, matches in LATER_ROUNDS.items():
        for match, (first_match, second_match) in matches.items():
            play(match, winner[first_match], winner[second_match], stage)

    table = pd.DataFrame({"team": teams, "group": np.repeat(names, 4)})
    for stage in STAGES:
        table[f"p_{stage}"] = reached[stage] / n_sims
    return table.sort_values("p_champion", ascending=False).reset_index(drop=True)
