"""Dixon-Coles goals model.

Estimates each team's attack and defence strength plus home advantage with a Poisson
regression, then corrects the probabilities of low scores (Dixon and Coles, 1997). One
model gives expected goals, scorelines, win/draw/loss probabilities and the results that
the tournament simulation draws from.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.sparse import csr_matrix
from scipy.stats import poisson
from sklearn.linear_model import PoissonRegressor

MAX_GOALS = 10
# Both chosen on 2020-2023 matches only: see scripts/tune_poisson.py.
HALF_LIFE_YEARS = 3.0
ALPHA = 1e-4
MIN_WEIGHT = 0.001  # older matches than this would add time and change nothing


@dataclass
class PoissonGoals:
    teams: list[str] = field(default_factory=list)
    attack: dict[str, float] = field(default_factory=dict)
    defense: dict[str, float] = field(default_factory=dict)
    intercept: float = 0.0
    home_coef: float = 0.0
    rho: float = 0.0  # low-score correction, fitted below
    half_life_years: float = HALF_LIFE_YEARS
    alpha: float = ALPHA

    def fit(self, df: pd.DataFrame) -> PoissonGoals:
        played = df.dropna(subset=["home_score", "away_score"])
        dates = pd.to_datetime(played["match_date"])
        # A match counts half as much for every half-life that has passed since.
        age_years = (dates.max() - dates).dt.days.to_numpy() / 365.25
        weight = 0.5 ** (age_years / self.half_life_years)
        keep = weight >= MIN_WEIGHT
        played, weight = played[keep], weight[keep]

        self.teams = sorted(pd.unique(played[["home_team", "away_team"]].values.ravel()))
        n, m = len(self.teams), len(played)
        home = pd.Categorical(played["home_team"], categories=self.teams).codes
        away = pd.Categorical(played["away_team"], categories=self.teams).codes
        at_home = (~played["neutral"].astype(bool)).to_numpy(dtype=float)
        home_goals = played["home_score"].to_numpy(dtype=float)
        away_goals = played["away_score"].to_numpy(dtype=float)

        # Two rows per match, one for each team's goals. Columns: attack, defence, home.
        rows = np.arange(2 * m)
        X = csr_matrix((
            np.concatenate([np.ones(4 * m), at_home]),
            (
                np.concatenate([rows, rows, rows[:m]]),
                np.concatenate([home, away, n + away, n + home, np.full(m, 2 * n)]),
            ),
        ), shape=(2 * m, 2 * n + 1))
        model = PoissonRegressor(alpha=self.alpha, max_iter=1000)
        model.fit(X, np.concatenate([home_goals, away_goals]), sample_weight=np.tile(weight, 2))

        coef = model.coef_
        self.intercept = float(model.intercept_)
        self.attack = dict(zip(self.teams, coef[:n].tolist(), strict=True))
        self.defense = dict(zip(self.teams, coef[n:2 * n].tolist(), strict=True))
        self.home_coef = float(coef[2 * n])

        expected = model.predict(X)
        self.rho = self._fit_rho(home_goals, away_goals, expected[:m], expected[m:], weight)
        return self

    @staticmethod
    def _fit_rho(
        home_goals: np.ndarray, away_goals: np.ndarray,
        lam_h: np.ndarray, lam_a: np.ndarray, weight: np.ndarray,
    ) -> float:
        """The low-score correction that makes the observed results most likely."""
        cells = [
            ((home_goals == 0) & (away_goals == 0), -lam_h * lam_a),
            ((home_goals == 0) & (away_goals == 1), lam_h),
            ((home_goals == 1) & (away_goals == 0), lam_a),
            ((home_goals == 1) & (away_goals == 1), -np.ones_like(lam_h)),
        ]

        def loss(rho: float) -> float:
            return -sum(
                float(np.sum(weight[hit] * np.log(np.clip(1 + rho * slope[hit], 1e-9, None))))
                for hit, slope in cells
            )

        return float(minimize_scalar(loss, bounds=(-0.2, 0.2), method="bounded").x)

    # Teams the model has never seen get average strength.
    def _attack(self, team: str) -> float:
        return self.attack.get(team, float(np.mean(list(self.attack.values()) or [0.0])))

    def _defense(self, team: str) -> float:
        return self.defense.get(team, float(np.mean(list(self.defense.values()) or [0.0])))

    def expected_goals(self, home: str, away: str, neutral: bool = False) -> tuple[float, float]:
        home_flag = 0.0 if neutral else 1.0
        lam_h = np.exp(
            self.intercept + self._attack(home)
            + self._defense(away) + self.home_coef * home_flag
        )
        lam_a = np.exp(self.intercept + self._attack(away) + self._defense(home))
        return float(lam_h), float(lam_a)

    def _dc_tau(self, i: int, j: int, lam_h: float, lam_a: float) -> float:
        rho = self.rho
        if i == 0 and j == 0:
            return 1 - lam_h * lam_a * rho
        if i == 0 and j == 1:
            return 1 + lam_h * rho
        if i == 1 and j == 0:
            return 1 + lam_a * rho
        if i == 1 and j == 1:
            return 1 - rho
        return 1.0

    def scoreline_matrix(self, home: str, away: str, neutral: bool = False) -> np.ndarray:
        lam_h, lam_a = self.expected_goals(home, away, neutral)
        ph = poisson.pmf(np.arange(MAX_GOALS + 1), lam_h)
        pa = poisson.pmf(np.arange(MAX_GOALS + 1), lam_a)
        mat = np.outer(ph, pa)
        for i in range(2):
            for j in range(2):
                mat[i, j] *= self._dc_tau(i, j, lam_h, lam_a)
        return mat / mat.sum()

    def outcome_probs(self, home: str, away: str, neutral: bool = False) -> dict[str, float]:
        mat = self.scoreline_matrix(home, away, neutral)
        return {
            "p_home_win": float(np.tril(mat, -1).sum()),
            "p_draw": float(np.trace(mat)),
            "p_away_win": float(np.triu(mat, 1).sum()),
        }

    def most_likely_score(self, home: str, away: str, neutral: bool = False) -> tuple[int, int]:
        mat = self.scoreline_matrix(home, away, neutral)
        i, j = np.unravel_index(int(np.argmax(mat)), mat.shape)
        return int(i), int(j)
