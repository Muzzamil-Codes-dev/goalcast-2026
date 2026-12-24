"""Choose how quickly the goals model forgets old matches.

Fits on everything before each year from 2020 to 2023 and scores that year. Nothing after
2023 is used, so the 2024+ test and the World Cup stay untouched.

Run after ``make ingest``::

    python scripts/tune_poisson.py
"""
from __future__ import annotations

import pandas as pd

from goalcast.features.build import build_features
from goalcast.models.evaluate import classification_metrics, poisson_proba
from goalcast.models.poisson import PoissonGoals

YEARS = range(2020, 2024)
HALF_LIVES = [1, 2, 3, 4, 6, 10, 1000]  # years; 1000 is close to "never forget"
ALPHAS = [1e-4, 1e-3]


def main() -> None:
    matches = build_features()
    results = []
    for half_life in HALF_LIVES:
        for alpha in ALPHAS:
            losses = []
            for year in YEARS:
                before = matches[matches["match_date"] < f"{year}-01-01"]
                during = matches[matches["match_date"].dt.year == year]
                model = PoissonGoals(half_life_years=half_life, alpha=alpha).fit(before)
                scores = classification_metrics(during["outcome"], poisson_proba(model, during))
                losses.append((scores["log_loss"], len(during)))
            total = sum(n for _, n in losses)
            results.append({
                "half_life_years": half_life, "alpha": alpha,
                "log_loss": sum(loss * n for loss, n in losses) / total,
            })
    print(pd.DataFrame(results).sort_values("log_loss").round(4).to_string(index=False))


if __name__ == "__main__":
    main()
