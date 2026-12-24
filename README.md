# GoalCast 2026 ⚽

![CI](https://github.com/Muzzamil-Codes-dev/goalcast-2026/actions/workflows/ci.yml/badge.svg)
![Python](https://img.shields.io/badge/python-3.11-blue)
![Docker](https://img.shields.io/badge/docker-compose-2496ED)
![License](https://img.shields.io/badge/license-MIT-green)

GoalCast 2026 predicts international football results and simulates the 2026 World Cup. The
tournament is over now, so I went back and scored the predictions against what happened.

I built it to practise taking a machine-learning project the full way from raw data to a
running app, instead of stopping at a notebook.

## How it did at the World Cup

I trained everything on matches played before the opening game, kept it frozen, and scored it
on all 104 World Cup matches:

| Model | Log loss (lower is better) | Correct result |
|---|---|---|
| Always guess the usual win/draw/loss rates | 1.055 | 47% |
| Elo rating only | 0.855 | 68% |
| XGBoost | 0.845 | 66% |
| **Goals model (Dixon-Coles)** | **0.830** | **70%** |

Spain won it. My forecast had them third favourites at 12.5%, behind Argentina (15.6%), who
lost the final, and Brazil (12.7%).

| Chance of winning | The final | Calibration |
|---|---|---|
| ![Chance of winning the World Cup, before the first match](docs/screenshots/winner.png) | ![Chance of each score in Spain v Argentina](docs/screenshots/scoreline.png) | ![XGBoost calibration curves on matches since 2024](docs/screenshots/calibration.png) |

What I can and can't claim from this:

- **104 matches is a small sample.** The goals model's lead over Elo could be luck here. On
  3,210 matches since 2024 the lead is smaller (0.858 against 0.868) but holds up: the 95%
  range for the improvement is 0.0005 to 0.0201, so only just above zero.
- **XGBoost isn't clearly better than Elo alone** on either test. Most of what it knows is
  already in the rating.
- **I ran this after the tournament.** The models only saw earlier matches, and I picked how
  fast the goals model forgets using 2020 to 2023. But I'd already seen, in a first test on the
  tournament, that using recent matches helped.

`make report` reproduces the table. The XGBoost numbers come from scikit-learn 1.10.0 and
XGBoost 3.5.0; other versions can move them in the third decimal place. The full output is in
[docs/results/world_cup_2026.json](docs/results/world_cup_2026.json).

## What it does

- **Two models that complement each other.** A calibrated XGBoost win/draw/loss classifier,
  plus a Dixon-Coles Poisson model for goals and scorelines. I started from simple baselines
  so I could check the bigger models were actually adding something.
- **The real tournament format.** 48 teams, 12 groups, the 2026 tie-break rules, the 8 best
  third-placed teams, the real bracket, and home advantage for the hosts in their own country.
  10,000 tournaments take about a second.
- **Evaluation built around probabilities, not just accuracy.** Log loss, Brier score and
  calibration curves, all scored on a time-based split so the model never trains on matches
  from the future.
- **The MLOps side.** MLflow experiment tracking, Docker, and GitHub Actions for CI and a
  weekly retrain. After the first one, a new model only replaces the live one if it
  beats Elo and its log loss on the same matches is no more than 0.002 worse.
- **Data handling.** Ingestion, Pandera schema validation, a handful of data-quality checks,
  and a SQLAlchemy database.
- **Monitoring.** PSI for data drift, plus log loss, Brier score and accuracy for logged
  predictions that have a result filled in.
- **AI Match Analyst.** Retrieval over the project docs plus Claude to explain a prediction
  in words, with a template fallback when no API key is set.

## Architecture

See [docs/architecture.md](docs/architecture.md).

## Quickstart

```bash
git clone https://github.com/Muzzamil-Codes-dev/goalcast-2026 && cd goalcast-2026
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt && pip install -e .
cp .env.example .env

make pipeline     # ingest -> features -> train -> promote -> evaluate
make report       # score the World Cup forecast (needs the real data)
make serve        # FastAPI at http://localhost:8000/docs
make dashboard    # Streamlit at http://localhost:8501
```

Or run it with Docker and PostgreSQL:

```bash
make pipeline     # first, so the images include a trained model
make up           # postgres + api + dashboard (the API logs predictions to PostgreSQL)
```

## Project structure

```
src/goalcast/
  data/        ingest, Pandera schema, quality checks, SQLAlchemy DB
  features/    Elo engine, rolling form, feature assembly
  models/      baselines, XGBoost classifier, Poisson, train, evaluate, registry
  simulation/  Monte Carlo groups + the 48-team World Cup
  api/         FastAPI app, predictor, schemas
  llm/         RAG + AI Match Analyst
  monitoring/  drift + realized performance
dashboard/     Streamlit multipage product
tests/         unit + API tests
```

## Tech stack

Python, pandas, scikit-learn, XGBoost, scipy, Pandera, SQLAlchemy, MLflow,
FastAPI, Streamlit, Plotly, Chroma, Anthropic Claude, Docker, GitHub Actions.

## API endpoints

`GET /health` · `GET /model/info` · `GET /teams` · `POST /predict/match` ·
`POST /predict/scoreline` · `POST /simulate/group` · `POST /simulate/tournament` ·
`POST /explain` · `GET /metrics`

## How the modelling works

I use point-in-time features so nothing leaks from the future, and a time-based train/test
split for the same reason. The classifier's probabilities are calibrated. The goals model gives
expected goals and scorelines, and it also drives the tournament simulation. In the goals model
a match counts half as much for every 3 years that have passed, so the 1870s don't get a say.
There's more detail in [docs/knowledge_base](docs/knowledge_base).

Without internet, `make pipeline` falls back to made-up matches so you can still try the app.
Scores from that data mean nothing, and the weekly retrain refuses to use it.

## What it doesn't do

- It doesn't know about injuries, squads or line-ups.
- Logged predictions aren't matched to real results automatically yet, so the
  realized-performance panel on the Monitoring page stays empty.
- For a new matchup, XGBoost assumes both teams had 7 days' rest, and uses the form each team
  took into its last match, so that last result isn't counted in the form.
- If teams are still level after goals scored, FIFA looks at cards and then its ranking. I
  don't have either, so I pick at random.
- FIFA has a fixed table for which third-placed team goes where. I use a valid draw, but not
  always the same one.
- The match data counts goals in extra time, so knockout scores aren't always 90-minute scores.

## Roadmap

See [ROADMAP.md](ROADMAP.md). Next is matching logged predictions to real results. After that
I'd like to add live fixtures from football-data.org, data versioning with DVC, and a cloud
deployment.

## License

MIT
