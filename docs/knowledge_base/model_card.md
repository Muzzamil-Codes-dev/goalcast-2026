# Model Card — GoalCast W/D/L + Goals

- **Intended use**: educational forecasting of international football results and the FIFA
  World Cup 2026. Not for betting.
- **Inputs**: Elo ratings, recent form, rolling goals, rest days, home/host advantage.
- **Outputs**: win/draw/loss probabilities, expected goals, most-likely scoreline,
  each team's chance of reaching every World Cup stage.
- **Results**: log loss 0.830 for the goals model and 0.845 for XGBoost on the 104 matches of
  the 2026 World Cup, against 0.855 for Elo ratings alone.
- **Limitations**: no injuries, squad changes, or weather; draws are inherently hard to
  predict; international fixtures are sparse compared with club football.
- **Monitoring**: match predictions from the API are logged. Realized log loss / Brier can be
  computed for those with a result filled in, which nothing does automatically yet. Data-drift
  checks run on the input features.
