# NFL-NN-Score-Prediction (V2)

A PyTorch GRU NFL score predictor combined with a day-by-day Monte Carlo season
simulator. See the [build plan](PROJECT_PLAN.md) for the
full design and [CLAUDE.md](CLAUDE.md) for project rules (anti-leakage, join
keys, Git workflow).

## Setup

You need Git and Python 3.10 or newer. The commands below are for Windows
PowerShell; run them from the repository root.

> **macOS / Linux:** use `python3` to create the virtual environment, then use
> `.venv/bin/python` wherever you see `.venv\Scripts\python`.

Clone the repository:

```powershell
git clone https://github.com/sbharatwaj3/NFL-NN-Score-Prediction.git
```

```powershell
cd NFL-NN-Score-Prediction
```

The Phase 1 data pipeline is on the `phase1-data-pull` branch until it is merged
into `main`. Skip this step after the merge:

```powershell
git switch phase1-data-pull
```

Create a virtual environment and install the dependencies (this includes
`torch`, which is a large download):

```powershell
python -m venv .venv
```

```powershell
.venv\Scripts\python -m pip install -r requirements.txt
```

## Build the data

Data files are not stored in Git, so build them on your own machine. Run these in
order.

**1. Download the raw data** (2015–2025, plus 2014 as a warm-up season) into
`data/raw/`:

```powershell
.venv\Scripts\python src/data/fetch_nfl_data.py
```

To re-run without downloading files you already have, add `--skip-existing`.

**2. Build the model dataset**, `data/processed/onfield_team_week.parquet`, with
one row per completed game:

```powershell
.venv\Scripts\python src/data/clean_and_engineer.py
```

**3. Build the coach head-to-head features,**
`data/processed/coach_h2h_features.parquet`:

```powershell
.venv\Scripts\python src/data/coach_h2h.py
```

**4. Build coach, GM and owner tenure and win rates** into
`data/processed/staff_history.parquet`:

```powershell
.venv\Scripts\python src/data/staff_history.py
```

**5. Project rookie impact** from draft round and pick:

```powershell
.venv\Scripts\python src/data/rookie_impact.py
```

**5a. Rate every player and fit the impact buckets.** This measures how well each
player performed in each game, then fits the chance of a very negative, negative,
neutral, positive or very positive season from his impact rating, past form, age,
contract, team changes and missed games. It writes `player_game_values.parquet`,
`player_outlook.parquet` and `player_outlook.json`:

```powershell
.venv\Scripts\python src/data/player_outlook.py
```

**5b. Work out who is available for each game, and how good they are** (roster
status, injury report, announced quarterback, earlier snap counts and the ratings
above) into `data/processed/roster_strength.parquet`:

```powershell
.venv\Scripts\python src/data/roster_strength.py
```

**6. Join everything** into `data/processed/team_week_features.parquet`:

```powershell
.venv\Scripts\python src/data/build_features.py
```

**7. Standardize,** fitting on 2015-2022 only, into
`team_week_features_scaled.parquet`:

```powershell
.venv\Scripts\python src/data/scale_features.py
```

**8. Fit the simulator's event models** into `data/processed/event_params.json`:

```powershell
.venv\Scripts\python src/sim/fit_event_models.py
```

This uses data through 2023, so the 2024-2025 backtest stays unseen. To forecast
later seasons with everything known, add `--through-season 2025 --output` and
another file name, then load it with `EmpiricalEventEngine.from_file(path)`.

To simulate with the fitted models, pass the engine to the simulator:

```python
from src.sim.event_engine import EmpiricalEventEngine

sim = SeasonSimulator(league, rng, events=EmpiricalEventEngine.from_file())
```

[The assumption audit](docs/phase2_assumption_audit.md) records what the data
does and does not support.

**9. Prepare the neural network data.** The first command adds each game's actual
box score (`nn_master_games.parquet`); the second builds the scaled sequences
(`nn_splits.pt`, `nn_scalers.joblib` and `nn_schema.json`, which lists every
column and size):

```powershell
.venv\Scripts\python src/model/extract_targets.py
```

```powershell
.venv\Scripts\python src/model/prepare_nn_data.py
```

**10. Train the model** on 2015-2022, stopping early on 2023: five GRUs that
differ only in their random seed, averaged and blended with a small ridge
regression. This writes `models/gru_best.pt` and
`data/processed/training_history.json` (CPU is enough):

```powershell
.venv\Scripts\python src/model/train.py
```

The settings were chosen on 2023 by the experiments below, which write
`data/processed/phase4c_experiments.json`. Re-running them is optional:

```powershell
.venv\Scripts\python src/model/experiments.py --roster
```

**11. Benchmark it** on the held-out 2024-2025 seasons, next to Phase 3, Vegas and
V1's Week 11 slate, writing `data/processed/v2_eval_report.json`. Do not tune on
the result:

```powershell
.venv\Scripts\python src/model/evaluate.py
```

**12. Print the player-ID audit** for the simulator (optional):

```powershell
.venv\Scripts\python src/data/audit_sim_keys.py
```

**13. Check injuries against real seasons** (2016-2023), writing
`data/processed/phase4a_injuries.json`. `--offset-check` also compares league
scoring with and without the GRU's scoring anchor:

```powershell
.venv\Scripts\python src/sim/calibrate_injuries.py --offset-check
```

**14. Backtest the simulator** on 2024 and 2025, 200 simulations each, writing
`data/processed/phase4a_backtest.json`, then draw the charts in
`reports/phase4a/`. Do not tune on the result; use `--seasons 2023 --output
some_file.json` to try things out:

```powershell
.venv\Scripts\python src/sim/backtest_2024_2025.py
```

```powershell
.venv\Scripts\python src/sim/plot_phase4a.py
```

**15. Forecast 2027-2029** from 1,000 simulations, writing
`data/processed/phase4b_forecast_3yr.json` and
`reports/phase4b/forecast_3yr_summary.csv`. Then run the ten-year stress test
(100 simulations, `data/processed/phase4b_drift_10yr.json`) and draw the charts in
`reports/phase4b/`:

```powershell
.venv\Scripts\python src/sim/run_forecast_3yr.py
```

```powershell
.venv\Scripts\python src/sim/run_drift_10yr.py
```

```powershell
.venv\Scripts\python src/sim/plot_phase4b.py
```

Both start from the real end of 2025 and simulate 2026 first without reporting it.
`--n-sims`, `--workers` and `--base-seed` change the run; the number of workers
never changes the result. Try `--n-sims 14` first to see how long yours takes.

To see how many wins each factor is worth (quarterback, lineup, aging, trades,
draft, injuries, owner, GM, coach and weather), before drawing the charts:

```powershell
.venv\Scripts\python src/sim/impact_check.py
```

**16. Verify everything.** All tests should pass:

```powershell
.venv\Scripts\python -m pytest -v
```

## Using the dataset

- `home_*` and `away_*` columns describe each team **before** kickoff.
- `home_score` and `away_score` are the prediction targets.
- `def_*` stats are what a team allowed, so lower `def_epa` is better.
- `temp` and `wind` come from the written game report when it has them, else from
  the schedule. Outdoor games with neither get a typical earlier value and
  `weather_imputed = 1`.
- `game_id` keeps nflverse's original codes (for example `2015_01_CIN_OAK`);
  the team columns use current codes.

- `team_week_features.parquet` adds the coaches, the `h2h_*` features (from the
  home coach's side) and `home_`/`away_` owner and GM tiers. It is not scaled;
  `team_week_features_scaled.parquet` is, with means and scales saved in
  `feature_scaler.json`.
- `*_win_pct` is a career rate since 1999, shrunk toward 0.5.
- Start years for people hired before 2015 are in
  `data/org_history_pre2015.csv`; some are marked `unverified`.
- The tiers are hand-assigned; `data/org_archetypes_sources.md` gives the
  reasoning and marks what is unverified.

## Loading the training data

```python
from src.model.dataset import get_dataloaders, inverse_transform_predictions

train_loader, val_loader, test_loader, scalers, schema = get_dataloaders(
    batch_size=64, seq_len=8)
```

- Each batch is a dict: `home_seq`, `away_seq`, `context`, the scaled targets
  `y_score` and `y_box`, their unscaled `*_raw` versions, and `game_id`.
- Sequences run oldest to newest. Teams with fewer than `seq_len` earlier games
  have all-zero steps on the left.
- `inverse_transform_predictions(y_score, y_box, scalers)` turns model outputs
  back into points, yards, touchdowns and turnovers.
- In `nn_master_games.parquet`, the box-score and `*_post_*` columns describe the
  game itself, so use them only as history for later games.

## Simulating with the GRU

```python
from src.sim.development import PlayerDevelopment
from src.sim.gru_predictor import GRUScorePredictor

predictor = GRUScorePredictor(league=league)  # loads real history before league.season
sim = SeasonSimulator(league, rng, events=EmpiricalEventEngine.from_file(),
                      predictor=predictor,
                      development=PlayerDevelopment.from_file())

home, away, box = predictor.predict_game_with_box(
    league.teams["KC"], league.teams["BUF"], {}, rng)
```

- Use one predictor per simulated league: it keeps the league scoring level.
- Rosters are learned: who is available and how good they are become the same
  inputs the model was trained on, so injuries, trades, drafts and aging reach the
  score. Without `development`, players never get better or worse. Neutral sites are handled by rule. See the notes at the top of
  [gru_predictor.py](src/sim/gru_predictor.py).
- The model was trained on 2015-2022, so backtests of those seasons are not
  out of sample.
- V1's 14.5 is the average of margin error and total error, half the size of this
  project's headline "combined error". `evaluate.py` prints both; only
  `v1_combined_error` may be compared with V1 or the ESPN analysts.

## Watch a season in the terminal

A Retro Bowl style show of the simulator, after steps 1 to 8. It is a prototype,
runs on Windows only and needs a window of at least 80x24.

```powershell
.venv\Scripts\python spikes/season_show.py
```

Scores, injuries, trades and standings come from the simulator. The plays on the
field, the game clock and the names of drafted players are made up. Add a number,
such as `7`, to replay the same league. The keys are listed on screen.

## Troubleshooting

- **Tests fail with `FileNotFoundError`:** run steps 1 to 15 first.
- **`ModuleNotFoundError`:** use the `.venv` Python shown above, not your system
  Python.
