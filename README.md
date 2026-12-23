# NFL-NN-Score-Prediction (V2)

A PyTorch GRU NFL score predictor combined with a day-by-day Monte Carlo season
simulator. See the [build plan](docs/nfl_ai_prediction_engine_v2_plan.md) for the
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

**3. Print the player-ID audit** for the simulator (optional):

```powershell
.venv\Scripts\python src/data/audit_sim_keys.py
```

**4. Verify everything.** All tests should pass:

```powershell
.venv\Scripts\python -m pytest -v
```

## Using the dataset

- `home_*` and `away_*` columns describe each team **before** kickoff.
- `home_score` and `away_score` are the prediction targets.
- `def_*` stats are what a team allowed, so lower `def_epa` is better.
- `game_id` keeps nflverse's original codes (for example `2015_01_CIN_OAK`);
  the team columns use current codes.

## Troubleshooting

- **Tests fail with `FileNotFoundError`:** run steps 1 and 2 first.
- **`ModuleNotFoundError`:** use the `.venv` Python shown above, not your system
  Python.
