# NFL Score Prediction and Season Simulator (V2)

A neural network that predicts NFL scores, and a simulator that uses it to play whole
seasons one day at a time, with injuries, trades, drafts and aging. On 570 games it
had never seen (2024-2025), it picked 69.9% of winners; the closing betting line
picked 68.2%.

![Sim Bowl: the Eagles score in a simulated 2027 game](reports/ui/sim_bowl_live_game.svg)

*Sim Bowl, the terminal show, replaying a simulated 2027 game.*

## Results

### 570 unseen games, 2024-2025

| | Winners picked | Combined error (points) |
|---|---|---|
| **V2 (this model)** | **69.9%** | **20.10** |
| Vegas closing line | 68.2% | 19.78 |
| Always guess the average score | 54.1% | 21.64 |

Combined error is the average miss on the margin plus the average miss on total
points. Lower is better.

The lead over Vegas on winners is under two points, and with 570 games that could be luck
(95% interval: -1.4 to +4.9). Vegas is better on combined error, by 0.32 points.
The model never sees the betting line.

### Against V1

V1 was this project's first version, a prompted language model. It reported a
different figure: (margin miss + total miss) / 2 for each game, averaged. That is half
the size of the combined error above, so the two tables cannot be compared.

| V1's formula | Week 11, 2025 (14 games) | Weeks 11-13, 2025 (43 games) |
|---|---|---|
| **V2 (this model)** | **9.38** | **9.01** |
| V1 | 14.50 | 13.60 |
| Average of three ESPN analysts | 11.14 | 10.67 |
| Vegas closing line | 9.14 | 8.80 |

These are small samples. On Week 11 winners, V2, V1 and each ESPN analyst all got 9 of
14 right.

## How it works

1. **Score model.** Five GRU networks with different random seeds read each team's last
   eight games. Their average is blended half and half with a ridge regression on the
   matchup: rest, weather, roster strength and who is missing. It predicts both scores
   and a team box score.
2. **Player ratings.** Every player is rated for each game from play-by-play data. Before
   a season he gets a chance of landing in each of five buckets, from "very negative" to
   "very positive", based on his role, form, age, contract, team changes and missed games.
3. **Season simulator.** It runs Monday to Sunday: injuries at practice and in games,
   trades before the deadline, playoffs, then retirements, firings, free agency and the
   draft. The rates come from real seasons through 2023. The score model sees the
   roster as it stands on game day.
4. **Player box scores.** The final score comes first. It is split into touchdowns, kicks
   and safeties that add up exactly, then shared among the healthy players by their real
   share of targets and carries and how well they are playing. This never changes a
   result, and it is off for bulk runs.

| Box score | Season leaders and MVP race |
|---|---|
| ![Simulated box score, Eagles at Cowboys](reports/ui/sim_bowl_box_score.svg) | ![Simulated 2027 stat leaders and MVP race](reports/ui/sim_bowl_leaders.svg) |

![Standings, injuries and trades in week 8 of a simulated 2027](reports/ui/sim_bowl_standings.svg)

## What moves a season

Each bar is the number of wins a team gains when one thing goes well instead of badly.

![Wins gained from each factor](reports/phase4b/factor_impact.png)

## Forecast, 2027-2029

From 1,000 simulations that start at the real end of 2025. 2026 is simulated too, but not
reported. The ten teams with the best 2027 title odds:

| Team | 2027 wins | Title | 2028 wins | Title | 2029 wins | Title |
|---|---|---|---|---|---|---|
| GB | 10.0 | 6.2% | 9.4 | 5.0% | 8.9 | 4.1% |
| CHI | 9.5 | 5.7% | 8.9 | 4.2% | 8.9 | 3.5% |
| BUF | 9.8 | 5.6% | 9.8 | 5.6% | 9.5 | 5.1% |
| BAL | 9.2 | 5.1% | 8.7 | 3.2% | 9.0 | 4.0% |
| DET | 9.2 | 4.3% | 9.0 | 3.8% | 8.9 | 3.6% |
| KC | 9.6 | 4.3% | 9.5 | 5.6% | 9.2 | 5.9% |
| SF | 9.0 | 4.2% | 8.8 | 1.7% | 8.6 | 4.3% |
| LAC | 8.4 | 3.8% | 8.6 | 3.5% | 8.7 | 3.4% |
| LA | 9.0 | 3.7% | 8.7 | 4.6% | 8.7 | 2.4% |
| TB | 8.6 | 3.6% | 8.7 | 3.2% | 9.0 | 4.6% |

![Projected 2027 wins for all 32 teams](reports/phase4b/win_distributions_2027.png)

[Title odds by year](reports/phase4b/super_bowl_odds_2027_2029.png),
[biggest risers and fallers](reports/phase4b/franchise_trajectories_3yr.png) and
[every team's numbers](reports/phase4b/forecast_3yr_summary.csv).

## Does it hold up over ten years?

From 100 ten-year simulations, next to the range of real seasons:

| | 2027 | 2036 | Ten-year average | Real seasons, 2015-2025 |
|---|---|---|---|---|
| Points per team per game | 22.9 | 22.9 | 22.9 | 21.7 to 24.8 |
| Margin of victory | 11.4 | 11.1 | 11.3 | 9.7 to 12.2 |
| Spread of win totals (SD) | 3.3 | 3.2 | 3.3 | 2.7 to 3.6 |
| Average roster age | 26.1 | 26.4 | 26.3 | 25.7 to 26.3 |
| Home win rate | 52.6% | 52.7% | 52.7% | 49.8% to 60.2% |

![League health over ten simulated years](reports/phase4b/drift_10yr_health.png)

## Keeping the test honest

- Every input for a game comes from earlier games or was announced before kickoff.
- Training used 2015-2022. Every choice about the model was made on 2023.
- 2024-2025 was scored only after a model was locked. Three versions have been: Phase 3
  (63.6% of winners), Phase 3.5 (67.8%) and this one.
- Injury, trade, retirement and firing rates were fitted through 2023.
- Phase 5 changed the simulator but not the model. The simulator's own backtest on
  2024-2025 is older than those changes and was not run again.

## Known limits

- **Late news.** The test uses the starting quarterback and injury status announced before
  kickoff. A prediction made days earlier would not have them and would do worse. A
  starter who plays hurt looks healthy to the model.
- **2027 is firmer than 2029.** The further out, the closer teams get to average. Losing
  teams do change coaches and general managers, but owners stay, so by 2029 today's owner
  and GM ratings explain 81% of what still separates teams' projected wins (59% in
  2027). Those ratings were assigned by hand.
- **Offensive linemen** are rated by how their whole line did, not one by one.
- **Win totals.** Simulated win totals have a standard deviation of 3.3. Real ones had 3.6
  and 3.4 in 2024 and 2025, but averaged only 3.0 from 2015 to 2023. The spread comes from
  giving each team a hidden good or bad year, and the 2023 games show little sign of one.
- **Rosters** run about 0.3 years older than real ones.
- **Box scores** give every touchdown to the offense. Real defenses and returners score
  about 5% of them. Drafted players and new coaches have made-up names.

## Quickstart

You need Git and Python 3.10 or newer. Commands are for Windows PowerShell; on macOS or
Linux use `.venv/bin/python`. The data and the model are not in Git, so build them once.
After the downloads this takes a few minutes.

```powershell
git clone https://github.com/sbharatwaj3/NFL-NN-Score-Prediction.git
cd NFL-NN-Score-Prediction
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
```

```powershell
.venv\Scripts\python src/data/fetch_nfl_data.py
.venv\Scripts\python src/data/clean_and_engineer.py
.venv\Scripts\python src/data/coach_h2h.py
.venv\Scripts\python src/data/staff_history.py
.venv\Scripts\python src/data/rookie_impact.py
.venv\Scripts\python src/data/player_outlook.py
.venv\Scripts\python src/data/roster_strength.py
.venv\Scripts\python src/data/build_features.py
.venv\Scripts\python src/data/scale_features.py
.venv\Scripts\python src/sim/fit_event_models.py
.venv\Scripts\python src/data/fit_usage_shares.py
.venv\Scripts\python src/model/extract_targets.py
.venv\Scripts\python src/model/prepare_nn_data.py
.venv\Scripts\python src/model/train.py
```

Then watch a season (Windows only, in a window of at least 80x24), or print one:

```powershell
.venv\Scripts\python run_sim.py --animate --season 2027
```

```powershell
.venv\Scripts\python run_sim.py --season 2027 --stats --seed 5
```

The pictures above are from seed 5. Leave the seed out for a new league.

## Reproducing the results

| Command | What it gives |
|---|---|
| `src/model/evaluate.py` | Both results tables |
| `src/sim/run_forecast_3yr.py --n-sims 1000` | The forecast (12 minutes with 11 processes) |
| `src/sim/run_drift_10yr.py --n-sims 100` | The ten-year check |
| `src/sim/impact_check.py` | Wins per factor |
| `src/sim/plot_phase4b.py` | The charts, from the three runs above |
| `src/sim/capture_ui.py` | The terminal pictures |
| `-m pytest -v` | All tests. Run the first five commands before it |

Run each with `.venv\Scripts\python` in front. The [pipeline guide](docs/pipeline.md)
explains every step, the [build plan](PROJECT_PLAN.md) records each phase, and
[CLAUDE.md](CLAUDE.md) has the project rules.
