# NFL AI Prediction Engine (V2) — Technical Architecture & Build Plan

## Project Overview

V2 replaces the V1 Gemini 2.5 Flash prompt-based baseline (which matched ESPN analysts on win accuracy but had a 14.5 combined error due to blowout variance) with a **PyTorch Time-Series Neural Network (GRU)** paired with a **pure-Python Day-by-Day Monte Carlo NFL Season Simulation Engine**.

## Key Architectural Decisions

* **GRU vs. LSTM:** Both GRU and LSTM maintain memory across time steps (weeks/seasons) using gating mechanisms to prevent vanishing and exploding gradients. A GRU uses 2 gates instead of 3, resulting in fewer parameters, faster training, and less overfitting on NFL-sized datasets, making it the default choice.
* **Daily Loop vs. SimPy:** SimPy is designed for continuous-time queuing systems. A pure Python day-by-day loop (Monday–Sunday inside each week) cleanly models midweek events (Tuesday retirements/trades, Wednesday–Friday injury reports, Thursday Night Football, Sunday slates) while running significantly faster and staying easier to debug.
* **Monte Carlo & Injury Modeling:** Instead of modeling individual body-part injuries, bucket injuries into severity tiers (`0: Healthy`, `1: 1–2 Weeks`, `2: 3–6 Weeks`, `3: Season-Ending IR`) using a categorical distribution conditioned on position, age, and workload. The Monte Carlo runner executes the full season simulator $N$ times (e.g., $N = 1000$) with different random seeds to produce full probability distributions of team wins and scores.
* **Head Coach Record Significance:** Testing a coach's head-to-head record against $0.500$ uses a binomial test ($H_0: p = 0.50$). Because NFL head-to-head sample sizes are small, pair this with Bayesian shrinkage (Beta-Binomial prior: $\frac{\text{wins} + 3}{\text{games} + 6}$) so strong outliers get a meaningful boost while small/even records stay near neutral.
* **Training Loss vs. Evaluation Metrics:** Train the neural network using Huber Loss (behaves like MSE for normal games but dampens sensitivity to extreme blowouts, directly addressing V1 blowout variance). Keep **Win Accuracy (%)** and **Combined Error (Spread + Point Differential)** as the primary evaluation benchmarks.
* **Strict Anti-Leakage Rule:** All rolling team stats, EWMA momentum features, and coach H2H records must be computed strictly chronologically using only prior games. Feature scalers must be fit on the training split only.

---

## Detailed Step-by-Step Build Plan (2-Person Parallel Execution)

### Phase 1: Data Pipeline & Feature Engineering (Completed)

**Goal:** Produce a clean, normalized, leak-free dataset where every row represents a `(Season, Week, Home_Team, Away_Team)` matchup.

1. **Historical Pull & Advanced Metrics (Person A — `phase1-data-pull`)**
   * Pull 2015–2025 play-by-play, schedules, weekly rosters, contracts, injuries, snap counts, trades, and draft picks via `nflreadpy`.
   * Standardize relocated team abbreviations (`OAK -> LV`, `SD -> LAC`, `STL -> LA`) and clean indoor/missing weather.
   * Compute strictly pre-game rolling team stats (EPA/play, success rate, PPG, points allowed) and EWMA momentum (3- and 5-game spans).
2. **Org Hierarchy & Coach Matchup Features (Person B — `phase1-org-features`)**
   * Build `data/org_archetypes.csv` encoding Head Coaches, GMs, and Owner archetypes (`1–3` tiers).
   * Implement `src/data/coach_h2h.py` computing chronological H2H records, Beta-Binomial shrinkage ($\frac{\text{wins} + 3}{\text{games} + 6}$), and binomial significance flags.
3. **Sync Point 1 (GitHub Merge):** Merge into `main` on standardized join keys (`season`, `week`, `game_id`, `team`).

### Phase 2: The Day-by-Day Simulation Engine (Current Phase)

**Goal:** Build a pure-Python state machine that simulates a full 18-week NFL season day by day, including a 14-team playoff bracket and offseason rollovers, with a pluggable score predictor and structured event log.

1. **Core Calendar & State Machine (Person A — `phase2-sim-engine`)**
   * Build `Player`, `Team` (with dynamic `get_active_strength()`), `Game`, `SimEvent`, and `LeagueState` in `src/sim/models.py`.
   * Build the nested loop in `src/sim/engine.py`: `Season` $\rightarrow$ `Week (1–18)` $\rightarrow$ `Day (Mon–Sun)` $\rightarrow$ `Playoffs` $\rightarrow$ `Offseason`:
     * **Mon:** Recovery ticks (decrement `injury_weeks_left`), MNF execution, standings/stats update.
     * **Tue:** Midweek retirement rolls, depth signings, pre-deadline trade rolls (Weeks 1–8).
     * **Wed:** Practice injury rolls.
     * **Thu:** Practice injury rolls + Thursday Night Football + in-game injury rolls.
     * **Fri:** Final game-status designations (`Questionable` resolved to `Healthy` or `Out`).
     * **Sat:** Roster lock / prep.
     * **Sun:** Main slate execution + in-game injury rolls + standings/stats update.
     * **Playoffs:** 14-team bracket (Wild Card, Divisional, Conference, Super Bowl).
     * **Offseason:** Age players `+1`, decrement contracts, run offseason retirements, lightweight re-signing/free agency, rookie draft, and next-season schedule generation.
   * Define `src/sim/events_interface.py` (with `StubEventEngine`) and `src/sim/predictor.py` (with `BaselineScorePredictor` placeholder until Phase 4).
2. **Probabilistic Event Module (Person B — `phase2-prob-events`)**
   * Fit empirical parameters once from `data/raw/` into `data/processed/event_params.json` (`src/sim/fit_event_models.py`) for fast Monte Carlo loading:
     * **Injury Tier Probabilities:** 4-tier categorical model conditioned on position bucket, age, and workload/snap share (with lower practice-day scaling).
     * **Trade Probability:** Weeks 1–8 only, weighted by losing record (`< .400`), expiring contract (`contract_years_left == 1`), and `gm_aggressiveness_tier`.
     * **Retirement Probability:** Logistic curve by `age` and `position` (full curve in offseason, rare fraction midweek).
     * **Rookie Draft:** 7-round draft class generation based on historical positional frequencies and round-anchored `impact_rating` with variance.
   * Implement `EmpiricalEventEngine` conforming to `src/sim/events_interface.py` (`roll_injuries`, `roll_trades`, `roll_retirements`, `run_rookie_draft`) using a passed-in `np.random.Generator` for determinism.
3. **Sync Point 2 (GitHub Merge):**
   * Plug `EmpiricalEventEngine` into `SeasonSimulator`.
   * Run a deterministic 3-season dry run verifying roster validity, injury recovery, offseason rollovers, and `SimEvent` logging.

### Phase 3: PyTorch GRU/LSTM Score Predictor

**Goal:** Train the neural network on real historical data to map a sequence of team-week states to `[Home_Score, Away_Score]`.

1. **Sequence Dataset & DataLoader (Person A)**
   * Structure inputs as 3D tensors: `(batch_size, sequence_length, num_features)` feeding the last 8–16 weeks of each team's state.
   * Split chronologically to prevent leakage: **Train:** 2015–2022, **Validation:** 2023, **Test:** 2024–2025.
2. **Model Architecture & Training Loop (Person B)**
   * Build a PyTorch `nn.Module` using a 2-layer GRU followed by `LayerNorm`, `Dropout`, and a linear head outputting `[Home_Score, Away_Score]`.
   * Apply Xavier/Orthogonal initialization, gradient clipping (`max_norm=1.0`), and `AdamW` optimizer.
   * Train with Huber Loss; evaluate on Win Accuracy (%) and Combined Error (Spread + Point Differential).
3. **Sync Point 3 (GitHub Merge):** Tune hyperparameters and benchmark V2 directly against the V1 Week 11 / 2025 baseline.

### Phase 3.5: GRU Tuning, Box-Score Upgrade & V1 Alignment (`phase3.5-gru-tuning`)

**Goal:** Fix the Phase 3 weak spots (total points, box scores, roster blindness) and compare with V1 on V1's own formula.

1. **V1 formula:** the mean over games of `(|margin error| + |total points error|) / 2`, on V1's 14-game Week 11, 2025 slate (V1 = 14.50, ESPN analysts 10.8–11.7).
2. **Features:** pre-game roster strength and quarterback changes, pace, and offence-versus-defence matchups.
3. **Experiments:** `src/model/experiments.py`, compared on 2023 only; 2024–2025 is scored once, after the winner is locked.
4. **Simulator:** the same features computed live from `LeagueState`, replacing the hardcoded injury rule.

### Phase 4: Historical Calibration & Monte Carlo Rollouts

**Goal:** Validate the simulator against real NFL history, then plug the trained GRU into `ScorePredictor` for multi-year forecasting.

1. **Historical Backtest & Calibration (Person A)**
   * Backtest on **2024–2025**, the seasons the model has never seen. (2019–2021 is inside the 2015–2022 training split, so a backtest there would reuse games the model learned from.)
   * Seed the simulator with the 2024 preseason league and simulate 2 seasons forward (100+ Monte Carlo runs).
   * Compare simulated scoring, injury volume, trades, and win-total spreads against actual 2024–2025 NFL stats. Tune `event_params.json` on 2023 or earlier only, so 2024–2025 stays unseen.
2. **Monte Carlo Runner & Stress Tests (Person B)**
   * Build `run_monte_carlo(n_sims=1000, n_years=3)` using `multiprocessing` or batched GPU inference.
   * **3-Year Forecast (2027–2029):** Aggregate franchise win distributions and confidence intervals.
   * **10-Year Stress Test (to 2036):** Plot league-wide PPG and score variance by year to verify the model does not drift or hallucinate.
3. **Sync Point 4 (GitHub Merge):** Generate V1 vs. V2 benchmark charts, 3-year win distributions, and 10-year drift plots.

### Phase 4A: Injury Calibration & 2024–2025 Backtest (`phase4a-calibration`)

Injuries were fitted on 2016–2023 only; 2024–2025 was scored once, 200 simulations per season, after every setting was final.

1. **Injuries:** the simulator hurt too few players but made each absence cost too much, because backups never gained rating by playing. Real / before / after: Out/IR per team-week 9.4 / 7.2 / 8.6, player-games missed per team 159 / 122 / 146, starting QB games 78 / 67 / 83, offensive lineup missing 5.9% / 6.8% / 6.7%.
2. **Scoring anchor stays on:** without it, ten-year runs average 21.2 points per team (20.8 before calibration) against the 22.9 training mean.
3. **Backtest (simulated / actual):** 2024 PPG 22.5 / 22.9, margin 11.7 / 11.2, win-total SD 3.0 / 3.6; 2025 PPG 22.6 / 23.0, margin 11.7 / 11.2, SD 3.0 / 3.4. Over 64 team-seasons, 53% fell inside the 50% range and 84% inside the 90% range (a perfect simulator would score about 61% and 93%, as wins are whole numbers). Win MAE 2.72 (always 8.5: 3.00), r 0.39, playoff Brier 0.225 (constant: 0.246).
4. **Known limits:** extreme seasons happen more often than simulated; multi-year runs start every later season with nobody on reserve.

### Phase 4B: Multi-Year Rollouts & 10-Year Stress Test (`phase4b-monte-carlo-rollouts`)

`src/sim/monte_carlo.py` runs seeded rollouts in parallel; the worker count never changes a result. Every rollout starts from the real end of 2025 and simulates 2026 as an unreported bridge. With the Phase 3.5 model it passed the 10-year check, but it showed that **roster talent had no effect**: a team's best or weakest healthy roster gave the same prediction. Phase 4C fixes that and replaces its forecasts.

### Phase 4C: Player Quality, Impact Buckets & Retrained Model (`phase4c-roster-quality`)

1. **Player values** (`src/data/player_value.py`): every player rated per game from play-by-play, on one scale. Offensive linemen can only be given their line's results.
2. **Impact buckets** (`src/data/player_outlook.py`): the chance of a very negative, negative, neutral, positive or very positive season, from impact rating, form, age, contract, team changes and missed games. Fitted on 2015-2022 careers; on 2023, unseen, expected and actual values correlate 0.2-0.75 by position. Missed games did not change how well players perform afterwards.
3. **Simulator** (`src/sim/development.py`): each player draws a bucket every season, and again when traded mid-season. About 40 offseason trades a year were added.
4. **Model:** retrained with quarterback, skill, line, front and secondary value. Chosen on 2023, scored once on 2024-2025: winners 69.9% (Phase 3.5 67.8%, Vegas 68.2%), combined error 20.10 (20.20, 19.78). Neither gap is large enough to rule out luck.
5. **What factors are worth** (`src/sim/impact_check.py`, wins, good against bad version): other starters a bucket up or down 3.7, quarterback's year 1.7, prime against aging starters 1.1, six injured starters 1.0, two stars traded 0.9, coach 0.9, quarterback out 0.9, owner 0.6, GM 0.4, three rookies 0.4 a season. In a single simulated season players explain 12-16% of the variance in wins, owner and GM tiers 3-5%.
6. **Backtest 2024-2025** (200 runs each; Phase 4A in brackets): win correlation 0.48 (0.39), win MAE 2.68 (2.72), playoff Brier 0.213 (0.225).
7. **10-year check:** passed. PPG 22.9 in years 1 and 10, win-total SD 2.8.
8. **Known limits:** win totals are a little too even (SD 2.8, real 3.4-3.6 in 2024-2025); rosters run nearly a year older than real ones; and averages over 1,000 runs still follow the fixed owner, GM and coach inputs by 2029 (87% of the spread), because nobody can know now who will be good then.

### Phase 5 (Joint Deliverable): Retro Bowl-Style Terminal Animation

**Goal:** Build an interactive, retro-styled terminal UI (using Python `rich` or `textual`) that consumes the simulator's structured `SimEvent` log in real time.

* Live ASCII football field / drive visualization and scoreboard for featured games.
* Scrolling midweek news ticker (injuries, practice reports, Tuesday trades, surprise retirements, draft picks).
* Season standings and playoff bracket view.
* Built jointly by both developers as a clean visual layer on top of `SeasonSimulator` without modifying core simulation math.

### Phase 5 Release: Simulator Polish, Player Box Scores & Sim Bowl (`phase5-final-release`)

The score model is the locked Phase 4C one, and 2024-2025 was not used for any choice. New rates are fitted on 2015-2023.

1. **Win spread:** each team draws a hidden season-long swing (`SEASON_SWING`, 3 points of margin) and game noise shrinks to match. Win-total SD 2.8 before, 3.3 now, with margins (11.3) and scoring (22.9) unchanged. The release target was 3.2-3.5. Real 2015-2023 seasons average 3.0, which a swing of 2 would match (`src/sim/calibrate_spread.py`).
2. **Roster age:** players now leave the league by age and role, counted from their last season on a 53-man roster, and aging backups lose close calls to younger ones. Average age 27.1 before, 26.3 now (26.1 in 2027, 26.4 from 2032); real 26.0.
3. **Front offices:** coaches and general managers are fired at real rates given two years of results. About seven coaches change a year, as in real seasons. This did **not** loosen the grip of the 2025 ratings on far-off forecasts: owner and GM tiers explain 81% of the spread in teams' mean 2029 wins (78% before, on the same measure), because owners do not change. That spread is small, though: an SD of 0.5 wins.
4. **Player box scores** (`src/sim/stat_allocator.py`): off by default. They add up to the final score exactly, use only healthy players and never change a result.
5. **Sim Bowl** (`src/sim/season_show.py`) now runs on the trained model and shows real scorers, box scores, leaders and the MVP race. `run_sim.py` starts it, or prints a season.

---

## Stretch Goals (Post-V2 Core)

* **Playoff-Specific Module:** Separate postseason weighting layer scaling up Head Coach and player-vs-player matchup weights while zeroing out Owner impact.
* **Web Evaluation Dashboard:** Lightweight browser UI displaying V1 vs. V2 error breakdowns, sensitivity plots, and 3-year franchise win rankings.
