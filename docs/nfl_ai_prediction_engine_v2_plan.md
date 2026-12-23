# NFL AI Prediction Engine (V2) — Technical Architecture & Build Plan

## Key Architectural Decisions

* **GRU vs. LSTM:** Both **GRU** and **LSTM** maintain memory across time steps (weeks/seasons) using gating mechanisms to prevent vanishing and exploding gradients. A **GRU** uses 2 gates instead of 3, resulting in fewer parameters, faster training, and less overfitting on NFL-sized datasets, making it the recommended default.
* **Daily Loop vs. SimPy:** SimPy is designed for continuous-time queuing systems. A **pure Python day-by-day loop** (Monday–Sunday inside each week) cleanly models midweek events (Tuesday retirements, Wednesday–Friday injury reports, Thursday Night Football, Sunday slates) while running significantly faster and staying easier to debug.
* **Monte Carlo & Injury Modeling:** Instead of modeling individual body-part injuries, bucket injuries into **severity tiers** (`Healthy`, `1–2 Weeks`, `3–6 Weeks`, `Season-Ending IR`) using a categorical distribution conditioned on position, age, and workload. The **Monte Carlo runner** executes the full season simulator $N$ times (e.g., $N = 1000$) with different random seeds to produce full probability distributions of team wins and scores.
* **Head Coach Record Significance:** Testing a coach's head-to-head record against $0.500$ uses a **binomial test** ($H_0: p = 0.50$). Because NFL head-to-head sample sizes are small, pair this with **Bayesian shrinkage** (e.g., a Beta-Binomial prior such as $\frac{\text{wins} + 3}{\text{games} + 6}$) so strong outliers get a meaningful boost while small/even records stay near neutral.
* **Training Loss vs. Evaluation Metrics:** Train the neural network using **Huber Loss** (behaves like MSE for normal games but dampens sensitivity to extreme blowouts, directly addressing V1 blowout variance). Keep **Win Accuracy (%)** and **Combined Error (Spread + Point Differential)** as the primary evaluation benchmarks.

---

## Detailed Step-by-Step Build Plan (2-Person Parallel Execution)

### Phase 1: Data Pipeline & Feature Engineering
**Goal:** Produce a clean, normalized, leak-free dataset where every row represents a `(Season, Week, Home_Team, Away_Team)` matchup.

1. **Historical Pull & Advanced Metrics (Person A)**
   * Pull 2015–2025 play-by-play, rosters, contracts, and weekly injury reports via `nflreadpy` / `nflfastR`.
   * Compute rolling pre-game team stats (EPA/play offense & defense, success rate, DVOA proxies, PPG, points allowed) using **strictly prior games** to prevent data leakage.
   * Add exponentially weighted moving averages (EWMA) for recent 3- and 5-game momentum.
2. **Org Hierarchy & Coach Matchup Features (Person B)**
   * Build lookup tables for **Head Coaches, GMs, and Owners** (tenure, historical win %, and categorical owner archetypes such as hands-off vs. active/meddling).
   * Implement the **Coach H2H Significance Feature**: compute prior head-to-head record between the two coaches (or coach vs. opposing franchise), apply a binomial test against $p = 0.50$, and output a smoothed multiplier via Beta-Binomial shrinkage ($\frac{\text{wins} + 3}{\text{games} + 6}$).
   * Build a rookie impact projection table based on draft capital (round/pick).
3. **Sync Point 1 (GitHub Merge):**
   * Merge into `data/processed/team_week_features.parquet`.
   * Standardize continuous features (`StandardScaler` fit *only* on the training split) to stabilize backpropagation.

---

### Phase 2: The Day-by-Day Simulation Engine
**Goal:** Build a pure-Python state machine that simulates a full 18-week NFL season day by day, including offseason rollovers.

1. **Core Calendar & State Machine (Person A)**
   * Create `Team`, `Player`, and `LeagueState` classes in Python.
   * Build the nested loop: `Season` $\rightarrow$ `Week (1–18)` $\rightarrow$ `Day (Mon–Sun)`:
     * **Mon/Tue:** Recovery ticks (decrement remaining injury weeks), trade/retirement rolls.
     * **Wed/Thu:** Practice injury rolls + **Thursday Night Football** game execution.
     * **Fri:** Final game-status designations (`Questionable`, `Doubtful`, `Out`) resolved into active rosters.
     * **Sun/Mon:** Main slate game execution + in-game injury rolls + standings/stats update.
   * Build the **Offseason Rollover**: increment player ages by 1, trigger age-based retirements, expire contracts, and inject rookie draft classes.
2. **Probabilistic Event Module (Person B)**
   * Estimate empirical base rates from Phase 1 historical data:
     * **Injury Tier Probabilities:** $P(\text{Tier} \mid \text{Position}, \text{Age}, \text{Workload})$ for tiers `{0: Healthy, 1: 1-2 wks, 2: 3-6 wks, 3: Season-Ending}`.
     * **Trade Probability:** Triggered pre-trade-deadline (Weeks 1–8), weighted upward for players on expiring contracts on teams below `.400`.
     * **Retirement Probability:** Logistic curve based on `Age` and `Position` (e.g., steeper climb for RBs at 29+, QBs at 37+).
   * Package as modular functions (`roll_daily_injuries()`, `roll_trades()`, `roll_retirements()`) accepting a NumPy random generator (`np.random.default_rng(seed)`) for reproducibility.
3. **Sync Point 2 (GitHub Merge):**
   * Wire Person B's probabilistic functions into Person A's daily loop.
   * Run a single-season dry run to verify roster validity, injury recovery timing, and dynamic team feature updates.

---

### Phase 3: PyTorch GRU/LSTM Score Predictor
**Goal:** Train the neural network on **real historical data** to map a sequence of team-week states to `[Home_Score, Away_Score]`.

1. **Sequence Dataset & DataLoader (Person A)**
   * Structure inputs as 3D tensors: `(batch_size, sequence_length, num_features)`—feeding the last 8–16 weeks of each team's state (active roster strength, coach/GM/owner encodings, and matchup H2H) to predict the upcoming game.
   * Split chronologically to prevent leakage:
     * **Train:** 2015–2022
     * **Validation:** 2023
     * **Test:** 2024–2025
2. **Model Architecture & Training Loop (Person B)**
   * Build a PyTorch `nn.Module` using a **2-layer GRU** (or LSTM) followed by `LayerNorm`, `Dropout`, and a linear head outputting 2 continuous values: `[Home_Score, Away_Score]`.
   * **Gradient Stability:** Apply Xavier/Orthogonal weight initialization, **gradient clipping** (`clip_grad_norm_(model.parameters(), max_norm=1.0)`), and the **AdamW** optimizer (adaptive momentum).
   * **Loss & Evaluation:** Train with **Huber Loss**; evaluate on **Win Accuracy (%)** and **Combined Error (Spread + Point Differential)**.
3. **Sync Point 3 (GitHub Merge):**
   * Train on historical data, tune hyperparameters (sequence length, hidden size, learning rate), and benchmark V2 directly against the V1 Week 11 / 2025 baseline.

---

### Phase 4: Historical Calibration & Monte Carlo Rollouts
**Goal:** Validate the simulator against real NFL history, then plug the trained GRU into the simulator for multi-year forecasting.

1. **Historical Backtest & Calibration (Person A)**
   * Seed the simulator with real 2018–2019 rosters and simulate 3 seasons forward (100+ Monte Carlo runs).
   * Compare simulated distributions (league-wide scoring, games missed to injury, trades/year, win-total spread) against actual 2019–2021 NFL stats. Adjust base rates if the sim is too injury-heavy or too conservative.
2. **Monte Carlo Runner & Stress Tests (Person B)**
   * Build `run_monte_carlo(n_sims=1000, n_years=3)` using Python `multiprocessing` (or vectorized batch inference on GPU) for fast execution.
   * **3-Year Forecast (2027–2029):** Aggregate win distributions, division winners, and top franchises across all runs.
   * **10-Year Stress Test (to 2036):** Run a 10-season rollout and plot average league PPG and score variance by year to verify the model does not drift or hallucinate as rosters turn over.
3. **Sync Point 4 (GitHub Merge):**
   * Generate final benchmark charts (V1 vs. V2 error comparison, 3-year win distributions, 10-year drift plot) and wire up a lightweight dashboard/UI.

---

## Stretch Goals (Post-V2 Core)

* **3-Year Franchise Win Rankings (2027–2029):** Output projected win distributions and confidence intervals for all 32 teams over the next three seasons.
* **Playoff-Specific Module:** Build a separate postseason inference weighting layer where **Head Coach** and **player-vs-player matchup** weights are scaled up, while **Owner** impact is zeroed out (since ownership effects are already reflected in regular-season roster construction).