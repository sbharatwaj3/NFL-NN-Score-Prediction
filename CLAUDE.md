# NFL-NN-Score-Prediction (V2)

## Project scope
- **Model:** PyTorch 2-layer GRU (Huber Loss, AdamW, gradient clipping, LayerNorm) predicting `[Home_Score, Away_Score]` from a time series of prior games.
- **Simulator:** Pure-Python, day-by-day (Mon–Sun) Monte Carlo NFL season simulation engine.
- Layout: `src/data/` (pulls, features, constants), `src/model/` (GRU), `src/sim/` (simulator), `tests/`, `notebooks/`. `data/raw/` and `data/processed/` are git-ignored.

## Core evaluation metrics
- **Win Accuracy (%)** — share of games where the predicted winner is correct.
- **Combined Error (Spread + Point Differential)** — mean |margin error| + mean |total points error|. Headline figure for the 570-game test.
- **V1 Combined Error** — V1's exact formula: the mean over games of (|margin error| + |total points error|) / 2, so half of the figure above. V1's 14.5 and ESPN's ~11 are on this scale, over V1's 14 Week 11, 2025 games (no NYJ @ NE). Never compare across the two scales.

## Anti-leakage rule (strict)
- All rolling team stats, EWMA momentum, and coach H2H features must be computed **strictly chronologically using only prior games**. A game's own result (and anything after it) must never feed its features.
- Scalers (and any other fitted transforms) are **fit on the training split only**, then applied to validation/test.
- Splits are chronological, never random: train 2015–2022, validation 2023, test 2024–2025.
- Choose features, settings and models on 2023 only. Score 2024–2025 once, after locking the choice.
- Historical backtests (Phase 4) use 2024–2025, never the training seasons.

## Standard join keys
`season`, `week`, `game_id`, `team` — `team` always uses standardized 3-letter codes. Normalize with `TEAM_MAP` in `src/data/constants.py` (`OAK -> LV`, `SD -> LAC`, `STL -> LA`, plus `WSH` and the 2015 roster codes `ARZ`, `BLT`, `CLV`, `HST`, `SL`) before any join. Key names are exported as constants (`SEASON`, `WEEK`, `GAME_ID`, `TEAM`, `JOIN_KEYS`).

## Git workflow (two people, parallel)
- `main` is the integration branch; keep it working.
- Person A: `phase1-data-pull` (branch off `main`) — raw data pulls via `nflreadpy`.
- Person B: `phase1-org-features` (branch off `main`) — organization/feature engineering.
- Open PRs into `main`; rebase/merge `main` regularly. Agree on column names via the join-key constants to avoid conflicts.
