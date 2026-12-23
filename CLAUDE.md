# NFL-NN-Score-Prediction (V2)

## Project scope
- **Model:** PyTorch 2-layer GRU (Huber Loss, AdamW, gradient clipping, LayerNorm) predicting `[Home_Score, Away_Score]` from a time series of prior games.
- **Simulator:** Pure-Python, day-by-day (Mon–Sun) Monte Carlo NFL season simulation engine.
- Layout: `src/data/` (pulls, features, constants), `src/model/` (GRU), `src/sim/` (simulator), `tests/`, `notebooks/`. `data/raw/` and `data/processed/` are git-ignored.

## Core evaluation metrics
- **Win Accuracy (%)** — share of games where the predicted winner is correct.
- **Combined Error (Spread + Point Differential)** — error on the predicted spread plus error on the predicted point differential.

## Anti-leakage rule (strict)
- All rolling team stats, EWMA momentum, and coach H2H features must be computed **strictly chronologically using only prior games**. A game's own result (and anything after it) must never feed its features.
- Scalers (and any other fitted transforms) are **fit on the training split only**, then applied to validation/test.
- Splits are chronological, never random.

## Standard join keys
`season`, `week`, `game_id`, `team` — `team` always uses standardized 3-letter codes. Normalize with `TEAM_MAP` in `src/data/constants.py` (`OAK -> LV`, `SD -> LAC`, `STL -> LA`, plus `WSH` and the 2015 roster codes `ARZ`, `BLT`, `CLV`, `HST`, `SL`) before any join. Key names are exported as constants (`SEASON`, `WEEK`, `GAME_ID`, `TEAM`, `JOIN_KEYS`).

## Git workflow (two people, parallel)
- `main` is the integration branch; keep it working.
- Person A: `phase1-data-pull` (branch off `main`) — raw data pulls via `nflreadpy`.
- Person B: `phase1-org-features` (branch off `main`) — organization/feature engineering.
- Open PRs into `main`; rebase/merge `main` regularly. Agree on column names via the join-key constants to avoid conflicts.
