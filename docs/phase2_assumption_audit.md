# Phase 2 probability engine: assumption audit

Seven assumptions checked against the 2015-2025 raw data (regular season)
before building. "Cannot test" means the data has no way to settle it.

| # | Assumption | Verdict |
|---|---|---|
| 1 | Collapse 20+ raw positions into 10 buckets | Partly false |
| 2 | Injury tiers from `injuries.parquet`; practice rate 10-15% | Data source false; practice rate cannot be tested |
| 3 | Workload and age multipliers | Workload true; age weak |
| 4 | Trades in weeks 1-8, three signals | Signals hold; deadline out of date |
| 5 | Retirement = leaving the rosters for good | False |
| 6 | 7 x 32 draft, ages 21-23, Gaussian noise | Partly false |
| 7 | Fit once into a JSON file | True |

## 1. Positions

Only 2015 uses detailed codes (23 of them). From 2016 nflverse uses 11 coarse
codes, and `DB` merges cornerbacks and safeties, so the work is mostly
splitting: `depth_chart_position` separates them. `src/sim/positions.py` maps
everything to QB, RB, WR, TE, OL, DL, LB, CB, S, ST. The simulator's players
carry only the roster code, so most defensive backs arrive as `DB`; the engine
uses pooled cornerback-and-safety parameters for them.

## 2. Injuries

- Only 6.6% of reserve-list roster weeks appear on the injury report. Spells
  built from the report alone are 86% one or two weeks and 0.3% seven or more.
- Onsets here are a game played followed by a game missed while on a reserve
  list or listed Out/Doubtful: 8,761 onsets in 248,787 player-games (3.5%).
- Lengths are in calendar weeks, byes included, as the simulator counts them.
- Of injuries with at least 7 games left to observe, 21% ended the season.
  A few percent returned after 7 or more weeks. Those are kept in tier 2, so
  tier 2 can exceed 6 weeks.
- The data is one row per week, so practice and game injuries cannot be told
  apart. The practice rate (12% of game rate), practice tier mix (80/15/5) and
  the share of knocks first listed Questionable (half) are assumed. The
  simulator settles Questionable players at 75% to play. Game rates are lowered
  so that a week's total matches history.
- **Changed in Phase 4A.** The figures in this section are the original fit. An
  onset is now any healthy week on the 53-man roster followed by a game missed
  hurt, because that is who the simulator rolls. Questionable players who sat are
  counted, COVID-list weeks are not, and 2015 is left out. Workload uses the
  simulator's own preseason rating, and a quarterback's risk depends on whether
  he starts. See `src/sim/calibrate_injuries.py`.
- Position: RB 3.9%, LB 3.6%, QB 3.5% per game; CB highest (4.4%); K/P/LS 0.8%.
  "RBs and LBs get hurt more than QBs" barely holds.

## 3. Workload and age

- Workload: 2.9% per game under a 20% snap share, 4.3% above 80%. It levels
  off above 60%.
- Age: 3.4% at 24-26 against 3.9% at 30-32. RBs show no rise (3.6% at 24-26,
  4.1% at 27-29). One pooled age curve is used, not one per position.

## 4. Trades

- Deadline: after Week 8 through 2023, **after Week 9 from 2024**
  ([NFL](https://nfl.com/news/nfl-owners-extend-trade-deadline-to-follow-week-9-games-of-2024-nfl-season)).
  The engine follows the agreed weeks 1-8 and counts later trades in week 8.
- Seller below .400: 51% of selling teams against 36% of team-weeks (about 2.0x).
- Expiring contract: 60% of traded players against 44% of rostered ones
  (about 1.8x). The contract data only records the signing year. Excluding
  same-year signings shrinks the gap to 68% against 61%.
- GM aggressiveness: tier 3 teams traded far more often than tier 1. This is
  **not independent evidence**: the tiers were assigned in Phase 1 by an AI
  that knew how those seasons went, partly from trading history.
- Only 11% of real in-season trades send players both ways. The engine always
  swaps a depth player back, to keep roster sizes steady.

## 5. Retirements

- Of players who never reappear, only 15% had played a quarter of the snaps in
  their last season, and 47% were 26 or younger. That is mostly cuts.
- The curve is fitted on established players only, and counts someone as gone
  after two missing seasons.
- Fitted chance of leaving, by age:

| Position | 29 | 31 | 33 | 37 | 39 |
|---|---|---|---|---|---|
| RB | 19% | 33% | 50% | 81% | 90% |
| WR | 16% | 27% | 43% | 75% | 86% |
| QB | 5% | 7% | 10% | 18% | 24% |

  The RB climb comes later than 29-30, and QBs have no steep jump at 37-39.
- Mid-season retirements are rare: about 1.8 a season since 2021.

## 6. Rookie draft

- Rounds 3-7 average 37-41 picks with compensatory selections, about 257 a
  year. The engine samples real round sizes.
- 88% of picks are 21-23 and 12% are 24 or older; ages are sampled from data.
- Four-year contracts: true (99% of first-round deals).
- Rookie playing time is very skewed (median 62% of snaps in round 1, 0% in
  round 7), so `impact_rating` is resampled from real rookie seasons instead
  of adding Gaussian noise.

## 7. Parameter file

`src/sim/fit_event_models.py` takes about 20 seconds and writes
`data/processed/event_params.json`, which loads in milliseconds. It accepts
`--through-season` so that a backtest does not learn from its own future.

## Inside the simulator

`SeasonSimulator` with `EmpiricalEventEngine`, from real 2025 rosters:

| Per season | Fitted engine | Placeholder engine | History |
|---|---|---|---|
| Injuries costing a game, weeks 1-18 | 880-935 | about 640 | about 910 (2021-2025) |
| Share of them season-ending | about 20% | n/a | 21% |
| Trades | 17 on average (60 seasons) | 0-3 | about 17 (recent) |
| Retirements | 160-220 | 85-165 | 200-275 established players left |
| Draft picks | 255-265 | 224 | about 257 |

- Tests check, at every game over three seasons, that a player is unavailable
  exactly when a rolled injury says so.
- **A timing fix was needed in `engine.py`.** Recovery ran before the Monday
  night game, so a player could heal just in time for it: a one-week injury
  cost no games if the next game was on a Monday. It now runs afterwards.
- The simulator's development and depth-chart rules keep quality steady over
  ten seasons (top 700 players: 0.79 after one season, 0.76 after ten).
- One of the simulator's tests required a trade in a particular seeded season.
  The placeholder makes none in roughly one season in ten, so that requirement
  was removed.
