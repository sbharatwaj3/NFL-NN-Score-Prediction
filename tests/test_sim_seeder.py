"""Seeding a league from real data. Needs the Phase 1 files."""

from collections import Counter

import pandas as pd
import pytest

from src.sim import seeder
from src.sim.models import DIVISIONS, ROSTER_MINIMUMS, ROSTER_SIZE


@pytest.fixture(scope="module")
def league():
    return seeder.seed_league(2024)


def players(league):
    return [p for t in league.teams.values() for p in t.roster]


def test_every_team_has_a_legal_53(league):
    assert set(league.teams) == set(DIVISIONS)
    for team in league.teams.values():
        assert len(team.roster) == ROSTER_SIZE
        counts = Counter(p.group for p in team.roster)
        assert all(counts[g] >= n for g, n in ROSTER_MINIMUMS.items()), team.team
    ids = [p.player_id for p in players(league) + league.free_agents]
    assert len(ids) == len(set(ids))


def test_player_values_are_sensible(league):
    for player in players(league):
        assert 0 <= player.impact_rating <= 1
        assert 20 <= player.age <= 50
        assert player.contract_years_left >= 1
    mahomes = next(p for p in league.teams["KC"].roster
                   if p.name == "Patrick Mahomes")
    assert mahomes.impact_rating > 0.9 and mahomes.contract_years_left >= 5


def test_stats_are_the_phase1_preseason_features(league):
    frame = pd.read_parquet(seeder.ONFIELD)
    opener = frame[(frame["season"] == 2024) & (frame["home_team"] == "KC")].iloc[0]
    stats = league.teams["KC"].rolling_stats
    assert stats["games_played"] == 0
    for name in ("ppg", "papg_ewm3", "off_epa_ewm5", "turnovers_forced"):
        assert stats[name] == pytest.approx(opener[f"home_{name}"])


def test_org_tiers_coaches_and_schedule(league):
    ravens = league.teams["BAL"]
    assert (ravens.owner_tier, ravens.gm_tier) == (1, 2)
    assert ravens.head_coach == "John Harbaugh"
    assert len(league.schedule) == 272
    strength = [t.get_active_strength()["offense"] for t in league.teams.values()]
    assert 0.85 < sum(strength) / 32 < 1.02


def test_missing_org_inputs_fall_back_to_neutral(tmp_path):
    league = seeder.seed_league(2024, org_path=tmp_path / "none.csv", h2h=False)
    assert {(t.gm_tier, t.owner_tier) for t in league.teams.values()} == {(2, 2)}
    assert league.h2h == {}


def test_snap_impact_reads_only_the_season_before():
    snaps = pd.DataFrame({
        "season": [2023] * 4 + [2024] * 4,
        "game_type": "REG",
        "pfr_player_id": "A",
        "player": "A Player",
        "position": "WR",
        "offense_pct": [0.8] * 4 + [0.1] * 4,
        "defense_pct": 0.0,
        "st_pct": 0.0,
    })
    impact = seeder.snap_impact(snaps, 2024)
    assert impact.loc["A", "impact"] == pytest.approx(0.8)


def test_history_stops_before_the_seeded_season(league):
    schedules = pd.read_parquet(seeder.RAW / "schedules.parquet")
    before = schedules[(schedules["season"] < 2024)
                       & schedules["home_score"].notna()]
    assert sum(r["games"] for r in league.h2h.values()) == len(before)


@pytest.mark.parametrize("season", [2015, 2025])
def test_first_and_last_data_seasons_seed(season):
    league = seeder.seed_league(season)
    assert {len(t.roster) for t in league.teams.values()} == {ROSTER_SIZE}


def test_unknown_season_is_rejected():
    with pytest.raises(ValueError):
        seeder.seed_league(2031)
