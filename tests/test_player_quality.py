"""Phase 4C: player values, impact buckets, development, and that they matter.

Run player_outlook.py, the pipeline and train.py first.
"""

import json

import numpy as np
import pandas as pd
import pytest

from src.data import player_outlook as po
from src.data.player_value import season_values
from src.sim import impact_check
from src.sim import monte_carlo as mc
from src.sim.development import PlayerDevelopment
from src.sim.engine import SeasonSimulator
from src.sim.event_engine import EmpiricalEventEngine
from src.sim.gru_predictor import GRUScorePredictor
from src.sim.models import Player, lineup_report, lineup_values
from src.sim.seeder import seed_finished_season, seed_league

MANNING, DIGGS = "00-0010346", "00-0031588"
REGULAR = dict(impact=0.8, form=0.5, known=30, age=27, contract_year=0, rookie_deal=0,
               cap_share=0.05, new_team=0, traded=0, missed=0)


@pytest.fixture(scope="module")
def model():
    return po.OutlookModel.from_file()


@pytest.fixture(scope="module")
def outlook():
    return pd.read_parquet(po.OUTLOOK).set_index(["gsis_id", "season"])


def chances(model, group, **changes):
    values = {**REGULAR, **changes}
    x = po.predictors([group], *(np.array([v], float) for v in values.values()))
    return model.probabilities([group], x)[0]


# ----------------------------------------------------------------- buckets

@pytest.mark.parametrize("group", po.VALUE_GROUPS)
def test_buckets_respond_to_impact_and_age(model, group):
    base = chances(model, group)
    assert base.sum() == pytest.approx(1) and (base >= 0).all()
    low, high = chances(model, group, impact=0.2), chances(model, group, impact=1.0)
    # A higher rating means more upside and less downside, never the reverse.
    assert high[4] >= low[4] and high[0] <= low[0]
    peak = po.PEAK_AGE[group]
    prime, old = chances(model, group, age=peak), chances(model, group, age=peak + 5)
    assert old[0] > prime[0] and old[4] < prime[4]


def test_contract_and_trade_change_the_chances(model):
    base = chances(model, "WR")
    for change in (dict(cap_share=0.12), dict(contract_year=1), dict(rookie_deal=1),
                   dict(new_team=1, traded=1)):
        assert not np.allclose(chances(model, "WR", **change), base, atol=1e-4), change


def test_expected_value_predicts_the_unseen_2023_season(outlook):
    data = outlook[(outlook["games"] >= 8) & (outlook["share"] >= 0.3)]
    data = data.xs(2023, level="season")
    assert data["expected"].corr(data["value"]) > 0.5


def test_real_careers_look_as_they_did(outlook):
    """Manning collapsed in 2015; Diggs broke out after his trade to Buffalo."""
    assert outlook.loc[(MANNING, 2015), "value"] < -1
    manning = outlook.loc[(MANNING, 2015)]
    assert manning["expected"] < 0.5 * manning["form"]  # age 39 was held against him
    diggs = outlook.loc[(DIGGS, 2020)]
    assert diggs["traded"] == 1 and diggs["value"] > 1.5
    assert diggs["p_very_positive"] > 0.25


def test_preseason_table_ignores_the_season_and_everything_after():
    history = season_values(pd.read_parquet(po.GAMES))
    changed = history.copy()
    changed.loc[changed["season"] >= 2021, "value"] += 10
    before, after = (po.preseason_table(2021, h) for h in (history, changed))
    pd.testing.assert_frame_equal(before, after)
    assert not po.preseason_table(2022, changed).equals(po.preseason_table(2022, history))


def test_an_extension_signed_midseason_stays_hidden():
    contracts = pd.read_parquet(po.RAW / "contracts.parquet")
    live = contracts[contracts["gsis_id"].notna() & (contracts["year_signed"] > 0)]
    old = live[(live["year_signed"] < 2021) & (live["year_signed"] + live["years"] > 2021)]
    new = live[live["year_signed"] == 2021]
    both = sorted(set(old["gsis_id"]) & set(new["gsis_id"]))
    assert both
    used = po.contracts_before(2021)
    for player in both[:20]:
        assert used.loc[player, "cap_share"] in set(
            old.loc[old["gsis_id"] == player, "apy_cap_pct"].fillna(0))


# ------------------------------------------------------------- development

def simulator(seed=0, season=2025):
    league = seed_finished_season(season)
    predictor = GRUScorePredictor(fast=True)
    predictor.seed_history(league, before=season + 1)
    sim = SeasonSimulator(league, np.random.default_rng(seed),
                          events=EmpiricalEventEngine.from_file(), predictor=predictor,
                          development=PlayerDevelopment.from_file())
    sim.run_offseason()
    return sim


def test_seeded_league_matches_the_training_inputs():
    """Week 1 of 2025 from the simulator against the pipeline's own table."""
    league = seed_league(2025)
    table = pd.read_parquet(mc.seeder.ROOT / "data/processed/roster_strength.parquet")
    table = table[(table["season"] == 2025) & (table["week"] == 1)].set_index("team")
    gaps = []
    for code, team in league.teams.items():
        report = {**team.lineup_values(), **lineup_report(team.roster)}
        gaps.append([report[name] - table.loc[code, name] for name in (
            "qb_value", "skill_value", "line_value", "front_value", "secondary_value")])
    assert np.abs(gaps).mean(axis=0).max() < 0.1


def test_a_season_becomes_part_of_a_players_form():
    player = Player("x", "x", "WR", 27, 0.8, 2, form_total=6.0, form_games=10.0,
                    value_total=24.0, value_games=12.0, snap_games=12, outlook=0.2)
    league = type("League", (), {"teams": {}, "free_agents": [player]})()
    PlayerDevelopment.from_file().end_season(league)
    assert player.form_games == pytest.approx(0.6 * 10 + 12)
    assert player.form == pytest.approx((0.6 * 6 + 24) / (18 + 8))
    assert player.impact_rating > 0.8  # better than expected earns snaps
    assert player.missed == pytest.approx(1 - 12 / 16) and player.value_games == 0


def test_draws_are_repeatable_and_follow_the_chances():
    one, two, other = (simulator(seed) for seed in (3, 3, 4))
    for sim in (one, two, other):
        sim._draw_buckets()

    def drawn(sim):
        return {p.player_id: p.season_value for t in sim._teams() for p in t.roster}

    assert drawn(one) == drawn(two) != drawn(other)
    players = [p for t in one._teams() for p in t.roster if p.group in po.VALUE_GROUPS]
    share = pd.Series([p.bucket for p in players]).value_counts(normalize=True)
    assert set(share.index) == set(po.BUCKETS)
    stars = [p.season_value for p in players if p.impact_rating > 0.8]
    fringe = [p.season_value for p in players if p.impact_rating < 0.2]
    assert np.mean(stars) > np.mean(fringe) + 0.3


def test_a_traded_player_gets_a_new_draw():
    sim = simulator()
    sim._draw_buckets()
    kc, buf = sim.league.teams["KC"], sim.league.teams["BUF"]
    mine, theirs = (max((p for p in t.roster if p.group == "WR"),
                        key=lambda p: p.impact_rating) for t in (kc, buf))
    before = mine.season_value, theirs.season_value
    sim._trade([sim.league.trade("KC", mine, "BUF", theirs)])
    assert mine in buf.roster and mine.traded and mine.new_team
    assert (mine.season_value, theirs.season_value) != before


def test_players_are_traded_between_seasons():
    sim = simulator()
    log = mc.CountingLog()
    sim._log(sim.events.roll_offseason_trades(sim.league, sim.rng))
    log.extend(sim.league.event_log)
    assert log.counts["TRADE"] > 10


# --------------------------------------------------------- does it matter?

def test_an_injured_star_is_replaced_by_his_backups_value():
    players = [("WR", 0.9, True, 2.0), ("WR", 0.8, True, 0.0), ("WR", 0.7, True, 0.0),
               ("WR", 0.2, True, -1.0)]
    healthy = lineup_values(players)["skill_value"]
    hurt = lineup_values([("WR", 0.9, False, 2.0), *players[1:]])["skill_value"]
    assert hurt == pytest.approx(healthy - 3.0 / 4.6)


def test_every_factor_moves_the_prediction():
    """The Phase 4B model ignored all of the roster ones."""
    sim = simulator()
    sim._draw_buckets()
    league, predictor = sim.league, sim.predictor
    home, away = league.teams["GB"], league.teams["CHI"]
    others = [league.teams[c] for c in ("CHI", "BUF", "LA", "MIA", "TEN", "DAL")]

    def margin():
        """Green Bay's average expected margin, home and away."""
        out = []
        for other in others:
            at_home = predictor._expected(home, other, {})[0]
            on_road = predictor._expected(other, home, {})[0]
            out += [at_home[0] - at_home[1], on_road[1] - on_road[0]]
        return np.mean(out)

    def with_record(rate):
        expected = predictor._expected(home, away, {"h2h_shrunk_rate": rate})[0]
        return expected[0] - expected[1]

    def total(wind):
        return predictor._expected(home, away, {"wind": wind})[0][:2].sum()

    def spread(change):
        """Margin with the good version minus margin with the bad one."""
        roster = {p: dict(vars(p)) for p in home.roster}
        tiers = home.owner_tier, home.gm_tier
        results = []
        for good in (True, False):
            change(sim, home, good)
            results.append(margin())
            for p, values in roster.items():
                vars(p).update(values)
            home.owner_tier, home.gm_tier = tiers
        return results[0] - results[1]

    assert spread(impact_check._quarterback) > 1.5
    assert spread(impact_check._lineup) > 1.5
    assert spread(impact_check._draft) > 0
    assert spread(impact_check._quarterback_injury) > 0
    assert spread(impact_check._injuries) > 0.5
    assert spread(impact_check._owner) > 0.3
    assert spread(impact_check._manager) > 0
    assert with_record(0.8) > with_record(0.2)
    assert total(0.0) > total(25.0) + 0.5


def test_saved_impact_check_shows_wins_for_each_factor():
    saved = json.loads(impact_check.OUTPUT.read_text(encoding="utf-8"))
    assert set(saved["factors"]) == set(impact_check.FACTORS)
    for name, result in saved["factors"].items():
        assert result["wins"] > 0, name
    assert saved["points_lost_to_wind"] > 0.5
