"""Phase 5: simulator polish, player box scores, the terminal show and the README.

Needs the Phase 1 files, models/gru_best.pt, data/processed/event_params.json,
player_usage_shares.json and the files from run_drift_10yr.py. Nothing here scores
the 2024-2025 test seasons.
"""

import json

import numpy as np
import pytest

from src.sim import monte_carlo as mc
from src.sim.event_engine import PARAMS_PATH, EmpiricalEventEngine
from tests.sim_fixtures import make_league


@pytest.fixture(scope="module")
def snapshot():
    return mc.build_snapshot()


@pytest.fixture(scope="module")
def engine():
    return EmpiricalEventEngine.from_file()


# ------------------------------------------------------- simulator polish

def test_season_swings_move_strength_without_adding_game_noise(snapshot):
    """Swings (and their echo) and game noise add up to the model's real errors."""
    from src.sim.gru_predictor import SWING_ECHO
    import pickle
    league, predictor = pickle.loads(snapshot)
    before = predictor._noise @ predictor._noise.T
    predictor.start_season(league, np.random.default_rng(1))
    swings = np.array([predictor._swings[code] for code in sorted(league.teams)])
    assert swings.mean() == pytest.approx(0, abs=1e-9) and 1 < swings.std() < 5
    lift = predictor._margin_effect  # what one point of swing does to all 12 values
    assert lift[0] - lift[1] == pytest.approx(1)
    after = predictor._game_noise @ predictor._game_noise.T
    np.testing.assert_allclose(
        after + 2 * SWING_ECHO * predictor.season_swing ** 2 * np.outer(lift, lift), before, atol=1e-4)

    home, away = league.teams["KC"], league.teams["BUF"]
    predictor._swings.update(KC=0.0, BUF=0.0)
    level = predictor._expected(home, away, {})[0]
    predictor._swings.update(KC=3.0, BUF=-1.0)
    moved = predictor._expected(home, away, {})[0]
    assert (moved[0] - moved[1]) - (level[0] - level[1]) == pytest.approx(4)
    assert moved[:2].sum() == pytest.approx(level[:2].sum())


def test_depth_veterans_leave_sooner_than_starters(engine):
    for age in (28, 31, 34):
        star = engine.retirement_probability("WR", age, 0.9)
        average = engine.retirement_probability("WR", age)
        assert engine.retirement_probability("WR", age, 0.1) > average > star
    # Kickers and backup quarterbacks last, however few snaps they get.
    for position in ("QB", "K"):
        assert (engine.retirement_probability(position, 33, 0.1)
                == engine.retirement_probability(position, 33, 0.9))


def test_losing_teams_replace_coaches_and_general_managers(engine):
    rng, changed = np.random.default_rng(0), {"COACH": [], "GM": []}
    for _ in range(60):
        league = make_league()
        for n, code in enumerate(sorted(league.teams)):
            team = league.teams[code]
            team.head_coach, team.gm_tier = f"Coach {code}", 1
            team.wins, team.losses = (3, 14) if n < 16 else (13, 4)
            team.prior_win_pct = 0.25 if n < 16 else 0.75
        bad = sorted(league.teams)[:16]
        for event in engine.roll_staff_changes(league, rng):
            changed[event.event_type].append(event.team in bad)
            json.dumps(event.payload)
            team = league.teams[event.team]
            if event.event_type == "COACH":
                assert team.head_coach != f"Coach {event.team}"
            else:
                assert team.gm_tier in (1, 2, 3)
    for kind, most in (("COACH", 0.75), ("GM", 0.5)):
        rate_bad = sum(changed[kind]) / (60 * 16)
        rate_good = (len(changed[kind]) - sum(changed[kind])) / (60 * 16)
        assert rate_good < 0.15 < rate_bad < most, (kind, rate_bad, rate_good)


def test_front_offices_change_over_a_long_run(snapshot):
    import pickle
    from src.sim.development import PlayerDevelopment
    from src.sim.engine import SeasonSimulator
    league, _ = pickle.loads(snapshot)
    coaches = {c: t.head_coach for c, t in league.teams.items()}
    owners = {c: t.owner_tier for c, t in league.teams.items()}
    sim = SeasonSimulator(league, np.random.default_rng(4),
                          events=EmpiricalEventEngine.from_file(),
                          development=PlayerDevelopment.from_file())
    sim.run_offseason()
    sim.simulate(2)
    kept = sum(t.head_coach == coaches[c] for c, t in league.teams.items())
    assert 8 <= kept <= 27  # about one in five changes a year
    assert owners == {c: t.owner_tier for c, t in league.teams.items()}
    names = [t.head_coach for t in league.teams.values()]
    assert len(set(names)) == 32


# ------------------------------------------------------- player box scores

PASS_TO_CATCH = (("completions", "receptions"), ("pass_yards", "rec_yards"),
                 ("pass_td", "rec_td"))


def points(side):
    """What a side's box score adds up to."""
    total = side["safeties"] * 2
    for line in side["players"].values():
        total += (6 * (line["rush_td"] + line["rec_td"]) + 3 * line["fg_made"]
                  + line["xp_made"] + 2 * line["two_pt"])
    return total


def check_box(game, box, available):
    """``available`` holds the IDs of everyone fit to play, by side."""
    from src.sim.stat_allocator import STATS
    for name, score in (("home", game.home_score), ("away", game.away_score)):
        side = box[name]
        assert points(side) == score, (game.game_id, name)
        assert sum(p["points"] for p in box["scoring"] if p["side"] == name) == score
        lines = side["players"].values()
        assert set(side["players"]) <= available[name]
        for line in lines:
            assert all(isinstance(line[s], int) and line[s] >= 0 for s in STATS)
            assert line["receptions"] <= line["targets"]
            assert line["completions"] + line["interceptions"] <= line["attempts"]
            assert line["rec_td"] <= line["receptions"] and line["rush_td"] <= line["carries"]
            assert line["fg_made"] <= line["fg_att"] and line["xp_made"] <= line["xp_att"]
        for thrown, caught in PASS_TO_CATCH:
            assert sum(p[thrown] for p in lines) == sum(p[caught] for p in lines)


@pytest.fixture(scope="module")
def tracked(snapshot):
    """One simulated season with box scores, and who was fit for each game."""
    import pickle
    from src.sim.development import PlayerDevelopment
    from src.sim.engine import SeasonSimulator
    fit = {}

    class Watched(SeasonSimulator):
        def _play_game(self, game):
            fit[game.game_id] = {
                side: {p.player_id for p in self.league.teams[code].roster if p.available}
                for side, code in (("home", game.home_team), ("away", game.away_team))}
            super()._play_game(game)

    league, predictor = pickle.loads(snapshot)
    sim = Watched(league, np.random.default_rng(6), predictor=predictor,
                  events=EmpiricalEventEngine.from_file(),
                  development=PlayerDevelopment.from_file(), track_player_stats=True)
    sim.run_offseason()
    start = len(league.event_log)
    result = sim.simulate_season()
    return sim, result, league.event_log[start:], fit


def test_box_scores_add_up_to_the_final_score(tracked):
    _, result, _, fit = tracked
    assert len(result.games) >= 285
    for game in result.games:  # every game, so well over the 20 asked for
        check_box(game, game.box, fit[game.game_id])


def test_every_possible_score_can_be_built():
    from src.sim.stat_allocator import split_score
    rng = np.random.default_rng(0)
    for score in [0, *range(2, 71)]:
        for _ in range(5):
            plays = split_score(score, 2.5, rng)
            assert sum(plays) == score and set(plays) <= {2, 3, 6, 7, 8}
    with pytest.raises(ValueError):
        split_score(1, 2.5, rng)


def test_an_injured_receivers_targets_go_to_healthy_teammates(snapshot):
    import pickle
    from src.sim.models import Game
    from src.sim.stat_allocator import StatAllocator
    league, _ = pickle.loads(snapshot)
    team = league.teams["CIN"]
    allocator = StatAllocator.from_file()
    star = max((p for p in team.roster if p.group == "WR"),
               key=lambda p: allocator.share(p, 0, "target", league.season + 1))
    game = Game("g", 2026, 1, "Sun", "CIN", "KC", home_score=27, away_score=20)

    def targets(rng):
        lines = [allocator.allocate(game, league, None, rng)["home"]["players"]
                 for _ in range(40)]
        return ({p: sum(line.get(p, {"targets": 0})["targets"] for line in lines) / 40
                 for p in {q for line in lines for q in line}})
    healthy = targets(np.random.default_rng(0))
    league.injure("CIN", star, 6)
    without = targets(np.random.default_rng(0))
    assert healthy[star.player_id] > 7 and star.player_id not in without
    assert sum(without.values()) == pytest.approx(sum(healthy.values()), rel=0.1)
    mates = [p.player_id for p in team.roster if p.group == "WR" and p is not star]
    assert (sum(without.get(p, 0) for p in mates)
            > sum(healthy.get(p, 0) for p in mates) + 2)


def test_season_leaders_look_like_real_ones(tracked):
    sim, result, _, _ = tracked
    stats = sim.stats
    low_high = {"pass_yards": (4000, 5600), "pass_td": (28, 56), "rush_yards": (1150, 2200),
                "rec_yards": (1200, 2000), "receptions": (90, 150), "rec_td": (10, 24),
                "rush_td": (10, 25)}
    for stat, (low, high) in low_high.items():
        top = stats.leaders(stat, 5)
        assert low <= top[0][stat] <= high, (stat, top[0][stat])
        assert [t[stat] for t in top] == sorted((t[stat] for t in top), reverse=True)
    teams = 2 * sum(not g.is_playoff for g in result.games)
    average = {s: sum(line[s] for line in stats.lines.values()) / teams
               for s in ("pass_yards", "rush_yards", "attempts", "carries")}
    for stat, real in (("pass_yards", 247.6), ("rush_yards", 113.7), ("attempts", 34.6),
                       ("carries", 26.6)):
        assert average[stat] == pytest.approx(real, rel=0.08), stat
    mvp, opoy = stats.mvp(result.standings), stats.opoy()
    assert mvp["games"] >= 10 and result.standings[mvp["team"]][0] >= 8
    assert opoy["group"] != "QB"


def test_touchdowns_are_logged_with_their_scorers(tracked):
    _, result, log, _ = tracked
    scored = {}
    for event in log:
        if event.event_type == "TOUCHDOWN":
            json.dumps(event.payload)
            scored[event.payload["game_id"]] = scored.get(event.payload["game_id"], 0) + 1
    for game in result.games:
        lines = [p for s in ("home", "away") for p in game.box[s]["players"].values()]
        assert scored.get(game.game_id, 0) == sum(p["rush_td"] + p["rec_td"] for p in lines)


# ------------------------------------------------- determinism and speed

def play_out(snapshot, seed, **options):
    import pickle
    import time
    from src.sim.development import PlayerDevelopment
    from src.sim.engine import SeasonSimulator
    league, predictor = pickle.loads(snapshot)
    sim = SeasonSimulator(league, np.random.default_rng(seed), predictor=predictor,
                          events=EmpiricalEventEngine.from_file(),
                          development=PlayerDevelopment.from_file(), **options)
    sim.run_offseason()
    started = time.perf_counter()
    result = sim.simulate_season()
    return ([(g.game_id, g.home_score, g.away_score) for g in result.games],
            result.champion, time.perf_counter() - started, sim)


def test_headless_runs_repeat_and_tracking_never_changes_a_result(snapshot):
    first, again, tracked = (play_out(snapshot, 8), play_out(snapshot, 8),
                             play_out(snapshot, 8, track_player_stats=True))
    assert first[:2] == again[:2] == tracked[:2]
    assert play_out(snapshot, 9)[0] != first[0]
    assert first[3].stats is None and tracked[3].stats.lines
    assert all(g.box is None for g in first[3].league.schedule)
    assert not any(e.event_type == "TOUCHDOWN" for e in first[3].league.event_log)
    assert min(first[2], again[2]) < 20  # seconds; about 3 on a laptop


def test_rollouts_do_not_track_players(snapshot):
    params = json.loads(PARAMS_PATH.read_text(encoding="utf-8"))
    seed = np.random.SeedSequence(3, spawn_key=(0,))
    a, b = (mc.simulate_rollout(snapshot, params, seed, 2026) for _ in range(2))
    assert np.array_equal(a["teams"], b["teams"])
    assert np.array_equal(a["league"], b["league"])


# ------------------------------------------------------------ calibration

@pytest.fixture(scope="module")
def saved_drift():
    from src.sim import run_drift_10yr as drift
    assert drift.OUTPUT.exists(), f"{drift.OUTPUT} is missing: run run_drift_10yr.py"
    return json.loads(drift.OUTPUT.read_text(encoding="utf-8"))["years"]


def check_calibration(rows):
    spread, age, points, margin = (np.mean([row[k] for row in rows]) for k in (
        "win_std", "player_age", "ppg", "mov"))
    assert 3.0 <= spread <= 3.8
    assert 25.5 <= age <= 26.7
    assert 22.3 <= points <= 23.5
    assert 10.8 <= margin <= 11.8


def test_saved_ten_year_run_is_calibrated(saved_drift):
    check_calibration(saved_drift)
    assert all(25.5 <= row["player_age"] <= 26.7 for row in saved_drift)


def test_a_fresh_run_is_calibrated(snapshot):
    """So the saved files cannot hide a later change to the simulator."""
    rollouts, _ = mc.run_rollouts(snapshot, 8, 2029, base_seed=55, workers=4,
                                  progress=False)
    _, _, league = mc.stack(rollouts, 2027)
    check_calibration([{name: values.mean() for name, values in league.items()}])


# ------------------------------------------------ the show and run_sim.py

@pytest.fixture(scope="module")
def shots():
    from src.sim.capture_ui import capture
    return capture(season=2026, seed=3, team="CIN", week=9)


def screen(cells):
    return "\n".join("".join(cell[0] for cell in row) for row in cells)


def test_the_show_runs_and_shows_player_statistics(shots):
    text = {name: screen(cells) for name, cells in shots.items()}
    assert "yard" in text["live_game"] and "CIN" in text["live_game"]
    for word in ("PASSING", "RUSHING", "RECEIVING", "KICKING", "TD: "):
        assert word in text["box_score"]
    for word in ("2026 STAT LEADERS", "MVP RACE", "OPOY", "PASSING YARDS"):
        assert word in text["leaders"]
    for word in ("LEAGUE WIRE", "TRAINING ROOM", "AFC NORTH"):
        assert word in text["standings"]
    assert "SIM-" not in "".join(text.values())  # generated players have names


def test_pictures_are_valid_svg(shots):
    from xml.etree import ElementTree
    from src.sim.capture_ui import to_svg
    for name, cells in shots.items():
        root = ElementTree.fromstring(to_svg(cells, name))
        words = [e.text for e in root.iter("{http://www.w3.org/2000/svg}text")]
        assert words == screen(cells).translate(str.maketrans("▀█▌", "   ")).split()


def test_run_sim_prints_a_season(capsys):
    import run_sim
    run_sim.main(["--season", "2026", "--stats", "--seed", "3"])
    out = capsys.readouterr().out
    for word in ("2026 FINAL STANDINGS", "AFC East", "Super Bowl:", "Champion:", "MVP:",
                 "OPOY:", "Rushing yards", "Receiving TDs"):
        assert word in out
    assert "SIM-" not in out
    for arguments in (["--season", "2025", "--stats"], ["--season", "2027"]):
        with pytest.raises(SystemExit):
            run_sim.main(arguments)


# --------------------------------------------------------------- the README

def test_readme_links_and_pictures_exist_and_are_published():
    import re
    import subprocess
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    readme = (root / "README.md").read_text(encoding="utf-8")
    pictures = re.findall(r"!\[[^\]]*\]\(([^)\s]+)", readme)
    links = [link.split("#")[0] for link in re.findall(r"(?<!!)\[[^\]]*\]\(([^)\s]+)\)", readme)
             if "://" not in link and not link.startswith("#")]
    assert len(pictures) >= 6
    assert any(p.startswith("reports/ui/") for p in pictures)
    assert any(p.startswith("reports/phase4b/") for p in pictures)
    for target in pictures + links:
        path = root / target
        assert path.exists(), target
        assert path.is_dir() or path.stat().st_size > 0, target
        ignored = subprocess.run(["git", "check-ignore", "-q", target], cwd=root)
        assert ignored.returncode == 1, f"{target} is gitignored"


# ------------------------------------------------- found by the code review

def test_nobody_catches_his_own_pass(tracked):
    sim, result, log, _ = tracked
    for line in (p for g in result.games for s in ("home", "away")
                 for p in g.box[s]["players"].values()):
        assert not (line["attempts"] and line["targets"]), line["name"]
    assert all(e.payload["player_id"] != e.payload["passer_id"] for e in log
               if e.event_type == "TOUCHDOWN")


def test_a_new_league_starts_without_old_swings(snapshot):
    import pickle
    league, predictor = pickle.loads(snapshot)
    predictor.start_season(league, np.random.default_rng(0))
    assert predictor._swings
    predictor.seed_history(league)
    assert not predictor._swings


def test_fast_forwarding_skips_the_awards():
    from src.sim import season_show as show
    seen = []

    class Quick(show.Show):
        def champion_card(self):
            self.fast = 3  # /sim 3 typed on the champion screen

        def awards(self):
            seen.append("awards")

        def play_day(self, *_):
            pass

    quick = Quick(None, 0)
    game = type("Game", (), dict(calendar_week=1, is_playoff=False))
    quick.league = type("League", (), dict(
        games={1: game}, days={(1, "Sun"): []}, players={},
        result=type("Result", (), dict(season=2026))))
    show_table, show.season_table = show.season_table, lambda *_: {}
    try:
        quick.season()
    finally:
        show.season_table = show_table
    assert seen == []


def test_an_outdated_parameter_file_is_refused(tmp_path):
    from src.sim.event_engine import load_params
    params = load_params()
    for part, key in (("retirements", "by_role"), (None, "staff")):
        old = json.loads(json.dumps(params))
        (old[part] if part else old).pop(key)
        path = tmp_path / f"{key}.json"
        path.write_text(json.dumps(old), encoding="utf-8")
        for load in (load_params, EmpiricalEventEngine.from_file):
            with pytest.raises(ValueError, match="fit_event_models.py"):
                load(path)
