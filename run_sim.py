"""Watch or run one simulated NFL season, with player statistics.

    python run_sim.py --animate --season 2027   the Sim Bowl terminal show
    python run_sim.py --season 2027 --stats     one season, printed

Seasons start from the real end of 2025; the ones before ``--season`` are simulated
first. The same ``--seed`` always plays the same league. README.md lists the data
and model steps to run beforehand.
"""

import argparse
import random
import sys


def print_season(league):
    from src.sim.models import DIVISIONS
    from src.sim.season_show import made_up, record, stat_line

    result, stats = league.result, league.sim.stats
    final = result.games[-1]

    def who(line):
        return f"{made_up(line['name'], line['player_id'])} ({line['group']}, {line['team']})"

    print(f"\n{result.season} FINAL STANDINGS")
    for conference in ("AFC", "NFC"):
        for division in ("East", "North", "South", "West"):
            print(f"\n{conference + ' ' + division:12s}{'W-L':>7s}{'PF':>6s}{'PA':>6s}")
            teams = [t for t, place in DIVISIONS.items() if place == (conference, division)]
            for team in sorted(teams, key=lambda t: (
                    -result.standings[t][0] - result.standings[t][2] / 2,
                    result.standings[t][4] - result.standings[t][3])):
                wins, losses, ties, scored, allowed = result.standings[team]
                print(f"{team:12s}{record(wins, losses, ties):>7s}{scored:6d}{allowed:6d}")
    print(f"\nSuper Bowl: {final.away_team} {final.away_score}, {final.home_team} "
          f"{final.home_score}. Champion: {result.champion}")
    for title, line in (("MVP", stats.mvp(result.standings)), ("OPOY", stats.opoy())):
        print(f"{title}: {who(line)}, {stat_line(line, 99)}")
    print("\nLEAGUE LEADERS")
    for title, stat in (("Passing yards", "pass_yards"), ("Passing TDs", "pass_td"),
                        ("Rushing yards", "rush_yards"), ("Rushing TDs", "rush_td"),
                        ("Receptions", "receptions"), ("Receiving yards", "rec_yards"),
                        ("Receiving TDs", "rec_td"), ("Field goals", "fg_made")):
        print(f"{title:16s}" + "; ".join(
            f"{who(line)} {line[stat]:,}" for line in stats.leaders(stat, 3)))


def main(argv=None):
    from src.sim import season_show as show

    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--season", type=int, default=2027)
    parser.add_argument("--seed", type=int, help="replays a league; random if left out")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--animate", action="store_true", help="watch it in the terminal")
    mode.add_argument("--stats", action="store_true",
                      help="print standings, awards and leaders")
    args = parser.parse_args(argv)
    if args.season < show.FIRST_SEASON:
        parser.error(f"--season must be {show.FIRST_SEASON} or later")
    if args.animate:
        if sys.platform != "win32":
            parser.error("--animate needs Windows; --stats works everywhere")
        show.main(args.seed, args.season)
        return
    sys.stdout.reconfigure(errors="replace")  # a few names have accents
    seed = random.randrange(10_000) if args.seed is None else args.seed
    print(f"Simulating {show.FIRST_SEASON} to {args.season}, seed {seed} ...", flush=True)
    print_season(show.League(seed, args.season))


if __name__ == "__main__":
    main()
