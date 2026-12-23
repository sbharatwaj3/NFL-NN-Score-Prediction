"""A small synthetic league so core tests need no data files."""

from src.sim.models import DIVISIONS, LeagueState, Player, Team

DEPTH = {"QB": 3, "RB": 4, "WR": 7, "TE": 3, "OL": 9, "DL": 9, "LB": 6,
         "DB": 9, "K": 1, "P": 1, "LS": 1}


def make_roster(team):
    roster = []
    for position, count in DEPTH.items():
        for depth in range(count):
            roster.append(Player(
                player_id=f"{team}-{position}{depth}", name=f"{team} {position}{depth}",
                position=position, age=25, impact_rating=max(0.05, 0.95 - 0.2 * depth),
                contract_years_left=1 + depth % 4))
    return roster


def make_league(season=2030):
    teams = {code: Team(team=code, conference=conf, division=div,
                        roster=make_roster(code))
             for code, (conf, div) in DIVISIONS.items()}
    return LeagueState(season=season, teams=teams)
