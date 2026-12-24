"""Sim Bowl: a Retro Bowl style terminal show of simulated seasons.

Run from the repo root:  python run_sim.py --animate --season 2027 [--seed 5]

Each season is simulated first by the engine with the trained model, then its event
log is replayed. Scores, scorers, yards, injuries, trades and standings are the
engine's. The clock, the plays between scores and the names of generated players are
made up. Windows only (msvcrt).
"""

import math
import os
import random
import shutil
import sys
import threading
import time
from collections import Counter
from itertools import groupby
from pathlib import Path

if __package__ in (None, ""):  # allow running as a plain script
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

W, H, STAGE = 80, 24, 20
FPS = 24
DAYS = ("Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun")
ROUNDS = {19: "WILD CARD", 20: "DIVISIONAL", 21: "CONFERENCE", 22: "SUPER BOWL"}


def rgb(code):
    return tuple(int(code[i:i + 2], 16) for i in (0, 2, 4))


INK, PAPER, DIM, FAINT = rgb("12141c"), rgb("e8e6df"), rgb("8b8fa3"), rgb("343849")
GOLD, RED, GREEN, BLUE = rgb("ffc845"), rgb("ff5a4f"), rgb("5fd36a"), rgb("6fb3ff")
WHITE, SKIN, BALL = rgb("ffffff"), rgb("d9a066"), rgb("8a4b20")
TURF, TURF2 = rgb("2f8f3a"), rgb("2a8234")
TEAMS = {code: (rgb(a), rgb(b)) for code, a, b in (row.split() for row in """
ARI 97233F FFB612|ATL A71930 C9CDD2|BAL 3B2A8C C9A23A|BUF 1449A8 E03A4A
CAR 0085CA C9CDD2|CHI 1B2C52 E86A1F|CIN FB4F14 2A2A2A|CLE 5A2E0C FF5A1F
DAL 1C3F7C B8C4CC|DEN FB4F14 2A4E86|DET 0076B6 C2CAD0|GB 2B5A45 FFB612
HOU 1B3A57 D8323F|IND 1450A0 FFFFFF|JAX 00798A D7A22A|KC E31837 FFB81C
LA 1450B8 FFC72C|LAC 0080C6 FFC20E|LV 34373C C5CACD|MIA 008E97 FC6A2A
MIN 5B2C92 FFC62F|NE 1C3B66 D8323F|NO A8925F 2A2A2A|NYG 1D3C9A D8323F
NYJ 1B6B4A FFFFFF|PHI 0B6068 B4BCC0|PIT 3A3A3A FFB612|SEA 1F3F6B 69BE28
SF B8101A C6A96A|TB D50A0A 8A8078|TEN 4B92DB D8323F|WAS 7A2323 FFB612
""".strip().replace("|", "\n").splitlines())}

# -- pixel art ----------------------------------------------------------------

FONT = {k: v.split("/") for k, v in {
    "A": ".#./#.#/###/#.#/#.#", "B": "##./#.#/##./#.#/##.", "C": ".##/#../#../#../.##",
    "D": "##./#.#/#.#/#.#/##.", "E": "###/#../##./#../###", "F": "###/#../##./#../#..",
    "G": ".###/#.../#.##/#..#/.###", "H": "#.#/#.#/###/#.#/#.#", "I": "#/#/#/#/#",
    "J": "..#/..#/..#/#.#/.#.", "K": "#..#/#.#./##../#.#./#..#", "L": "#../#../#../#../###",
    "M": "#...#/##.##/#.#.#/#...#/#...#", "N": "#..#/##.#/#.##/#..#/#..#",
    "O": ".##./#..#/#..#/#..#/.##.", "P": "##./#.#/##./#../#..", "Q": ".##./#..#/#..#/#.##/.###",
    "R": "##./#.#/##./#.#/#.#", "S": ".##/#../.#./..#/##.", "T": "###/.#./.#./.#./.#.",
    "U": "#..#/#..#/#..#/#..#/.##.", "V": "#.#/#.#/#.#/#.#/.#.",
    "W": "#...#/#...#/#.#.#/##.##/#...#", "X": "#.#/#.#/.#./#.#/#.#", "Y": "#.#/#.#/.#./.#./.#.",
    "Z": "###/..#/.#./#../###", "0": "###/#.#/#.#/#.#/###", "1": ".#/##/.#/.#/.#",
    "2": "###/..#/###/#../###", "3": "###/..#/.##/..#/###", "4": "#.#/#.#/###/..#/..#",
    "5": "###/#../###/..#/###", "6": "###/#../###/#.#/###", "7": "###/..#/..#/.#./.#.",
    "8": "###/#.#/###/#.#/###", "9": "###/#.#/###/..#/###", "-": ".../.../###/.../...",
    "!": "#/#/#/./#", " ": ".../.../.../.../...", ".": "./././././#"}.items()}

HELMET = """
......HHHHHHH.....
....HHHHHHHHHHH...
...HHHHHSSHHHHHH..
..HHHHHHSSHHHHHHH.
..HHHHHHSSHHHHHHH.
.HHHHHHHSSHHHHHHH.
.HHHHHHHHHHH......
.HHHHKKHHHH..MMMM.
.HHHHKKHHHHMMM..M.
.HHHHHHHHHH..MMMM.
..HHHHHHHHMMMM..M.
..HHHHHHHH...M..M.
...HHHHHHH...MMMM.
....HHHHH.........
""".strip().splitlines()
TROPHY = """
.....LLLL...
...LLLLLLL..
..LLWWLLLLL.
..LWLLLLLLL.
..LLLLLLLGG.
...LLLLLGG..
.....LGG....
.....LG.....
.....LLG....
....LLLG....
....LLLGG...
...LLLLGG...
...LLLLLGG..
..LLLLLLGG..
..LLLLLLLGG.
.GGGGGGGGGGG
""".strip().splitlines()
CROSS = "..RR../..RR../RRRRRR/RRRRRR/..RR../..RR..".split("/")
ARROWS = (".....Y.../.....YY../YYYYYYYY./.....YY../.....Y.../........./...C...../"
          "..CC...../.CCCCCCCC/..CC...../...C.....").split("/")


def mix(a, b, t):
    t = min(max(t, 0), 1)
    return tuple(round(x + (y - x) * t) for x, y in zip(a, b))


def light(color):
    return 0.3 * color[0] + 0.59 * color[1] + 0.11 * color[2]


def bright(color):
    """Lift a dark team colour until it reads as text on the dark background."""
    while light(color) < 125:
        color = mix(color, WHITE, 0.15)
    return color


def on(color):
    return INK if light(color) > 140 else WHITE


def ease(t):
    t = min(max(t, 0), 1)
    return t * t * (3 - 2 * t)


def span(t, a, b):
    return min(max((t - a) / (b - a), 0), 1)


class Canvas:
    def __init__(self):
        self.clear()

    def clear(self):
        self.cells = [[(" ", PAPER, INK)] * W for _ in range(H)]

    def text(self, x, y, string, fg=PAPER, bg=None):
        for i, char in enumerate(string):
            if 0 <= x + i < W and 0 <= y < H:
                self.cells[y][x + i] = (char, fg, bg or self.cells[y][x + i][2])

    def center(self, y, string, fg=PAPER, bg=None, x0=0, width=W):
        self.text(x0 + (width - len(string)) // 2, y, string, fg, bg)

    def rect(self, x, y, w, h, bg):
        for row in range(y, y + h):
            self.text(x, row, " " * w, PAPER, bg)

    def px(self, x, y, color):
        x, y = int(x), int(y)
        if not (0 <= x < W and 0 <= y < H * 2):
            return
        char, fg, bg = self.cells[y // 2][x]
        top, bottom = (fg, bg) if char == "▀" else (bg, bg)
        self.cells[y // 2][x] = (("▀", color, bottom) if y % 2 == 0
                                 else ("▀", top, color))

    def art(self, rows, x, y, palette, flip=False):
        for dy, row in enumerate(rows):
            for dx, key in enumerate(reversed(row) if flip else row):
                if key in palette:
                    self.px(x + dx, y + dy, palette[key])

    def helmet(self, team, x, y, flip=False):
        main, trim = TEAMS[team]
        rim = {"H": mix(main, WHITE, 0.5)}  # keeps it visible on its own colour
        for dx, dy in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            self.art(HELMET, x + dx, y + dy, rim, flip)
        self.art(HELMET, x, y, {"H": main, "S": trim, "K": mix(main, INK, 0.6),
                                "M": mix(trim, WHITE, 0.25)}, flip)

    def big(self, string, x, y, color, scale=1, shadow=None):
        """Pixel lettering. ``x`` None centres it."""
        if x is None:
            x = (W - big_width(string, scale)) // 2
        for char in string:
            glyph = FONT.get(char, FONT[" "])
            for dy, row in enumerate(glyph):
                for dx, dot in enumerate(row):
                    if dot != "#":
                        continue
                    for sx in range(scale):
                        for sy in range(scale):
                            px, py = x + dx * scale + sx, y + dy * scale + sy
                            if shadow:
                                self.px(px + 1, py + 1, shadow)
            for dy, row in enumerate(glyph):
                for dx, dot in enumerate(row):
                    if dot == "#":
                        for sx in range(scale):
                            for sy in range(scale):
                                self.px(x + dx * scale + sx, y + dy * scale + sy, color)
            x += (len(glyph[0]) + 1) * scale


def big_width(string, scale=1):
    return sum((len(FONT.get(c, FONT[" "])[0]) + 1) * scale for c in string) - scale


class Terminal:
    def __init__(self):
        import msvcrt
        self.keys = msvcrt
        os.system("")  # switches on ANSI codes in older Windows consoles
        sys.stdout.reconfigure(encoding="utf-8")
        self.shown, self.size = None, None
        sys.stdout.write("\x1b[?1049h\x1b[?25l")

    def close(self):
        sys.stdout.write("\x1b[0m\x1b[?25h\x1b[?1049l")
        sys.stdout.flush()

    def draw(self, cells):
        size = shutil.get_terminal_size()
        out = ["\x1b[?2026h"]
        if size != self.size:
            self.shown, self.size = None, size
            out.append("\x1b[0m\x1b[2J")
        if size.columns < W or size.lines < H:
            out.append(f"\x1b[H\x1b[0mMake this window at least {W}x{H} "
                       f"(now {size.columns}x{size.lines})\x1b[K")
            self.shown = None
        else:
            left, top = (size.columns - W) // 2 + 1, (size.lines - H) // 2 + 1
            colors = None
            for y, row in enumerate(cells):
                old, cursor = self.shown and self.shown[y], None
                for x, cell in enumerate(row):
                    if old and old[x] == cell:
                        continue
                    if cursor != x:
                        out.append(f"\x1b[{top + y};{left + x}H")
                    char, fg, bg = cell
                    if colors != (fg, bg):
                        out.append("\x1b[38;2;%d;%d;%d;48;2;%d;%d;%dm" % (*fg, *bg))
                        colors = (fg, bg)
                    out.append(char)
                    cursor = x + 1
            self.shown = [list(row) for row in cells]
        out.append("\x1b[?2026l")
        sys.stdout.write("".join(out))
        sys.stdout.flush()

    def read(self):
        found = []
        while self.keys.kbhit():
            key = self.keys.getwch()
            if key in "\x00\xe0":
                key = {"M": "RIGHT", "K": "LEFT", "H": "UP", "P": "DOWN"}.get(self.keys.getwch(), "")
            found.append(key)
        return found


# -- the league, simulated one season ahead of the show ------------------------

FIRST_SEASON = 2026  # the first with no real games


class League:
    """One league that keeps going: a season, its offseason, the next season.

    It starts from the real end of 2025 and plays the seasons before ``season``
    without showing them.
    """

    def __init__(self, seed, season=FIRST_SEASON):
        import pickle

        import numpy as np
        from src.sim.development import PlayerDevelopment
        from src.sim.engine import SeasonSimulator
        from src.sim.event_engine import EmpiricalEventEngine
        from src.sim.monte_carlo import build_snapshot
        self.state, predictor = pickle.loads(build_snapshot())
        self.sim = SeasonSimulator(
            self.state, np.random.default_rng(seed), predictor=predictor,
            events=EmpiricalEventEngine.from_file(),
            development=PlayerDevelopment.from_file(), track_player_stats=True)
        self.players = {p.player_id: p for p in self.state.free_agents + [
            p for t in self.state.teams.values() for p in t.roster]}
        create = self.state.new_player

        def new_player(*args, **kwargs):  # some are gone again within a day
            player = create(*args, **kwargs)
            self.players[player.player_id] = player
            return player
        self.state.new_player = new_player
        self.offseason()
        while self.state.season < season:
            self.play()
            self.offseason()
        self.play()

    def play(self):
        start = len(self.state.event_log)
        self.result = self.sim.simulate_season()
        self.games = games = {g.game_id: g for g in self.result.games}

        def when(event):
            if event.event_type == "GAME":
                return games[event.payload["game_id"]].calendar_week, event.day
            # injuries from a Mon/Tue game carry that game's (earlier) NFL week
            late = event.payload.get("in_game") and event.day in ("Mon", "Tue")
            return event.week + bool(late), event.day
        self.days = {key: list(items) for key, items
                     in groupby((e for e in self.state.event_log[start:]
                                 if e.event_type != "TOUCHDOWN"), when)}

    def offseason(self):
        start = len(self.state.event_log)
        self.sim.run_offseason()
        self.moves = self.state.event_log[start:]


FINISHES = {19: "Lost WC", 20: "Lost Div", 21: "Lost Conf", 22: "Lost SB"}


def season_table(league, played, injuries):
    """team -> season stats, using only the games in ``played``."""
    rows = {team: dict(team=team, w=0, l=0, t=0, pf=0, pa=0, home=[0, 0, 0],
                       away=[0, 0, 0], div=[0, 0, 0], close=[0, 0, 0], streak="",
                       hurt=injuries[team], finish="", games=[], est=Counter())
            for team in TEAMS}
    clubs = league.state.teams
    for game in played:
        same = (clubs[game.home_team].conference, clubs[game.home_team].division) == (
            clubs[game.away_team].conference, clubs[game.away_team].division)
        for team, rival, us, them, place in (
                (game.home_team, game.away_team, game.home_score, game.away_score, "home"),
                (game.away_team, game.home_team, game.away_score, game.home_score, "away")):
            row, result = rows[team], 0 if us > them else 1 if us < them else 2
            row["games"].append((game, rival, us, them, place, "WLT"[result]))
            if game.is_playoff:
                row["finish"] = ("CHAMPIONS" if game.week == 22 else "Still in"
                                 ) if result == 0 else FINISHES[game.week]
                continue
            row["wlt"[result]] += 1
            row["pf"] += us
            row["pa"] += them
            row[place][result] += 1
            if same:
                row["div"][result] += 1
            if abs(us - them) <= 8:
                row["close"][result] += 1
            letter, run = row["streak"][:1], row["streak"][1:]
            row["streak"] = "WLT"[result] + str(int(run) + 1 if letter == "WLT"[result] else 1)
            row["est"].update(league.sim._game_stats(us, them))
    bracket = {t for g in league.games.values() if g.is_playoff
               for t in (g.home_team, g.away_team)}
    started = any(g.is_playoff for g in played)
    for team, row in rows.items():
        count = row["n"] = max(row["w"] + row["l"] + row["t"], 1)
        row["pct"] = (row["w"] + row["t"] / 2) / count
        row["ppg"], row["papg"] = row["pf"] / count, row["pa"] / count
        row["diff"] = row["pf"] - row["pa"]
        row["est"] = {name: value / count for name, value in row["est"].items()}
        if started and not row["finish"]:
            row["finish"] = "Bye" if team in bracket else "Missed"
    for team, row in rows.items():
        mine = clubs[team].conference, clubs[team].division
        rivals = [x for x in rows.values()
                  if (clubs[x["team"]].conference, clubs[x["team"]].division) == mine]
        row["place"] = 1 + sum((x["pct"], x["diff"]) > (row["pct"], row["diff"])
                               for x in rivals)
    return rows


def record(wins, losses, ties):
    return f"{wins}-{losses}" + f"-{ties}" * bool(ties)


def ordinal(n):
    return f"{n}" + ("th" if 10 < n % 100 < 14 else
                     {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th"))


def scoring_plays(game):
    """[(time, side, points, play)] in order, from the game's box score."""
    return [(p["t"], p["side"], p["points"], p) for p in game.box["scoring"]]


def names_in(game):
    """player_id -> 'J. Chase' for everyone in the box score."""
    return {i: initial(made_up(line["name"], i)) for side in ("home", "away")
            for i, line in game.box[side]["players"].items()}


def clock(t):
    if t >= 1:
        return "FINAL"
    left = int((1 - t * 4 % 1) * 900)
    return f"Q{int(t * 4) + 1} {left // 60:>2}:{left % 60:02}"


SURNAMES = """Walker Hayes Brooks Dawson Mercer Pruitt Sutton Ellis Vance Boone Tatum
Rhodes Lowry Hobbs Maddox Kemp Barrow Fields Grady Holt Nash Pierce Quarles Ridley Sharpe
Tillman Upshaw Whitlock Yancey Zeigler Crosby Delgado Easley Fontaine Gaines Hollis Irvin
Jessup Kirkland Langford Moody Nesbitt Okafor Peoples Rollins Stokes Toomer Varner""".split()


def made_up(name, key):
    """Generated people only have an id, so give each a made-up name."""
    if "SIM-" not in name:
        return name
    rng = random.Random(key)
    return f"{rng.choice('ABCDEFGIJKLMNRSTVWZ')}. {rng.choice(SURNAMES)}"


def initial(name):
    first, _, last = name.partition(" ")
    return f"{first[0]}. {last}" if last else first


def full(player):
    return made_up(player.name, player.player_id)


def short(player):
    return initial(full(player))


def stat_line(line, width):
    """What a player did, leaving out the parts that do not fit."""
    parts = []
    if line["attempts"]:
        parts.append(f"{line['completions']}/{line['attempts']}, {line['pass_yards']:,} yds, "
                     f"{line['pass_td']} TD, {line['interceptions']} INT")
    for count, yards, scores, word in (("carries", "rush_yards", "rush_td", "car"),
                                       ("receptions", "rec_yards", "rec_td", "rec")):
        if line[count] and not (parts and line[scores] == 0 and line["attempts"]):
            parts.append(f"{line[count]} {word}, {line[yards]:,} yds, {line[scores]} TD")
    while len("; ".join(parts)) > width:
        parts.pop()
    return "; ".join(parts)


# -- the show -----------------------------------------------------------------

class Skip(Exception):
    """Leave the current scene."""


class Quit(Exception):
    pass


class Show:
    BUSY = {"Mon": ["Checking the MRI", "Reviewing the tape", "Icing knees"],
            "Tue": ["Working the phones", "Reading the waiver wire", "Taping ankles"],
            "Wed": ["Installing the game plan", "Running routes", "Losing the playbook"],
            "Thu": ["Hitting the sled", "Practising the fake punt", "Drawing up a flea flicker"],
            "Fri": ["Walking through the red zone", "Arguing with the kicker", "Packing pads"],
            "Sat": ["Boarding the team bus", "Skipping curfew", "Checking the wind"],
            "Sun": ["Painting the lines", "Flipping the coin", "Icing the kicker"]}

    def __init__(self, terminal, seed, season=FIRST_SEASON):
        self.term, self.seed, self.first_season = terminal, seed, season
        self.c = Canvas()
        self.team, self.speed, self.paused = "PHI", 1, False
        self.typed, self.note, self.note_until = "", "", 0
        self.busy, self.ticks, self.jump = "Warming up", 0, 0
        self.on_key, self.hints, self.skippable = None, "", False
        self.week, self.fast, self.past = 0, 0, []
        self.played, self.last_games = [], []  # last_games: the season before
        self.now = time.monotonic

    # frames, keys and the shell around every scene

    def frames(self, seconds, skippable=True):
        """Yield 0..1 once per frame; the caller draws, then we present it."""
        elapsed, last = 0.0, self.now()
        while elapsed < seconds:
            self.c.clear()
            yield elapsed / seconds
            self.shell()
            self.term.draw(self.c.cells)
            self.wait(max(0, last + 1 / FPS - self.now()))
            now = self.now()
            elapsed += 0 if self.paused else min(now - last, 0.2) * self.speed / 2
            last = now
            self.ticks += not self.paused
            for key in self.term.read():
                self.press(key, skippable)

    @staticmethod
    def wait(seconds):
        time.sleep(seconds)

    def shell(self):
        c, accent = self.c, bright(TEAMS[self.team][0])
        for y in range(STAGE, H):
            c.rect(0, y, W, 1, INK)
        if self.now() < self.note_until:
            c.text(1, 20, self.note, GOLD)
        elif self.paused:
            c.text(1, 20, "▌▌ Paused. Space to go on", GOLD)
        else:
            c.text(1, 20, "░▒▓█▓▒"[self.ticks // 3 % 6], accent)
            c.text(3, 20, self.busy + "." * (1 + self.ticks // 8 % 3), accent)
        c.text(W - 14, 20, f"{self.team}  {self.speed}x speed".rjust(13), DIM)
        c.text(0, 21, "─" * W, FAINT)
        c.text(1, 22, ">", PAPER)
        if self.typed:
            c.text(3, 22, self.typed + "█", PAPER)
        else:
            c.text(3, 22, "type / for a command, like /team KC or /speed 4"
                   ", or /sim 5" if self.week else "you can change teams later with /team",
                   mix(DIM, INK, 0.3))
        c.text(1, 23, self.hints or "space pause  → skip  n wk  p playoffs  s teams  l stars"
                                    "  b box  t team  q quit", DIM)

    def say(self, note):
        self.note, self.note_until = note, self.now() + 3

    def press(self, key, skippable):
        self.skippable = skippable
        if key == "\x03":
            raise Quit
        if not self.typed and self.on_key and self.on_key(key):
            return
        if self.typed:
            if key == "\r":
                line, self.typed = self.typed, ""
                self.command(line.lower().split())
            elif key == "\x1b":
                self.typed = ""
            elif key == "\b":
                self.typed = self.typed[:-1]
            elif key.isprintable() and len(key) == 1 and len(self.typed) < 60:
                self.typed += key
        elif key == "/":
            self.typed = "/"
        elif key == " ":
            self.paused = not self.paused
        elif key in ("+", "="):
            self.speed = min(self.speed * 2, 32)
        elif key in ("-", "_"):
            self.speed = max(self.speed // 2, 1)
        elif key == "q":
            raise Quit
        elif key in ("s", "t", "l", "b") and not self.week:
            self.say("The season has not started yet")
        elif key == "s":
            self.league_screen()
        elif key == "t":
            self.team_screen(self.team)
        elif key == "l":
            self.leaders_screen()
        elif key == "b":
            self.box_screen()
        elif skippable and key in ("RIGHT", "n", "p"):
            self.paused = False
            if key != "RIGHT":
                self.jump = self.week + 1 if key == "n" else self.last_regular + 1
            raise Skip

    def command(self, words):
        name, value = words[0], words[1] if len(words) > 1 else ""
        if name == "/team" and value.upper() in TEAMS:
            self.team = value.upper()
            self.say(f"Now following {self.team}")
        elif name == "/speed" and value.rstrip("x").isdigit():
            self.speed = min(max(int(value.rstrip("x")), 1), 32)
        elif name == "/pause":
            self.paused = not self.paused
        elif name == "/quit":
            raise Quit
        elif name == "/stats" and self.week:
            self.league_screen()
        elif name == "/leaders" and self.week:
            self.leaders_screen()
        elif name == "/box" and self.week:
            self.box_screen()
        elif name == "/sim" and value.isdigit() and self.week:
            self.fast = min(max(int(value), 1), 50)
            self.jump = 10 ** 6
            if self.skippable:
                raise Skip
        elif name == "/skip" and self.skippable and value in ("", "week", "playoffs"):
            self.press({"": "RIGHT", "week": "n", "playoffs": "p"}[value], True)
        else:
            self.say("Try /team KC  /speed 4  /sim 5  /stats  /leaders  /box  /skip week  /quit")

    def scene(self, draw, *args):
        if self.jump > self.week:
            return
        try:
            draw(*args)
        except Skip:
            pass

    # running the whole thing

    def run(self):
        def first():
            self.league = League(self.seed, self.first_season)
        job = self.start(first)
        self.intro()
        self.wait_for(job, "Simulating the season")
        while True:
            self.season()
            self.wait_for(self.start(self.league.offseason), "Cleaning out lockers")
            self.jump = 0
            if not self.fast:
                self.scene(self.offseason, self.league.moves)
            self.wait_for(self.start(self.league.play), "Simulating the season")

    @staticmethod
    def start(work):
        """Run ``work`` in the background so the screen keeps moving."""
        failed = []

        def guarded():
            try:
                work()
            except Exception as error:  # raised again by wait_for
                failed.append(error)
        worker = threading.Thread(target=guarded, daemon=True)
        worker.start()
        return worker, failed

    def wait_for(self, job, busy):
        worker, failed = job
        self.busy = busy
        while worker.is_alive():
            for _ in self.frames(0.1, False):
                self.c.helmet(self.team, 31, 14)
                if self.fast:
                    self.c.center(15, f"{self.fast} season{'s' * (self.fast > 1)} to go", GOLD)
        if failed:
            raise failed[0]

    def intro(self):
        codes, typed = sorted(TEAMS), []
        chosen = []

        def key_pressed(key):
            if key in ("LEFT", "RIGHT"):
                step = 1 if key == "RIGHT" else -1
                self.team = codes[(codes.index(self.team) + step) % len(codes)]
                typed.clear()
            elif key == "\r":
                chosen.append(True)
            elif len(key) == 1 and key.isalpha():
                typed.append(key.upper())
                word = "".join(typed)
                match = [t for t in codes if t.startswith(word)]
                if not match:
                    typed[:] = [key.upper()]
                    match = [t for t in codes if t.startswith(key.upper())]
                if match:
                    self.team = match[0]
            else:
                return False
            return True
        self.on_key, self.busy = key_pressed, "Pick your team"
        self.hints = "Enter start   Ctrl+C quit"
        while not chosen:
            for _ in self.frames(0.2, False):
                c, (main, trim) = self.c, TEAMS[self.team]
                accent = bright(main)
                c.text(1, 0, "╭─ Sim Bowl " + "─" * 65 + "╮", accent)
                for y in range(1, 19):
                    c.text(1, y, "│", accent)
                    c.text(78, y, "│", accent)
                c.text(1, 19, "╰" + "─" * 76 + "╯", accent)
                c.big("SIM BOWL", None, 4, PAPER, 2, main)
                bob = round(math.sin(self.ticks / 6))
                c.helmet(self.team, 12, 19 + bob)
                c.big(self.team, 37, 20, accent, 2)
                c.text(37, 16, "<  arrow keys, or type a code  >", DIM)
                c.text(37, 17, f"Enter to kick off {self.first_season}", GOLD)
        self.on_key, self.hints = None, ""

    def season(self):
        self.games, self.days = self.league.games, self.league.days
        self.players, self.result = self.league.players, self.league.result
        self.year, self.played, self.hurt = self.result.season, [], Counter()
        self.jump = 10 ** 6 if self.fast else 0
        self.record = {t: [0, 0, 0, 0] for t in TEAMS}  # W L T, point difference
        self.out, self.wire, self.moved = {}, [], {}
        self.last_regular = max(g.calendar_week for g in self.games.values()
                                if not g.is_playoff)
        weeks = sorted({w for w, _ in self.days})
        for week in weeks:
            self.week, self.wire, self.moved = week, [], {}
            if week == self.last_regular + 1:
                self.jump = 10 ** 6 if self.fast else 0
                self.scene(self.playoff_card)
            for day in DAYS:
                self.play_day(week, day, self.days.get((week, day), []))
        self.past.append((self.year, season_table(self.league, self.played, self.hurt)))
        # This season now lives in self.past.
        self.last_games, self.played = self.played, None
        self.fast = max(self.fast - 1, 0)
        if not self.fast:
            self.champion_card()
        if not self.fast:  # /sim may have been typed on the champion's screen
            self.jump = 0
            self.scene(self.awards)

    def play_day(self, week, day, events):
        self.day, self.busy = day, random.choice(self.BUSY[day])
        games = [self.games[e.payload["game_id"]] for e in events
                 if e.event_type == "GAME"]
        after = [e for e in events if e.payload.get("in_game")]
        before = [e for e in events if e.event_type != "GAME" and e not in after]
        self.report(before)
        self.moment(before)
        if games:
            final = any(g.context.get("is_super_bowl") for g in games)
            mine = [g for g in games if final or self.team in (g.home_team, g.away_team)]
            others = [g for g in games if g not in mine]
            if len(others) > 2 or (others and others[0].is_playoff):
                self.scene(self.red_zone, others, mine)
            for game in mine:
                self.scene(self.field, game)
                self.scene(self.box_card, game)
            self.apply([e for e in events if e.event_type == "GAME"])
            lines = [e for e in events if e.event_type == "GAME"] if len(games) < 4 else []
            self.busy = random.choice(self.BUSY[day])
            self.report(lines + after)
            self.moment(after)

    def report(self, events):
        fresh = self.headlines(events)
        self.apply([e for e in events if e.event_type != "GAME"])
        old, self.wire = self.wire, (self.wire + fresh)[-14:]
        self.scene(self.war_room, old, fresh)

    def apply(self, events):
        for e in events:
            data = e.payload
            if e.event_type == "GAME":
                self.played.append(self.games[data["game_id"]])
            if e.event_type == "GAME" and not data["is_playoff"]:
                margin = data["home_score"] - data["away_score"]
                for team, diff in ((data["home_team"], margin), (data["away_team"], -margin)):
                    self.record[team][0 if diff > 0 else 1 if diff < 0 else 2] += 1
                    self.record[team][3] += diff
                    self.moved[team] = 1 if diff > 0 else -1
            elif e.event_type == "INJURY" and data["weeks"]:
                self.out[data["player_id"]] = (e.team, data["weeks"])
                self.hurt[e.team] += 1
            elif e.event_type in ("RECOVERY", "RETIREMENT") or data.get("kind") == "release":
                self.out.pop(data["player_id"], None)

    def worth(self, event):
        """How much an event deserves the viewer's attention."""
        data = event.payload
        player = self.players.get(data.get("player_id"))
        impact = player.impact_rating if player else 0
        mine = self.team == event.team or self.team in data.get("teams", ())
        kind = event.event_type
        if kind in ("GAME", "TRADE"):
            return 9 + mine
        if kind == "RETIREMENT":
            return 5 + mine + impact
        if data.get("kind") == "release":
            return 0
        if kind == "SIGNING":
            return 2 if mine else 0
        if kind == "RECOVERY":
            return 2 + impact if mine and data["player_id"] in self.out else 0
        serious = data["weeks"] >= 1 and impact >= 0.75
        return (3 + impact if mine else (2 + impact if serious else 0)
                ) + (player.group == "QB" and serious)

    # scenes

    def headlines(self, events):
        ranked = sorted((e for e in events if self.worth(e) > 1), key=self.worth)[-5:]
        picks = [e for e in events if e in ranked]
        extra = len(events) - len(picks)
        fresh = [self.headline(e) for e in picks]
        if extra and fresh:
            fresh.append((None, "", f"+ {extra} smaller item{'s' * (extra > 1)} elsewhere", DIM))
        return fresh

    def war_room(self, old, fresh):
        for t in self.frames(0.35 + 0.55 * len(fresh)):
            self.draw_war_room(old, fresh, t)

    def headline(self, event):
        data, team = event.payload, event.team
        player = self.players.get(data.get("player_id"))
        who = f"{short(player)} ({player.group})" if player else ""
        kind = event.event_type
        if kind == "GAME":
            text = (f"{data['away_team']} {data['away_score']} at "
                    f"{data['home_team']} {data['home_score']}")
            winner = (data["home_team"] if data["home_score"] > data["away_score"]
                      else data["away_team"])
            return winner, "FINAL", text, GOLD
        if kind == "TRADE":
            a, b = data["teams"]
            gives, gets = (short(self.players[p]) for p in data["player_ids"])
            return a, "TRADE", f"{gives} to {b} for {gets}", BLUE
        if kind == "RETIREMENT":
            return team, "RETIRES", f"{who}, age {data['age']}", PAPER
        if kind == "SIGNING":
            return team, "SIGNED", who, BLUE
        if kind == "RECOVERY":
            return team, "BACK", who, GREEN
        weeks = data["weeks"]
        length = ("questionable" if not weeks else "out for season" if weeks >= 18
                  else f"out {weeks} wk{'s' * (weeks > 1)}")
        return team, "INJURY", f"{who} {length}", RED

    def draw_war_room(self, old, fresh, t):
        c, week = self.c, self.week
        c.rect(0, 0, W, 1, FAINT)
        title = ROUNDS.get(week - self.last_regular + 18, f"WEEK {week}") if (
            week > self.last_regular) else f"WEEK {week}"
        c.text(1, 0, f"{self.year}  {title}", GOLD)
        for i, day in enumerate(DAYS):
            here = day == self.day
            c.text(41 + i * 5, 0, f" {day} ", INK if here else DIM, GOLD if here else None)

        c.text(1, 2, "LEAGUE WIRE", DIM)
        shown = fresh[:int(t * (len(fresh) + 0.6)) + 1] if fresh else []
        rows = (old + shown)[-15:]
        for y, line in enumerate(rows):
            team, tag, text, color = line
            newest = shown and line is shown[-1]
            if team:
                c.rect(1, 3 + y, 5, 1, TEAMS[team][0])
                c.text(2, 3 + y, team, on(TEAMS[team][0]))
            c.text(7, 3 + y, tag, color)
            mine = team == self.team
            c.text(15, 3 + y, text[:34], DIM if not team else
                   WHITE if mine or newest else mix(PAPER, INK, 0.2))
        if not rows:
            c.text(1, 3, "Quiet so far.", FAINT)

        me = self.league.state.teams[self.team]
        c.text(51, 2, f"{me.conference} {me.division}".upper(), DIM)
        c.text(66, 2, "W  L  T  +/-", DIM)
        rivals = sorted((x.team for x in self.league.state.teams.values()
                         if (x.conference, x.division) == (me.conference, me.division)),
                        key=lambda x: (-(self.record[x][0] + self.record[x][2] / 2),
                                       self.record[x][1], -self.record[x][3]))
        for y, team in enumerate(rivals):
            wins, losses, ties, diff = self.record[team]
            c.rect(51, 3 + y, 5, 1, TEAMS[team][0])
            c.text(52, 3 + y, team, on(TEAMS[team][0]))
            move = self.moved.get(team)
            if move:
                c.text(57, 3 + y, "▲" if move > 0 else "▼", GREEN if move > 0 else RED)
            c.text(65, 3 + y, f"{wins:>2} {losses:>2} {ties:>2} {diff:>+4}",
                   WHITE if team == self.team else DIM)

        hurt = sorted((self.players[p] for p, (team, _) in self.out.items()
                       if team == self.team), key=lambda p: -p.impact_rating)
        c.text(51, 8, f"{self.team} TRAINING ROOM", DIM)
        c.text(74, 8, f"{len(hurt):>3}", RED if hurt else DIM)
        for y, player in enumerate(hurt[:4]):
            c.text(51, 9 + y, f"{player.group:<3}", RED)
            c.text(55, 9 + y, short(player)[:22])
        if not hurt:
            c.text(51, 9, "Everyone is healthy", GREEN)

        ahead = [g for g in self.games.values()
                 if self.team in (g.home_team, g.away_team)
                 and (g.calendar_week, DAYS.index(g.day)) > (week, DAYS.index(self.day))
                 and (not g.is_playoff or g.calendar_week == week)]
        c.text(51, 14, "NEXT GAME", DIM)
        if ahead:
            game = min(ahead, key=lambda g: (g.calendar_week, DAYS.index(g.day)))
            home = game.home_team == self.team
            rival = game.away_team if home else game.home_team
            c.helmet(rival, 60, 27, home)
            c.text(51, 15, "vs" if home else "at", DIM)
            c.text(54, 15, rival, bright(TEAMS[rival][0]))
            c.text(51, 16, f"Wk {game.week}", DIM)
            c.text(51, 17, game.day, DIM)
        else:
            c.text(51, 15, "None scheduled", DIM)

    def red_zone(self, games, mine):
        self.busy = "Watching every game at once"
        rng = random.Random(games[0].game_id)
        feeds = [(g, scoring_plays(g), rng.uniform(0, 0.18)) for g in games]
        few = len(games) <= 4
        for t in self.frames(6 if few else 8.5):
            c = self.c
            c.rect(0, 0, W, 1, RED)
            c.text(1, 0, "REDZONE", WHITE)
            c.text(10, 0, f"{games[0].day}, {len(games)} games live", WHITE)
            if mine and not few:
                c.text(79 - 27, 0, f"{self.team} kick off after this", WHITE)
            for i, (game, plays, late) in enumerate(feeds):
                # all games finish by t=0.88, then the finals hold
                progress = span(t, late * 0.6, 0.7 + late)
                done = [p for p in plays if p[0] <= progress]
                score = {side: sum(p[2] for p in done if p[1] == side)
                         for side in ("home", "away")}
                heat = 1 - span(progress - done[-1][0], 0, 0.09) if done else 0
                if few:
                    self.big_tile(game, score, done, progress, heat, i, len(games))
                else:
                    self.small_tile(game, score, done, progress, heat, i)

    def small_tile(self, game, score, done, progress, heat, i):
        c, x, y = self.c, 1 + i % 4 * 20, 2 + i // 4 * 4 + (i // 4 == 0) * 0
        lead = abs(score["home"] - score["away"])
        tight = 0.8 < progress < 1 and lead <= 8
        for row, side in enumerate(("away", "home")):
            team = getattr(game, side + "_team")
            color = TEAMS[team][0]
            hot = heat if done and done[-1][1] == side else 0
            c.rect(x, y + row, 18, 1, mix(mix(INK, WHITE, 0.07), color, hot))
            c.rect(x, y + row, 5, 1, color)
            c.text(x + 1, y + row, team, on(color))
            won = progress >= 1 and score[side] == max(score.values())
            c.text(x + 6, y + row, f"{score[side]:>2}", GOLD if won else PAPER)
            if hot > 0.1:
                play = done[-1][3]
                last = names_in(game).get(play["scorer"], "").partition(" ")[2]
                c.text(x + 9, y + row, {3: "FG", 2: "SAFETY"}.get(
                    done[-1][2], f"TD {last}")[:9], on(color) if hot > 0.5 else PAPER)
        c.text(x, y + 2, clock(progress), DIM if progress >= 1 else GOLD if tight else PAPER)
        if tight:
            c.text(x + 9, y + 2, "ONE SCORE", GOLD)

    def big_tile(self, game, score, done, progress, heat, i, count):
        c = self.c
        x = 21 if count == 1 else 1 + i % 2 * 40
        y = 2 + i // 2 * 9 + (4 if count <= 2 else 0)
        c.rect(x, y, 38, 8, mix(INK, WHITE, 0.05))
        for side, left in (("away", x + 1), ("home", x + 19)):
            team = getattr(game, side + "_team")
            hot = heat if done and done[-1][1] == side else 0
            c.rect(x + 19 * (side == "home"), y, 19, 7,
                   mix(mix(INK, WHITE, 0.05), TEAMS[team][0], hot * 0.6))
            c.helmet(team, left, y * 2 - (hot > 0.5), side == "home")
        for side, left in (("away", x + 4), ("home", x + 26)):
            c.text(left - 2, y + 7, getattr(game, side + "_team"), PAPER)
        points = f"{score['away']}-{score['home']}"
        c.rect(x + 11, y + 3, 16, 3, INK)
        c.big(points, x + 19 - big_width(points) // 2, y * 2 + 6, WHITE)
        c.center(y + 7, clock(progress), GOLD, None, x, 38)
        if heat > 0.1 and done[-1][2] >= 6:
            c.center(y, "TD " + names_in(game)[done[-1][3]["scorer"]], WHITE, None, x, 38)

    # the field: 100 yards across 66 pixels, with a 7 pixel end zone each side

    def field(self, game):
        self.busy = random.choice(["Reading the blitz", "Going for it", "Milking the clock"])
        plays = scoring_plays(game)
        rng = random.Random(game.game_id)
        pace = min(0.9, 4 / max(len(plays), 1))
        score, at = {"home": 0, "away": 0}, 0.0
        big = game.context.get("is_super_bowl")
        for t in self.frames(2.2 if not big else 3.5):
            self.kickoff(game, t)
        other = {"home": "away", "away": "home"}
        opener = receiving = rng.choice(("home", "away"))
        names = names_in(game)
        for when, side, points, play in plays:
            style = play["how"]
            offense = side if style != "safety" else other[side]
            if at < 0.5 <= when:
                receiving = other[opener]  # the second half kickoff
            punt = offense != receiving  # the other team had the ball and stalled
            team, rival = getattr(game, offense + "_team"), getattr(game, other[offense] + "_team")
            cast, lane = self.cast(game, offense), rng.choice((1, -1))
            hero, passer = names.get(play["scorer"], ""), names.get(play["passer"], "")

            touchback = not punt and style != "safety" and rng.random() < 0.2
            start = (4 if style == "safety" else 35 if touchback
                     else rng.randint(44, 58) if rng.random() < 0.15  # a big return
                     else round(rng.triangular(11, 50, 29)))
            # A field goal is 17 yards longer than the distance to the goal line.
            los = (4 if style == "safety" else min(117 - play["yards"], 99)
                   if style == "kick" else 100 - play["yards"])
            if start > los:
                start, touchback = los, False
            steps = [] if style == "safety" else self.advance(rng, start, los)
            phases = 1 + len(steps)

            def spot(yard):
                return ("midfield" if yard == 50 else f"the {team} {yard}" if yard < 50
                        else f"the {rival} {100 - yard}")
            for t in self.frames(1.6 * pace):
                self.draw_field(game, score, at + (when - at) * t / phases * 0.95)
                self.draw_return(game, offense, start, punt, touchback, lane, t)
                self.caption(
                    (f"{rival} have to punt" if punt else f"{rival} kick it off") if t < 0.42
                    else f"Touchback. {team} start at their own 35" if touchback
                    else f"{cast['WR']} brings it back" if t < 0.85
                    else f"{team} start at {spot(start)}", rival if t < 0.42 else team)
            for i, (frm, gain, how) in enumerate(steps, 1):
                who = cast["RB"] if how == "run" else cast["WR"]
                verb = "runs for" if how == "run" else "catches it for"
                way = rng.choice((1, -1))
                for t in self.frames(1.15 * pace):
                    self.draw_field(game, score, at + (when - at) * (i + t) / phases * 0.95)
                    self.draw_play(game, offense, how, frm, gain, way, t)
                    self.caption(f"{who} {verb} {gain}, to {spot(frm + gain)}" if t > 0.75
                                 else f"{who} takes the handoff" if how == "run"
                                 else f"{cast['QB']} looks for {who}", team)

            line = {"kick": f"{cast['K']} lines up from {100 - los + 17} yards",
                    "pass": f"{passer} drops back, looking for {hero}",
                    "run": f"{hero} takes it himself" if hero == cast["QB"]
                           else f"Handoff to {hero}",
                    "safety": f"{cast['QB']} is trapped in the end zone"}[style]
            for t in self.frames(2.1 * pace):
                self.draw_field(game, score, when)
                self.draw_play(game, offense, style, los, 100 - los, lane, t)
                self.caption(line, team)
            score[side], at = score[side] + points, when
            receiving = other[side] if style != "safety" else side  # free kick
            word = {"kick": "FIELD GOAL!", "safety": "SAFETY!"}.get(style, "TOUCHDOWN!")
            detail = {"kick": f"{cast['K']}, {100 - los + 17} yards",
                      "pass": f"{passer} to {hero}, {100 - los} yards",
                      "run": f"{hero}, {100 - los} yard run",
                      "safety": "Two points for the defense"}[style]
            if points >= 6:
                detail += {8: ", two-point try is good", 7: "", 6: ", no extra point"}[points]
            team = getattr(game, side + "_team")
            for t in self.frames(1.15 * pace):
                self.draw_field(game, score, when, cheer=side)
                self.banner(word, team, t)
                self.caption(detail, team)
        winner = ("home" if score["home"] > score["away"] else
                  "away" if score["away"] > score["home"] else None)
        for t in self.frames(2.4):
            self.draw_field(game, score, 1, cheer=winner)
            points = f"{game.away_team} {score['away']}  {game.home_team} {score['home']}"
            self.banner(points, getattr(game, (winner or "home") + "_team"), t)
            text = (f"{getattr(game, winner + '_team')} win" if winner else "It ends in a tie")
            self.caption(f"Final. {text}", getattr(game, (winner or "home") + "_team"))

    @staticmethod
    def advance(rng, start, los):
        """Split the drive from ``start`` to ``los`` into one to three plays."""
        count = min(max(round((los - start) / 16), 1), 3)
        shares = [rng.uniform(0.6, 1.4) for _ in range(count)]
        marks = [start + round((los - start) * sum(shares[:i]) / sum(shares))
                 for i in range(count + 1)]
        return [(a, b - a, "pass" if b - a > 12 or rng.random() < 0.4 else "run")
                for a, b in zip(marks, marks[1:]) if b > a]

    @staticmethod
    def cast(game, side):
        """Who did most at each spot that day, for the plays between scores."""
        lines, names = game.box[side]["players"], names_in(game)
        return {spot: names[max(lines, key=lambda i: lines[i][stat])] for spot, stat in (
            ("QB", "attempts"), ("RB", "carries"), ("WR", "targets"), ("K", "fg_att"))}

    def kickoff(self, game, t):
        c, slide = self.c, ease(span(t, 0, 0.3))
        for side, x, w in (("away", 0, 40), ("home", 40, 40)):
            team = getattr(game, side + "_team")
            main, trim = TEAMS[team]
            shift = round((1 - slide) * 42) * (-1 if side == "away" else 1)
            for y in range(STAGE):
                c.rect(max(x + shift, 0), y, w, 1, mix(main, INK, 0.25 + y / 45))
            c.helmet(team, x + 11 + shift, 8, side == "home")
            if slide > 0.95:
                c.big(team, x + 20 - big_width(team, 2) // 2, 25, on(main), 2)
                wins, losses, ties, _ = self.record[team]
                c.center(18, f"{wins}-{losses}" + f"-{ties}" * bool(ties), on(main), None, x, 40)
        if slide > 0.95:
            title = ROUNDS.get(game.week, f"WEEK {game.week}") if game.is_playoff else (
                f"WEEK {game.week}")
            label = f"  {title}, {game.day.upper()}  "
            c.center(1, label, INK, GOLD)
            c.rect(38, 7, 4, 2, INK)
            c.text(39, 7, "at" if not game.context.get("is_neutral") else "vs", GOLD)

    def draw_field(self, game, score, progress, cheer=None):
        c = self.c
        home, away = TEAMS[game.home_team], TEAMS[game.away_team]
        for side, x, team in (("away", 0, game.away_team), ("home", 50, game.home_team)):
            color = TEAMS[team][0]
            c.rect(x, 0, 30, 3, color)
            c.text(x + 2, 0, team, on(color))
            wins, losses, ties, _ = self.record[team]
            c.text(x + 2, 1, f"{wins}-{losses}" + f"-{ties}" * bool(ties), on(color))
            digits = str(score[side])
            c.big(digits, x + 28 - big_width(digits), 0, GOLD if cheer == side else on(color))
        c.center(1, clock(progress), GOLD)
        # crowd
        crowd = random.Random(5)
        for x in range(W):
            fan = crowd.choice((home[0], home[1], away[0], home[0], PAPER, DIM))
            hop = cheer and (x + self.ticks // 3) % 3 == 0
            c.px(x, 6 if hop else 7, mix(fan, INK, 0.25))
        # turf
        for y in range(8, 36):
            for x in range(W):
                if x < 7 or x >= 73:
                    color = mix(home[0], INK, 0.12 if (x + y) % 4 else 0.0)
                else:
                    yard = (x - 7) / 6.6
                    color = TURF if int(yard) % 2 else TURF2
                c.px(x, y, color)
            for ten in range(11):
                c.px(7 + round(ten * 6.6) - (ten == 10), y, mix(TURF, WHITE, 0.55))
        for x in range(7, 73, 2):
            c.px(x, 16, mix(TURF, WHITE, 0.3))
            c.px(x, 27, mix(TURF, WHITE, 0.3))
        for x in (1, 78):
            for y in range(17, 27):
                c.px(x, y, GOLD if y in (17, 26) else mix(GOLD, INK, 0.35))

    def runner(self, x, y, team, facing, moving, white):
        """A 3x4 pixel player. The road team wears white jerseys."""
        main, trim = TEAMS[team]
        jersey, x, y = (WHITE if white else main), round(x), round(y) + 2
        helmet = main if light(main) > 45 else mix(main, WHITE, 0.2)
        for dx in (-1, 0, 1):
            self.c.px(x + dx, y + 4, mix(TURF, INK, 0.45))
        self.c.px(x - facing, y, helmet)
        self.c.px(x, y, helmet)
        self.c.px(x + facing, y, SKIN)
        for dx in (-1, 0, 1):
            self.c.px(x + dx, y + 1, jersey)
            self.c.px(x + dx, y + 2, jersey if dx else trim)
        stride = self.ticks // 2 % 2 if moving else 0
        self.c.px(x - 1 + stride, y + 3, mix(trim, WHITE, 0.4))
        self.c.px(x + 1, y + 3, mix(trim, WHITE, 0.4))

    def draw_play(self, game, side, style, los, gain, lane, t):
        """Seven a side, moving left to right for the home team."""
        way = 1 if side == "home" else -1
        attack = getattr(game, side + "_team")
        defend = game.away_team if side == "home" else game.home_team
        gone = span(t, 0.14, 1)  # time since the snap
        moving = 0 < gone < 1

        def at(yard):
            return (7 + yard * 0.66) if way > 0 else (72 - yard * 0.66)
        mid = 18  # the middle of the field, in pixels
        push = 2 * ease(gone)
        attackers = [(los - 3 + push, mid + dy) for dy in (-6, 0, 6)]
        defenders = [(los + 4 + push, mid + dy) for dy in (-6, 0, 6)]
        qb, back = [los - 9, mid], [los - 13, mid + 5 * lane]
        wide = [[los - 3, 7], [los - 3, 28]]
        corners = [[los + 6, 7], [los + 6, 28]]
        deep = [[los + 11, mid - 3 * lane], [los + 18, mid + 3 * lane]]
        goal = los + gain
        scores = goal >= 100
        ball, lift = [los, mid + 2], 0.0
        if style != "safety":
            for y in range(8, 36):
                self.c.px(at(los), y, mix(TURF, BLUE, 0.8))

        if style == "run":
            go = ease(gone)
            end = goal + 5 * scores
            back = [los - 13 + (end - los + 13) * go,
                    mid + 5 * lane + math.sin(go * 5) * 5 * lane]
            for man, lag, dy in ((deep[0], 4, 3), (deep[1], 7, -3), (corners[0], 9, 5)):
                close = ease(span(gone, 0.2, 0.95)) * (0.92 if scores else 1)
                man[0] += (back[0] - lag * scores + 2 - man[0]) * close
                man[1] += (back[1] + dy * scores - man[1]) * close
            ball = [back[0] + 1, back[1] + 2] if gone > 0.12 else [qb[0] + 1, qb[1] + 2]
        elif style == "pass":
            star = 0 if lane > 0 else 1
            catch = los + max(gain * 0.65, min(gain, 4))
            run = ease(span(gone, 0.05, 0.6))
            wide[star] = [los - 3 + (catch - los + 3) * run,
                          wide[star][1] + (4 if star == 0 else -4) * run]
            wide[1 - star][0] += min(gain, 14) * run
            qb[0] -= 5 * ease(span(gone, 0, 0.25))
            corners[star] = [los + 6 + (catch - los - 9) * run, corners[star][1]]
            corners[1 - star][0] += min(gain, 14) * run * 0.8
            if gone > 0.6:
                after = ease(span(gone, 0.6, 1))
                wide[star][0] = catch + (goal + 5 * scores - catch) * after
                deep[0] = [deep[0][0] + (wide[star][0] + (-4 if scores else 3) - deep[0][0]) * after,
                           deep[0][1] + (wide[star][1] + 3 - deep[0][1]) * after]
                corners[star][0] = catch - 3 + (goal - catch) * after
            flight = span(gone, 0.3, 0.6)
            if flight <= 0:
                ball = [qb[0] + 1, qb[1] + 1]
            elif flight < 1:
                target = [catch, wide[star][1]]
                ball = [qb[0] + (target[0] - qb[0]) * flight,
                        qb[1] + (target[1] - qb[1]) * flight + 1]
                lift = 9 * math.sin(math.pi * flight)
            else:
                ball = [wide[star][0] + 1, wide[star][1] + 2]
        elif style == "kick":
            qb, back = [los - 10, mid + 1], [los - 16 + 5 * ease(span(gone, 0.05, 0.25)), mid + 1]
            wide = [[los - 1.5, mid - 11], [los - 1.5, mid + 10]]
            corners = [[los + 4, mid - 11], [los + 4, mid + 10]]
            flight = span(gone, 0.28, 0.95)
            ball = [los - 9 + (109 - los + 9) * flight, mid + 3 - flight * 1.5]
            lift = 12 * math.sin(math.pi * flight * 0.9)
        else:  # safety: the rush gets home
            qb[0] = los - 9 - 3 * ease(span(gone, 0, 0.4))
            rush = ease(span(gone, 0.15, 0.8))
            for man in deep + corners[:1]:
                man[0] += (qb[0] + 2 - man[0]) * rush
                man[1] += (qb[1] + (man[1] - mid) * 0.3 - man[1]) * rush
            ball = [qb[0] + 1, qb[1] + 2]

        men = ([(x, y, attack, way) for x, y in attackers + [qb, back] + wide]
               + [(x, y, defend, -way) for x, y in defenders + corners + deep])
        self.draw_men(game, at, way, men, ball, lift, gone, moving)

    def draw_return(self, game, side, start, punt, touchback, lane, t):
        """The kick and the runback, in the receiving team's yards."""
        way = 1 if side == "home" else -1
        attack = getattr(game, side + "_team")
        defend = game.away_team if side == "home" else game.home_team

        def at(yard):
            return (7 + yard * 0.66) if way > 0 else (72 - yard * 0.66)
        catch = -4 if touchback else max(start - 12, 2) if punt else min(start - 2, 3)
        origin = min(catch + 48, 94) if punt else 65
        flight, run = span(t, 0.08, 0.4), ease(span(t, 0.42, 0.92))
        mid = 18
        man = [catch + (start - catch) * run * (not touchback),
               mid + math.sin(run * 6) * 6 * lane * (not touchback)]
        men = [(*man, attack, way)]
        for i, dy in enumerate((-9, -4, 1, 6, 10)):  # the wedge in front of him
            x = catch + 16 + i % 2 * 5
            men.append((x + (start + 5 + i % 2 * 3 - x) * run, mid + dy, attack, way))
        for i, dy in enumerate((-11, -7, -2, 3, 8, 11)):  # the coverage
            chase = ease(span(t, 0.1, 0.92))
            x, stop = origin - 1, start + (2 if i in (2, 3) else 7 + i % 3 * 3)
            men.append((x + (stop - x) * chase,
                        mid + dy + (man[1] - mid - dy) * chase * (0.8 if i in (2, 3) else 0.2),
                        defend, -way))
        men.append((origin + 5 - 4 * span(t, 0, 0.1), mid, defend, -way))  # the kicker
        ball = ([origin + (catch - origin) * flight, mid + 1] if flight < 1
                else [man[0] + 1, man[1] + 2])
        lift = 14 * math.sin(math.pi * flight) if flight < 1 else 0
        self.draw_men(game, at, way, men, ball, lift, t, 0.05 < t < 0.93)

    def draw_men(self, game, at, way, men, ball, lift, gone, moving):
        for x, y, team, facing in sorted(men, key=lambda m: m[1]):
            self.runner(at(x), min(max(y, 6), 29), team, facing, moving,
                        team == game.away_team)
        bx, by = at(ball[0]), ball[1] + 2
        if lift > 0.5:
            self.c.px(bx, by + 1, mix(TURF, INK, 0.5))
            if gone * 24 % 2:
                self.c.px(bx - way * 2, by - lift, mix(BALL, WHITE, 0.3))
        self.c.px(bx, by - lift, BALL)
        self.c.px(bx + way, by - lift, mix(BALL, WHITE, 0.15))

    def banner(self, words, team, t):
        c, main = self.c, TEAMS[team][0]
        scale = 1 if big_width(words, 2) > W - 4 else 2
        tall = 6 if scale == 2 else 4
        wide = round(W * ease(span(t, 0, 0.18)))
        top = 11 - tall // 2
        c.rect(0, top, wide, tall, main)
        for x in range(wide):
            c.px(x, top * 2, TEAMS[team][1])
            c.px(x, (top + tall) * 2 - 1, TEAMS[team][1])
        if wide == W:
            c.big(words, None, top * 2 + (tall * 2 - 5 * scale) // 2, on(main), scale,
                  mix(main, INK if on(main) == WHITE else WHITE, 0.5))

    def caption(self, words, team):
        for y in range(18, STAGE):
            self.c.rect(0, y, W, 1, INK)
        self.c.rect(1, 18, 5, 1, TEAMS[team][0])
        self.c.text(2, 18, team, on(TEAMS[team][0]))
        self.c.text(7, 18, words, PAPER)

    # big moment cards

    def moment(self, events):
        """At most one full-screen card a day, for news worth stopping for."""
        def rank(e):
            player = self.players.get(e.payload.get("player_id"))
            impact = player.impact_rating if player else 0
            mine = e.team == self.team
            if e.event_type == "TRADE":
                best = max(self.players[p].impact_rating for p in e.payload["player_ids"])
                return (5 if self.team in e.payload["teams"] else 3 + best if best >= 0.5
                        else 0)
            if e.event_type == "RETIREMENT":
                return 3 if impact >= 0.5 else 0
            if e.event_type == "INJURY" and e.payload["weeks"] >= 8 and impact >= 0.8:
                return 4 if player.group == "QB" else 2 if mine else 0
            return 0
        best = max(events, key=rank, default=None)
        if best and rank(best):
            self.scene(self.card, best)

    def backdrop(self, team, t):
        main = TEAMS[team][0]
        reach = ease(span(t, 0, 0.2)) * 130
        for y in range(STAGE * 2):
            for x in range(W):
                if x + y < reach:
                    band = (x + y + self.ticks // 2) // 8 % 2
                    self.c.px(x, y, mix(main, INK, 0.45 if band else 0.55))

    def card(self, event):
        data, team = event.payload, event.team
        player = self.players.get(data.get("player_id"))
        for t in self.frames(3.2):
            c = self.c
            self.backdrop(team, t)
            if t < 0.18:
                continue
            bob = round(math.sin(self.ticks / 6))
            if event.event_type == "TRADE":
                other = data["teams"][1]
                sent, back = (self.players[p] for p in data["player_ids"])
                c.big("TRADE!", None, 4, GOLD, 2, INK)
                c.helmet(team, 12, 18 + bob)
                c.helmet(other, 50, 18 - bob, True)
                c.art(ARROWS, 35, 21, {"Y": GOLD, "C": PAPER})
                c.center(17, f"{short(sent)} ({sent.group})", WHITE, None, 1, 40)
                c.center(17, f"{short(back)} ({back.group})", WHITE, None, 39, 40)
            else:
                hurt = event.event_type == "INJURY"
                words = "SEASON OVER" if hurt and data["weeks"] >= 18 else (
                    "INJURED" if hurt else "RETIRES")
                c.big(words, None, 4, RED if hurt else GOLD,
                      2 if big_width(words, 2) < 78 else 1, INK)
                c.helmet(team, 31, 17 + bob)
                if hurt:
                    c.art(CROSS, 46, 15, {"R": RED})
                c.center(17, f"{full(player)}, {team} {player.position}", WHITE)
                c.center(18, (f"out {data['weeks']} weeks" if hurt and data["weeks"] < 18
                              else "done for the year" if hurt
                              else f"walks away at {data['age']}"), PAPER)

    def playoff_card(self):
        self.busy = "Setting the bracket"
        teams = {t for g in self.games.values() if g.is_playoff
                 for t in (g.home_team, g.away_team)}
        inside = self.team in teams
        wins, losses, ties, _ = self.record[self.team]
        for t in self.frames(4):
            self.backdrop(self.team, t)
            if t > 0.18:
                c = self.c
                c.big("PLAYOFFS", None, 4, GOLD, 2, INK)
                c.helmet(self.team, 31, 17 + round(math.sin(self.ticks / 6)))
                c.center(17, f"{self.team} finish {wins}-{losses}" + f"-{ties}" * bool(ties),
                         WHITE)
                c.center(18, "and they are in" if inside else "and miss out. "
                         "The league plays on", GREEN if inside else PAPER)

    def champion_card(self):
        champ = self.result.champion
        final = next(g for g in self.games.values() if g.context.get("is_super_bowl"))
        self.busy = "Planning the parade"
        go = []
        main, trim = TEAMS[champ]
        flakes = [(random.random() * W, random.random() * 40, random.choice((main, trim, GOLD, PAPER)),
                   random.uniform(0.25, 0.7)) for _ in range(70)]

        def key_pressed(key):
            if key == "\r":
                go.append(True)
            return key == "\r"
        self.on_key, self.jump, first = key_pressed, 0, True
        self.hints = "/sim 5 plays five more seasons at once   /team KC follows someone else"
        while not (go or self.fast):
            for t in self.frames(4, False):
                c = self.c
                self.backdrop(champ, t if first else 1)
                for x, y, color, fall in flakes:
                    c.px(x + math.sin(self.ticks / 9 + y) * 2,
                         (y + self.ticks * fall) % 40, bright(color))
                c.big(f"{champ} WIN!", None, 2, GOLD, 2, INK)
                c.art(TROPHY, 34, 14, {"L": rgb("c9d1dc"), "G": rgb("7f8a9c"), "W": WHITE})
                c.helmet(champ, 10, 16)
                c.helmet(champ, 52, 16, True)
                c.center(16, f"{self.year} champions   {final.away_team} {final.away_score}"
                             f"  {final.home_team} {final.home_score}", WHITE)
                mine = self.past[-1][1][self.team]
                c.center(17, f"{self.team}: {record(mine['w'], mine['l'], mine['t'])}, "
                             f"{mine['finish']}, {mine['hurt']} injuries that cost games", PAPER)
                x = 5
                for key, words in (("Enter", f"{self.year + 1} season"), ("S", "Full stats"),
                                   ("T", f"{self.team} history"), ("Q", "Quit")):
                    c.text(x, 19, f" {key} ", INK, GOLD)
                    x += len(key) + 2
                    c.text(x, 19, f" {words} ", PAPER, FAINT)
                    x += len(words) + 5
                if go or self.fast:
                    break
            first = False
        self.on_key, self.hints = None, ""

    def offseason(self, moves):
        """What the followed team did between seasons."""
        self.busy = random.choice(["Working out in the garage", "Calling agents",
                                   "Watching the combine"])
        mine = [e for e in moves if e.team == self.team]
        ids = {kind: [e.payload["player_id"] for e in mine if kind in (
            e.event_type, e.payload.get("kind"))] for kind in
            ("RETIREMENT", "release", "free_agent", "re_sign", "DRAFT")}
        rounds = {e.payload["player_id"]: e.payload["round"] for e in mine
                  if e.event_type == "DRAFT"}
        final = {p.player_id for p in self.league.state.teams[self.team].roster}

        def names(wanted):
            unique = {i: self.league.players[i] for i in wanted}.values()
            return [f"{p.group:<3} {short(p)}" for p in
                    sorted(unique, key=lambda p: -p.impact_rating)]
        columns = [
            ("RETIRED", names(ids["RETIREMENT"]), PAPER),
            ("LEFT", names(i for i in ids["release"] if i not in final), RED),
            ("SIGNED", names(i for i in ids["free_agent"] if i in final), BLUE),
            ("DRAFTED", [f"R{rounds[i]} {names([i])[0]}" for i in ids["DRAFT"]], GREEN)]
        stars = sorted((self.league.players[e.payload["player_id"]] for e in moves
                        if e.event_type == "RETIREMENT"), key=lambda p: -p.impact_rating)[:3]
        year = self.league.state.season
        hired = [{"COACH": "head coach", "GM": "GM"}[e.event_type] for e in mine
                 if e.event_type in ("COACH", "GM")]
        for t in self.frames(6):
            c, (main, _) = self.c, TEAMS[self.team]
            c.rect(0, 0, W, 5, mix(main, INK, 0.3))
            c.big("OFFSEASON", 2, 2, WHITE, 1, INK)
            c.text(50, 1, f"{self.team} get ready for {year}", WHITE)
            c.text(50, 2, f"{len(set(ids['re_sign']))} players re-signed", PAPER)
            if hired:
                c.text(50, 3, f"New {' and '.join(hired)}", GOLD)
            shown = int(span(t, 0.05, 0.7) * 44)
            for i, (title, people, color) in enumerate(columns):
                x = 1 + i * 20
                c.text(x, 6, f"{title} {len(people)}", color)
                for y, name in enumerate(people[:9]):
                    if i * 9 + y < shown:
                        c.text(x, 7 + y, name[:19], PAPER)
                if len(people) > 9 and shown > i * 9 + 9:
                    c.text(x, 16, f"+ {len(people) - 9} more", DIM)
            if stars and t > 0.7:
                c.text(1, 18, "Also retiring: " + ", ".join(full(p) for p in stars), GOLD)

    # player statistics

    def box_card(self, game):
        self.busy = "Filling in the scorebook"
        for _ in self.frames(4.5):
            self.draw_box(game)

    def draw_box(self, game):
        c, names = self.c, names_in(game)
        rows = (("PASSING", "attempts", 1, lambda p: f"{p['completions']}/{p['attempts']}  "
                 f"{p['pass_yards']}  {p['pass_td']} TD  {p['interceptions']} INT"),
                ("RUSHING", "rush_yards", 3, lambda p: f"{p['carries']} car  "
                 f"{p['rush_yards']}  {p['rush_td']} TD"),
                ("RECEIVING", "rec_yards", 4, lambda p: f"{p['receptions']}/{p['targets']}  "
                 f"{p['rec_yards']}  {p['rec_td']} TD"),
                ("KICKING", "fg_att", 1, lambda p: f"FG {p['fg_made']}/{p['fg_att']}  "
                 f"XP {p['xp_made']}/{p['xp_att']}"))
        for side, x in (("away", 0), ("home", 40)):
            team, box = getattr(game, side + "_team"), game.box[side]
            main = TEAMS[team][0]
            c.rect(x, 0, 40, 3, main)
            digits, home = str(getattr(game, side + "_score")), side == "home"
            c.big(team, x + (7 if home else 2), 0, on(main))
            c.big(digits, x + (38 if home else 33) - big_width(digits), 0, on(main))
            y = 3
            for title, stat, count, text in rows:
                c.text(x + 2, y, title, DIM)
                y += 1
                best = sorted(box["players"].items(), key=lambda i: -i[1][stat])
                for player_id, line in best[:count]:
                    if line[stat]:
                        c.text(x + 2, y, names[player_id][:35 - len(text(line))], WHITE if line[
                            "rush_td"] + line["rec_td"] else PAPER)
                        c.text(x + 38 - len(text(line)), y, text(line), PAPER)
                    y += 1
        title = ROUNDS.get(game.week) if game.is_playoff else f"WEEK {game.week}"
        c.text(37, 1, "FINAL", GOLD, INK)
        c.center(2, f" {title} ", GOLD, INK)
        scores = [p for p in game.box["scoring"] if p["kind"] == "TD"]
        text = "TD: " + ", ".join(names[p["scorer"]].partition(" ")[2] + f" {p['yards']}"
                                  for p in scores) if scores else "No touchdowns"
        c.text(2, 17, text[:76] + "…" * (len(text) > 76), GOLD)

    def awards(self):
        """The season's MVP and leaders, once the parade is over."""
        self.busy = "Counting the votes"
        view = self.leaders_view()
        for _ in self.frames(8):
            self.draw_leaders(*view)

    def leaders_view(self):
        """(year, totals, team records) of the season on screen, up to today."""
        from src.sim.stat_allocator import SeasonStats
        games = self.last_games if self.played is None else self.played
        stats = SeasonStats()
        for game in games:
            if not game.is_playoff:
                stats.add(game.box)
        return getattr(self, "year", self.first_season), stats, {
            team: record[:3] for team, record in getattr(self, "record", {}).items()}

    BOARDS = (("PASSING YARDS", "pass_yards"), ("RUSHING YARDS", "rush_yards"),
              ("RECEIVING YARDS", "rec_yards"), ("PASSING TDS", "pass_td"),
              ("RUSHING TDS", "rush_td"), ("RECEIVING TDS", "rec_td"))

    def draw_leaders(self, year, stats, records):
        c = self.c
        c.rect(0, 0, W, 1, GOLD)
        c.text(1, 0, f"{year} STAT LEADERS", INK)
        c.text(56, 0, "regular season totals", INK)
        if not stats.lines:
            c.text(1, 2, "The first game is still to come.", DIM)
            return

        def row(x, y, line, value, width):
            c.rect(x, y, 5, 1, TEAMS[line["team"]][0])
            c.text(x + 1, y, line["team"], on(TEAMS[line["team"]][0]))
            c.text(x + 6, y, initial(made_up(line["name"], line["player_id"]))[
                :width - 7 - len(value)], PAPER)
            c.text(x + width - len(value), y, value, WHITE)
        for i, (title, stat) in enumerate(self.BOARDS):
            x, y = 1 + i % 3 * 27, 2 + i // 3 * 6
            c.text(x, y, title, GOLD)
            for n, line in enumerate(stats.leaders(stat, 4), 1):
                row(x, y + n, line, f"{line[stat]:,}", 24)
        c.text(1, 14, "MVP RACE", GOLD)
        for n, line in enumerate(stats.mvp_race(records, 3), 1):
            row(1, 14 + n, line, "", 24)
            c.text(26, 14 + n, record(*records[line["team"]]), DIM)
            c.text(34, 14 + n, stat_line(line, 45), PAPER)
        best = stats.opoy()
        c.text(1, 18, "OPOY", GOLD)
        row(6, 18, best, "", 26)
        c.text(34, 18, stat_line(best, 45), PAPER)

    def leaders_screen(self):
        view = self.leaders_view()
        self.busy = "Updating the record book"
        self.overlay(lambda: self.draw_leaders(*view), lambda key: None, "")

    def box_screen(self):
        """Box scores of the followed team, latest first shown."""
        games = [g for g in (self.last_games if self.played is None else self.played)
                 if self.team in (g.home_team, g.away_team)]
        if not games:
            self.say(f"{self.team} have not played yet")
            return
        at = [len(games) - 1]

        def on_key(key):
            if key in ("LEFT", "RIGHT"):
                at[0] = min(max(at[0] + (1 if key == "RIGHT" else -1), 0), len(games) - 1)
        self.busy = "Reading the box score"
        self.overlay(lambda: self.draw_box(games[at[0]]), on_key, "←/→ other games")

    # stats screens, open at any time and never ahead of the show

    def seasons(self):
        """(year, table) for every season so far, the current one up to today."""
        if self.played is None:
            return self.past
        return self.past + [(self.year, season_table(self.league, self.played, self.hurt))]

    def overlay(self, draw, on_key, hints):
        """Show a screen on top of the current scene until it is closed."""
        saved = self.on_key, self.hints, self.paused
        closed = []

        def key_pressed(key):
            if key in ("q", "\x1b", "\b"):
                closed.append(True)
            else:
                on_key(key)
            return True
        self.on_key, self.hints, self.paused = key_pressed, hints + "   Esc back", False
        while not closed:
            for _ in self.frames(1, False):
                draw()
                if closed:
                    break
        self.on_key, self.hints, self.paused = saved

    COLUMNS = [  # title, x, width, text, sort value (highest first)
        ("W-L", 10, 6, lambda r: record(r["w"], r["l"], r["t"]), lambda r: (r["pct"], r["diff"])),
        ("PF/G", 17, 5, lambda r: f"{r['ppg']:.1f}", lambda r: r["ppg"]),
        ("PA/G", 23, 5, lambda r: f"{r['papg']:.1f}", lambda r: -r["papg"]),
        ("DIFF", 29, 5, lambda r: f"{r['diff']:+}", lambda r: r["diff"]),
        ("HOME", 35, 5, lambda r: record(*r["home"]), lambda r: r["home"][0] - r["home"][1]),
        ("AWAY", 41, 5, lambda r: record(*r["away"]), lambda r: r["away"][0] - r["away"][1]),
        ("DIV", 47, 5, lambda r: record(*r["div"]), lambda r: r["div"][0] - r["div"][1]),
        ("CLOSE", 53, 5, lambda r: record(*r["close"]), lambda r: r["close"][0] - r["close"][1]),
        ("STRK", 59, 4, lambda r: r["streak"], lambda r: int(r["streak"][1:] or 0)
         * {"W": 1, "L": -1}.get(r["streak"][:1], 0)),
        ("INJ", 64, 3, lambda r: str(r["hurt"]), lambda r: r["hurt"]),
    ]

    def league_screen(self):
        year, table = self.seasons()[-1]
        view = {"sort": 0, "row": 0}

        def order():
            return sorted(table.values(), key=self.COLUMNS[view["sort"]][4], reverse=True)
        view["row"] = [r["team"] for r in order()].index(self.team)

        def on_key(key):
            team = order()[view["row"]]["team"]
            if key in ("LEFT", "RIGHT"):
                view["sort"] = (view["sort"] + (1 if key == "RIGHT" else -1)) % len(self.COLUMNS)
                view["row"] = [r["team"] for r in order()].index(team)
            elif key in ("UP", "DOWN"):
                view["row"] = min(max(view["row"] + (1 if key == "DOWN" else -1), 0), 31)
            elif key == "\r":
                self.team_screen(team)

        def draw():
            c, rows = self.c, order()
            c.rect(0, 0, W, 1, GOLD)
            c.text(1, 0, f"{year} LEAGUE STATS", INK)
            c.text(56, 0, "regular season totals", INK)
            for i, (title, x, width, _, _) in enumerate(self.COLUMNS):
                c.text(x, 1, title.rjust(width), GOLD if i == view["sort"] else DIM)
            c.text(69, 1, "FINISH", DIM)
            top = min(max(view["row"] - 8, 0), 32 - 17)
            for y, row in enumerate(rows[top:top + 17]):
                rank, team = top + y, row["team"]
                back = FAINT if rank == view["row"] else None
                if back:
                    c.rect(0, 2 + y, W - 1, 1, back)
                c.text(1, 2 + y, f"{rank + 1:>2}", DIM)
                c.rect(4, 2 + y, 5, 1, TEAMS[team][0])
                c.text(5, 2 + y, team, on(TEAMS[team][0]))
                ink = WHITE if team == self.team else mix(PAPER, INK, 0.2)
                for i, (_, x, width, text, _) in enumerate(self.COLUMNS):
                    c.text(x, 2 + y, text(row).rjust(width), GOLD if i == view["sort"] else ink)
                c.text(69, 2 + y, row["finish"], GOLD if row["finish"] == "CHAMPIONS" else ink)
            for y in range(17):  # scroll bar
                c.text(79, 2 + y, "█" if y // 1 >= top * 17 // 32 and y < (top + 17) * 17 // 32 + 1
                       else "│", FAINT)
            c.text(1, 19, "CLOSE is games within 8 points. INJ is injuries that cost games.", DIM)
        self.busy = "Crunching the numbers"
        self.overlay(draw, on_key, "←/→ sort   ↑/↓ choose   Enter open team")

    def team_screen(self, team):
        seasons, codes = self.seasons(), sorted(TEAMS)
        view = {"team": team, "tab": 0}

        def on_key(key):
            if key in ("LEFT", "RIGHT", "\t"):
                view["tab"] ^= 1
            elif key in ("UP", "DOWN"):
                step = 1 if key == "DOWN" else -1
                view["team"] = codes[(codes.index(view["team"]) + step) % 32]

        def draw():
            c, code = self.c, view["team"]
            main, _ = TEAMS[code]
            row = seasons[-1][1][code]
            c.rect(0, 0, W, 3, main)
            c.big(code, 2, 0, on(main))
            place = f"{ordinal(row['place'])} in division" if row["games"] else "no games yet"
            c.text(17, 0, f"{seasons[-1][0]}  {record(row['w'], row['l'], row['t'])}, {place}", on(main))
            coach = self.league.state.teams[code].head_coach
            c.text(17, 1, f"Coach {made_up(coach, coach)}"[:29], on(main))
            for i, name in enumerate(("This season", "Season by season")):
                here = view["tab"] == i
                c.text(47 + i * 14, 1, f" {name} ", INK if here else on(main), GOLD if here else None)
            (self.draw_year if view["tab"] == 0 else self.draw_history)(seasons, code)
        self.busy = "Pulling the file"
        self.overlay(draw, on_key, "←/→ switch tab   ↑/↓ change team")

    def draw_year(self, seasons, code):
        c, table = self.c, seasons[-1][1]
        row = table[code]
        for i, (game, rival, us, them, place, result) in enumerate(row["games"]):
            x, y = 1 + i // 11 * 25, 4 + i % 11
            tag = {19: "WC", 20: "DV", 21: "CF", 22: "SB"}.get(game.week, f"{game.week}")
            c.text(x, y, f"{tag:>2}", GOLD if game.is_playoff else DIM)
            where = "vs" if place == "home" or game.context.get("is_neutral") else "at"
            c.text(x + 3, y, f"{where} {rival}", PAPER)
            c.text(x + 11, y, result, {"W": GREEN, "L": RED, "T": GOLD}[result])
            c.text(x + 13, y, f"{us}-{them}", PAPER)
        if not row["games"]:
            c.text(1, 4, "The first game is still to come.", DIM)
        else:
            c.text(1, 16, "MARGIN", DIM)
            c.text(1, 17, "BY GAME", DIM)
            for i, (_, _, us, them, _, _) in enumerate(row["games"]):
                size = max(1, min(4, math.ceil(abs(us - them) / 7))) if us != them else 0
                for dx in range(1):
                    for step in range(size):
                        up = us > them
                        self.c.px(10 + i * 2 + dx, 35 - step if up else 36 + step,
                                  GREEN if up else RED)

        def rank(key, high=True):
            values = [r[key] for r in table.values()]
            return ordinal(1 + sum((v > row[key]) if high else (v < row[key]) for v in values))
        lines = [("Points a game", f"{row['ppg']:.1f}", rank("ppg")),
                 ("Allowed a game", f"{row['papg']:.1f}", rank("papg", False)),
                 ("Point difference", f"{row['diff']:+}", rank("diff")),
                 ("Home", record(*row["home"]), ""), ("Away", record(*row["away"]), ""),
                 ("Division", record(*row["div"]), ""),
                 ("Within 8 points", record(*row["close"]), ""),
                 ("Injuries", str(row["hurt"]), rank("hurt"))]
        for y, (label, value, place) in enumerate(lines):
            c.text(50, 4 + y, label, DIM)
            c.text(67, 4 + y, value.rjust(5), WHITE)
            c.text(73, 4 + y, place[:7], GOLD)
        c.text(50, 13, "ESTIMATED FROM SCORES", FAINT if not row["est"] else DIM)
        est = row["est"]
        pairs = [("Offense EPA/play", "off_epa_per_play", 1), ("Defense EPA/play", "def_epa_per_play", 1),
                 ("Success rate %", "off_success_rate", 100), ("Giveaways", "turnovers_committed", 1),
                 ("Takeaways", "turnovers_forced", 1)]
        for y, (label, key, scale) in enumerate(pairs):
            c.text(50, 14 + y, label, DIM)
            if est:
                digits = 2 if "epa" in key else 1
                c.text(67, 14 + y, f"{est[key] * scale:.{digits}f}".rjust(5), PAPER)

    def draw_history(self, seasons, code):
        c = self.c
        heads = (("YEAR", 1, 4), ("W-L", 7, 6), ("DIV", 15, 4), ("PF/G", 21, 5), ("PA/G", 28, 5),
                 ("DIFF", 35, 5), ("HOME", 42, 5), ("AWAY", 49, 5), ("INJ", 56, 4), ("FINISH", 63, 9))
        for name, x, width in heads:
            c.text(x, 4, name.rjust(width) if name != "FINISH" else name, DIM)
        recent = seasons[-8:]
        for y, (year, table) in enumerate(recent):
            r = table[code]
            values = (str(year), record(r["w"], r["l"], r["t"]), ordinal(r["place"]),
                      f"{r['ppg']:.1f}", f"{r['papg']:.1f}", f"{r['diff']:+}", record(*r["home"]),
                      record(*r["away"]), str(r["hurt"]), r["finish"] or "In progress")
            for (name, x, width), value in zip(heads, values):
                gold = value == "CHAMPIONS"
                c.text(x, 5 + y, value if name == "FINISH" else value.rjust(width),
                       GOLD if gold else WHITE if y == len(recent) - 1 else PAPER)
        chart = seasons[-12:]
        titles = sum(t[code]["finish"] == "CHAMPIONS" for _, t in seasons)
        c.text(1, 14, "WINS", DIM)
        c.text(1, 15, "gold is", DIM)
        c.text(1, 16, "a title", DIM)
        for i, (year, table) in enumerate(chart):
            r, x = table[code], 11 + i * 5
            color = GOLD if r["finish"] == "CHAMPIONS" else bright(TEAMS[code][0])
            for step in range(round(r["w"] * 10 / 17)):
                for dx in range(3):
                    c.px(x + dx, 37 - step, color)
            c.text(x, 19, f"'{year % 100:02}", DIM)
        c.text(72, 17, f"{titles} title{'s' * (titles != 1)}", GOLD if titles else DIM)


def main(seed=None, season=FIRST_SEASON):
    seed = random.randrange(10_000) if seed is None else seed
    terminal = Terminal()
    try:
        Show(terminal, seed, season).run()
    except (Quit, KeyboardInterrupt):
        pass
    finally:
        terminal.close()
    print(f"League seed {seed}. Pass --seed {seed} to replay the same seasons.")


if __name__ == "__main__":
    main()
