"""Take the README's pictures of Sim Bowl from the show itself.

Runs the real show on a simulated season with a recording terminal and a clock that
does not wait, presses the same keys a viewer would, and saves chosen frames as SVG.

Usage (from the repo root, after train.py, fit_event_models.py and
fit_usage_shares.py):
    python src/sim/capture_ui.py [--season 2027] [--seed 5] [--team PHI]

Writes reports/ui/sim_bowl_{live_game,box_score,leaders,standings}.svg.
"""

import argparse
import random
import re
import sys
from itertools import groupby
from pathlib import Path
from xml.sax.saxutils import escape

if __package__ in (None, ""):  # allow running as a plain script
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.sim import season_show as show

OUTPUT = Path(__file__).resolve().parents[2] / "reports" / "ui"
CELL, LINE, BASELINE = 10, 20, 15  # pixels per character cell
VIEWS = ("live_game", "box_score", "leaders", "standings")
BLOCKS = {"▀": (0, 0, 1, 0.5), "█": (0, 0, 1, 1), "▌": (0, 0, 0.5, 1)}


def color(rgb):
    return "#%02x%02x%02x" % tuple(rgb)


def to_svg(cells, title) -> str:
    """The terminal's cells as an SVG that looks the same in every browser."""
    width, height = show.W * CELL, show.H * LINE
    shapes, words = [], []
    for y, row in enumerate(cells):
        x = 0
        for (char, fg, bg), run in groupby(
                row, key=lambda c: (c[0] if c[0] in BLOCKS else " ", c[1] if c[0] in BLOCKS
                                    else None, c[2])):
            count = len(list(run))
            if bg != show.INK:
                shapes.append(f'<rect x="{x * CELL}" y="{y * LINE}" width="{count * CELL}" '
                              f'height="{LINE}" fill="{color(bg)}"/>')
            if char in BLOCKS:
                left, top, wide, tall = BLOCKS[char]
                for n in range(count if wide < 1 else 1):
                    shapes.append(
                        f'<rect x="{(x + n + left) * CELL:g}" y="{(y + top) * LINE:g}" '
                        f'width="{(wide if wide < 1 else count) * CELL:g}" '
                        f'height="{tall * LINE:g}" fill="{color(fg)}"/>')
            x += count
        x = 0
        for (fg, _), run in groupby(row, key=lambda c: (c[1], c[0] in BLOCKS)):
            text = "".join(c[0] if c[0] not in BLOCKS else " " for c in run)
            # Word by word: SVG would squeeze several spaces into one.
            for word in re.finditer(r"\S+", text):
                words.append(
                    f'<text x="{(x + word.start()) * CELL}" y="{y * LINE + BASELINE}" '
                    f'textLength="{len(word[0]) * CELL}" fill="{color(fg)}">'
                    f'{escape(word[0])}</text>')
            x += len(text)
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
            f'width="{width}" height="{height}" role="img">\n<title>{escape(title)}</title>\n'
            f'<rect width="{width}" height="{height}" fill="{color(show.INK)}"/>\n'
            '<g shape-rendering="crispEdges">\n' + "\n".join(shapes) + "\n</g>\n"
            '<g font-family="Cascadia Mono, Consolas, Menlo, DejaVu Sans Mono, monospace" '
            'font-size="16.5">\n' + "\n".join(words) + "\n</g>\n</svg>\n")


class Recorder:
    """A terminal that keeps the frame on screen and types what it is told to."""

    def __init__(self):
        self.cells, self.keys, self.on_frame = None, [], None

    def draw(self, cells):
        self.cells = [list(row) for row in cells]
        if self.on_frame:
            self.on_frame()

    def read(self):
        keys, self.keys = self.keys, []
        return keys


class Camera(show.Show):
    """The show, with a clock that never waits, saving frames as it goes."""

    def __init__(self, seed, season, team, week):
        super().__init__(Recorder(), seed, season)
        self.clock, self.now, self.team, self.target = 0.0, lambda: self.clock, team, week
        self.shots, self.scene_name, self.progress = {}, "", 0.0
        self.term.on_frame = self.look

    def wait(self, seconds):
        self.clock += seconds + 1e-4

    def wait_for(self, job, busy):
        job[0].join()  # nothing to animate while the season is simulated
        if job[1]:
            raise job[1][0]

    def frames(self, seconds, skippable=True):
        for self.progress in super().frames(seconds, skippable):
            yield self.progress

    def scene(self, draw, *args):
        self.scene_name = draw.__name__
        super().scene(draw, *args)

    def banner(self, words, team, t):
        super().banner(words, team, t)
        # Only a touchdown by the followed team, with the banner fully open. The
        # last one of the game is kept.
        if words == "TOUCHDOWN!" and team == self.team and t > 0.3:
            self.scene_name = "touchdown"

    def snap(self, name):
        self.shots.setdefault(name, self.term.cells)

    def look(self):
        """Called after every frame: skip ahead, press a key or take a picture."""
        if not self.week:
            self.term.keys = ["\r"]  # start the season from the title screen
        elif self.week < self.target:
            self.term.keys = ["n"]
        elif self.scene_name == "touchdown":
            self.shots["live_game"] = self.term.cells
            self.scene_name = "field"
        elif self.scene_name == "box_card" and self.progress > 0.5:
            self.snap("box_score")
        elif self.scene_name == "war_room" and "box_score" in self.shots:
            if self.progress > 0.9 and len(self.wire) >= 10:
                self.snap("standings")
        elif self.scene_name == "awards":
            self.snap("leaders")
            raise show.Quit
        if self.week > self.target or "standings" in self.shots:
            self.term.keys = ["p", "\r"]


def capture(season=2027, seed=5, team="PHI", week=8) -> dict:
    """view -> cells, from one run of the show."""
    random.seed(seed)  # the show picks its small talk at random
    camera = Camera(seed, season, team, week)
    try:
        camera.run()
    except show.Quit:
        pass
    missing = set(VIEWS) - set(camera.shots)
    if missing:
        raise RuntimeError(f"never reached {sorted(missing)}: try another week or team")
    return camera.shots


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--season", type=int, default=2027)
    parser.add_argument("--seed", type=int, default=5)
    parser.add_argument("--team", default="PHI", choices=sorted(show.TEAMS))
    parser.add_argument("--week", type=int, default=8)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args(argv)
    args.output.mkdir(parents=True, exist_ok=True)
    for view, cells in capture(args.season, args.seed, args.team, args.week).items():
        path = args.output / f"sim_bowl_{view}.svg"
        path.write_text(to_svg(cells, f"Sim Bowl, {view.replace('_', ' ')}, {args.season}"),
                        encoding="utf-8", newline="\n")
        print(f"-> {path}")


if __name__ == "__main__":
    main()
