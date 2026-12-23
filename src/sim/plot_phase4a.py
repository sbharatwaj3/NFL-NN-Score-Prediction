"""Draw the Phase 4A charts from the two saved JSON files.

Usage (from the repo root, after backtest_2024_2025.py):
    python src/sim/plot_phase4a.py
"""

import json
import sys
from pathlib import Path

if __package__ in (None, ""):  # allow running as a plain script
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.sim.backtest_2024_2025 import OUTPUT as BACKTEST
from src.sim.calibrate_injuries import OUTPUT as INJURIES

REPORTS = Path(__file__).resolve().parents[2] / "reports" / "phase4a"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
PANELS = {  # key -> (title, format)
    "out_ir_per_week": ("Out/IR players\nper team each week", "{:.1f}"),
    "man_games_per_team": ("Player-games missed\nper team each season", "{:.0f}"),
    "qb_games_missed": ("Starting QB games\nmissed, league-wide", "{:.0f}"),
    "off_missing": ("Offensive lineup\nvalue missing", "{:.1%}"),
    "def_missing": ("Defensive lineup\nvalue missing", "{:.1%}"),
}
plt.rcParams.update({
    "font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 10,
    "text.color": INK, "axes.labelcolor": MUTED, "axes.edgecolor": GRID,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.axisbelow": True,
    "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 150})


def _title(fig, title, subtitle):
    height = fig.get_figheight()
    fig.text(0.02, 1 - 0.22 / height, title, fontsize=14, weight="bold", va="top")
    fig.text(0.02, 1 - 0.55 / height, subtitle, color=MUTED, va="top")


def injury_chart(report):
    series = [("Real 2016-2023", report["real"], BLUE),
              ("Before", report["before"]["simulated"], ORANGE),
              ("After", report["simulated"], AQUA)]
    fig, axes = plt.subplots(1, len(PANELS), figsize=(12, 4.4))
    for axis, (key, (title, style)) in zip(axes, PANELS.items()):
        for x, (_, table, colour) in enumerate(series):
            axis.bar(x, table[key], width=0.62, color=colour)
            axis.annotate(style.format(table[key]), (x, table[key]), (0, 3),
                          textcoords="offset points", ha="center", va="bottom")
        axis.set_title(title, fontsize=10, color=INK)
        axis.set_xticks([])
        axis.set_yticks([])
        axis.spines["left"].set_visible(False)
        axis.margins(y=0.12)
    fig.legend([axes[0].patches[n] for n in range(3)], [name for name, *_ in series],
               loc="lower center", ncols=3, frameon=False)
    _title(fig, "Simulated injuries before and after calibration",
           "40 simulated seasons, one from each 2016-2023 opening roster x 5. "
           "Each panel has its own scale, starting at zero.")
    fig.tight_layout(rect=(0, 0.07, 1, 0.84))
    fig.savefig(REPORTS / "injury_calibration.png")


def win_chart(report):
    fig, axes = plt.subplots(1, 2, figsize=(12, 9.2), sharex=True)
    for axis, (season, out) in zip(axes, report["seasons"].items()):
        teams = sorted(out["teams"].items(), key=lambda t: (t[1]["mean"], t[0]))
        rows = range(len(teams))
        table = [t for _, t in teams]
        axis.hlines(rows, [t["p5"] for t in table], [t["p95"] for t in table],
                    color=BLUE, alpha=0.35, linewidth=5, label="Simulated 90% range")
        axis.plot([t["mean"] for t in table], rows, "o", color=BLUE, markersize=7,
                  markeredgecolor="white", label="Simulated average")
        axis.plot([t["actual"] for t in table], rows, "D", color=ORANGE, markersize=7,
                  markeredgecolor="white", label="Actual wins")
        axis.set_yticks(rows, [team for team, _ in teams])
        axis.set_ylim(-0.8, len(teams) - 0.2)
        axis.set_xlim(-0.5, 17.5)
        axis.set_xticks(range(0, 18, 2))
        axis.tick_params(length=0)
        axis.grid(axis="x", color=GRID, linewidth=0.8)
        axis.spines["left"].set_visible(False)
        axis.set_xlabel("Regular-season wins")
        axis.set_title(f"{season}: {sum(t['in_90'] for t in table)} of 32 teams "
                       "inside their 90% range", fontsize=11, color=INK, loc="left")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncols=3, frameon=False)
    _title(fig, "Simulated and actual win totals, 2024 and 2025",
           f"{report['sims_per_season']} simulations per season from Week 1 rosters")
    fig.tight_layout(rect=(0, 0.03, 1, 0.925))
    fig.savefig(REPORTS / "win_totals_2024_2025.png")


def playoff_chart(report):
    bins = report["pooled"]["playoff_bins"]
    fig, axis = plt.subplots(figsize=(6.6, 6.4))
    axis.plot([0, 1], [0, 1], color=MUTED, linewidth=1.5, dashes=(4, 3))
    axis.annotate("perfect calibration", (0.88, 0.88), (0, -8), color=MUTED,
                  textcoords="offset points", rotation=45, ha="center", va="top",
                  rotation_mode="anchor")
    axis.plot([b["predicted"] for b in bins], [b["observed"] for b in bins],
              "o", color=BLUE, markersize=11, markeredgecolor="white")
    for b in bins:
        # Keep the label on the point's own side of the diagonal.
        below = b["observed"] < b["predicted"] - 0.05
        axis.annotate(f"{b['teams']} team{'s' * (b['teams'] > 1)}",
                      (b["predicted"], b["observed"]), (9, -14) if below else (-9, 7),
                      textcoords="offset points", ha="left" if below else "right")
    axis.set(xlim=(-0.02, 1.02), ylim=(-0.04, 1.06),
             xlabel="Simulated playoff chance (average in group)",
             ylabel="Share that made the playoffs")
    ticks = [0, 0.2, 0.4, 0.6, 0.8, 1]
    axis.set_xticks(ticks, [f"{t:.0%}" for t in ticks])
    axis.set_yticks(ticks, [f"{t:.0%}" for t in ticks])
    axis.tick_params(length=0)
    axis.grid(color=GRID, linewidth=0.8)
    _title(fig, "Playoff chances against what happened",
           f"64 team-seasons, 2024 and 2025. Brier score "
           f"{report['pooled']['playoff_brier']:.3f} "
           f"(same chance for all: {report['pooled']['playoff_brier_constant_guess']:.3f})")
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    fig.savefig(REPORTS / "playoff_calibration.png")


def main():
    REPORTS.mkdir(parents=True, exist_ok=True)
    injury_chart(json.loads(INJURIES.read_text(encoding="utf-8")))
    backtest = json.loads(BACKTEST.read_text(encoding="utf-8"))
    win_chart(backtest)
    playoff_chart(backtest)
    print(f"-> {REPORTS}")


if __name__ == "__main__":
    main()
