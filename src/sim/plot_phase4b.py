"""Draw the Phase 4B and 4C charts from the saved JSON files.

Usage (from the repo root, after run_forecast_3yr.py, run_drift_10yr.py and
impact_check.py):
    python src/sim/plot_phase4b.py
"""

import argparse
import json
import sys
from pathlib import Path

if __package__ in (None, ""):  # allow running as a plain script
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# Importing this also applies the Phase 4A chart style.
from src.sim.plot_phase4a import BLUE, GRID, INK, MUTED, ORANGE, _title
from src.sim.impact_check import OUTPUT as IMPACT
from src.sim.run_drift_10yr import OUTPUT as DRIFT
from src.sim.run_forecast_3yr import OUTPUT as FORECAST

REPORTS = Path(__file__).resolve().parents[2] / "reports" / "phase4b"
BAND = "#cfe1f7"  # light blue: intervals
REFERENCE = "#ececec"  # gray: what real seasons did
CONTENDERS, MOVERS = 12, 6


def sample_note(report) -> str:
    return f"{report['n_sims']:,} simulations from the real end of 2025"


def win_chart(report):
    teams = report["teams"]["2027"]
    order = sorted(teams, key=lambda c: teams[c]["wins"]["mean"])
    fig, axis = plt.subplots(figsize=(8, 10))
    for y, code in enumerate(order):
        wins = teams[code]["wins"]
        axis.plot([wins["p10"], wins["p90"]], [y, y], color=BAND, lw=7,
                  solid_capstyle="round", zorder=2)
        axis.plot(wins["mean"], y, "o", color=BLUE, ms=8, mec="white", mew=1.5, zorder=3)
        axis.text(17.4, y, f"{wins['mean']:.1f}", ha="right", va="center", color=INK)
        axis.text(18.9, y, f"{teams[code]['playoff_pct']:.0%}", ha="right",
                  va="center", color=MUTED)
    axis.plot([8.5, 8.5], [-0.7, len(order) - 0.3], color=MUTED, lw=1,
              ls=(0, (3, 3)), zorder=1)
    top = len(order) - 0.1
    axis.text(8.5, top, ".500", ha="center", color=MUTED)
    axis.text(17.4, top, "Mean", ha="right", color=MUTED)
    axis.text(18.9, top, "Playoffs", ha="right", color=MUTED)
    axis.set_yticks(range(len(order)), order, color=INK)
    axis.set_xticks(range(2, 17, 2))
    axis.set_xlim(0, 19)
    axis.set_ylim(-0.7, len(order) + 0.6)
    axis.set_xlabel("Regular-season wins")
    axis.grid(axis="x", color=GRID)
    axis.spines[["left", "bottom"]].set_visible(False)
    axis.tick_params(length=0)
    _title(fig, "Projected 2027 wins",
           f"Dot: mean. Band: 10th to 90th percentile. {sample_note(report)}.")
    fig.subplots_adjust(left=0.07, right=0.98, top=0.92, bottom=0.06)
    return fig


def title_odds_chart(report):
    seasons = list(report["teams"])
    odds = {code: np.array([100 * report["teams"][s][code]["super_bowl_pct"]
                            for s in seasons]) for code in report["teams"]["2027"]}
    order = sorted(odds, key=lambda c: -odds[c].sum())[:CONTENDERS]
    fig, axes = plt.subplots(3, 4, figsize=(11, 8), sharex=True, sharey=True)
    ceiling = max(odds[c].max() for c in order) * 1.3
    for axis, code in zip(axes.flat, order):
        for other in order:
            if other != code:
                axis.plot(odds[other], color=GRID, lw=1.2, zorder=1)
        rising = odds[code][-1] >= odds[code][0]
        axis.plot(odds[code], color=BLUE if rising else ORANGE, lw=2.2, marker="o",
                  ms=7, mec="white", mew=1.5, zorder=3, clip_on=False)
        for x in (0, len(seasons) - 1):
            axis.annotate(f"{odds[code][x]:.1f}%", (x, odds[code][x]), (0, 8),
                          textcoords="offset points", ha="center", color=INK)
        first = report["teams"][seasons[0]][code]
        axis.set_title(code, loc="left", fontsize=12, weight="bold", color=INK, pad=16)
        axis.text(0, 1.03, f"roster {first['avg_roster_age']:.1f}, "
                  f"QB {first['avg_starting_qb_age']:.0f} in 2027",
                  transform=axis.transAxes, color=MUTED, fontsize=9)
        axis.axhline(100 / 32, color=MUTED, lw=0.8, ls=(0, (3, 3)), zorder=1)
        axis.set_xticks(range(len(seasons)), seasons)
        axis.set_xlim(-0.4, len(seasons) - 0.6)
        axis.set_ylim(0, ceiling)
        axis.yaxis.set_major_locator(plt.MultipleLocator(2))
        axis.yaxis.set_major_formatter("{x:.0f}%")
        axis.tick_params(length=0)
        axis.spines["left"].set_visible(False)
    handles = [plt.Line2D([], [], color=c, lw=2.2, marker="o", ms=6) for c in (BLUE, ORANGE)]
    handles += [plt.Line2D([], [], color=GRID, lw=2),
                plt.Line2D([], [], color=MUTED, lw=0.8, ls=(0, (3, 3)))]
    fig.legend(handles, ["Level or higher in 2029 than 2027", "Lower in 2029 than 2027",
                         "The other contenders", "An even share, 1 in 32"],
               loc="lower center", ncols=4, frameon=False)
    _title(fig, "Super Bowl odds of the top 12 contenders, 2027 to 2029",
           f"Ranked by odds over the three seasons, with average ages. {sample_note(report)}.")
    fig.subplots_adjust(left=0.05, right=0.98, top=0.85, bottom=0.1, hspace=0.42,
                        wspace=0.1)
    return fig


def drift_chart(report):
    panels = (("ppg", "Points per team per game", "ppg"),
              ("win_std", "Standard deviation of team wins", "win_std"),
              ("player_age", "Average roster age, Week 1", "player_age"),
              ("mov", "Average margin of victory, points", "mov"))
    years = report["years"]
    seasons = [row["season"] for row in years]
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.5))
    for axis, (name, title, reference) in zip(axes.flat, panels):
        real = report["real_2015_2025"][reference]
        means = [row[name] for row in years]
        low, high = np.array([row[f"{name}_p10_p90"] for row in years]).T
        axis.axhspan(real["low"], real["high"], color=REFERENCE, zorder=0)
        axis.fill_between(seasons, low, high, color=BLUE, alpha=0.18, lw=0, zorder=2)
        axis.plot(seasons, means, color=BLUE, lw=2.2, marker="o", ms=6, mec="white",
                  mew=1.2, zorder=3)
        for x in (0, -1):
            axis.annotate(f"{means[x]:.1f}", (seasons[x], means[x]), (0, 9),
                          textcoords="offset points", ha="center", color=INK, weight="bold")
        edges = [real["low"], real["high"], *low, *high]
        pad = 0.25 * (max(edges) - min(edges))
        axis.set_ylim(min(edges) - pad, max(edges) + pad)
        axis.set_xlim(seasons[0] - 0.4, seasons[-1] + 0.4)
        axis.set_xticks(seasons[::3])
        axis.set_title(title, loc="left", fontsize=11, weight="bold", color=INK)
        axis.tick_params(length=0)
        axis.spines["left"].set_visible(False)
    fig.legend([plt.Line2D([], [], color=BLUE, lw=2.2, marker="o", ms=6),
                plt.Rectangle((0, 0), 1, 1, color=BLUE, alpha=0.18, lw=0),
                plt.Rectangle((0, 0), 1, 1, color=REFERENCE)],
               ["Simulated mean", "10th to 90th percentile of simulations",
                "Range of real 2015-2025 seasons (age: 2016-2025)"],
               loc="lower center", ncols=3, frameon=False)
    _title(fig, "League health over ten simulated years",
           f"{report['n_sims']:,} ten-year simulations. Axes do not start at zero.")
    fig.subplots_adjust(left=0.05, right=0.98, top=0.87, bottom=0.12, hspace=0.32,
                        wspace=0.12)
    return fig


def movers(report, count):
    """[(team, change in mean wins from 2027 to 2029)]: risers, then fallers."""
    teams = report["teams"]
    change = {c: teams["2029"][c]["wins"]["mean"] - teams["2027"][c]["wins"]["mean"]
              for c in teams["2027"]}
    order = sorted(change, key=lambda c: -change[c])
    return [(c, change[c]) for c in order[:count] + order[-count:]]


def trajectory_chart(report):
    rows = movers(report, MOVERS)[::-1]
    teams = report["teams"]
    fig, axis = plt.subplots(figsize=(10, 6.5))
    reach = max(abs(change) for _, change in rows)
    for y, (code, change) in enumerate(rows):
        axis.barh(y, change, height=0.6, color=BLUE if change > 0 else ORANGE)
        axis.annotate(f"{change:+.1f}", (change, y), (5 if change > 0 else -5, 0),
                      textcoords="offset points", va="center",
                      ha="left" if change > 0 else "right", color=INK, weight="bold")
        before, after = teams["2027"][code], teams["2029"][code]
        cells = (f"{before['wins']['mean']:.1f} to {after['wins']['mean']:.1f}",
                 f"{before['avg_starting_qb_age']:.0f}",
                 f"{after['avg_qb_value'] - before['avg_qb_value']:+.2f}",
                 f"{after['avg_lineup_value'] - before['avg_lineup_value']:+.2f}")
        for x, text in zip((1.65, 2.1, 2.5, 3.05), cells):
            axis.text(x * reach, y, text, ha="center", va="center", color=INK)
    for x, text in zip((1.65, 2.1, 2.5, 3.05), (
            "Mean wins", "QB age\n2027", "Change in\nQB value", "Change in other\nstarters' value")):
        axis.text(x * reach, len(rows) - 0.3, text, ha="center", va="bottom", color=MUTED)
    axis.axhline(MOVERS - 0.5, color=GRID, lw=1)
    axis.plot([0, 0], [-0.5, len(rows) - 0.5], color=MUTED, lw=1)
    axis.set_yticks(range(len(rows)), [code for code, _ in rows], color=INK)
    axis.set_xticks([])
    axis.set_xlim(-1.3 * reach, 3.35 * reach)
    axis.set_ylim(-0.6, len(rows) + 0.7)
    axis.tick_params(length=0)
    axis.spines[["left", "bottom"]].set_visible(False)
    _title(fig, "Biggest risers and fallers, 2027 to 2029",
           f"Change in mean projected wins. {sample_note(report)}.")
    fig.subplots_adjust(left=0.06, right=0.98, top=0.9, bottom=0.03)
    return fig


def impact_chart(report):
    """Wins between the good and the bad version of each factor."""
    rows = sorted(report["factors"].items(), key=lambda item: item[1]["wins"])
    fixed = ("Owner", "GM", "Coach")
    fig, axis = plt.subplots(figsize=(10, 5.6))
    for y, (name, result) in enumerate(rows):
        axis.barh(y, result["wins"], height=0.6,
                  color=ORANGE if name.startswith(fixed) else BLUE)
        error = 1.96 * result["standard_error"]
        axis.plot([result["wins"] - error, result["wins"] + error], [y, y],
                  color=INK, lw=1.2)
        axis.annotate(f"{result['wins']:.1f}", (max(result["wins"] + error, 0), y),
                      (6, 0), textcoords="offset points", va="center", color=INK,
                      weight="bold")
    axis.set_yticks(range(len(rows)), [name for name, _ in rows], color=INK)
    axis.set_xlabel("Wins per 17-game season")
    axis.grid(axis="x", color=GRID)
    axis.tick_params(length=0)
    axis.spines[["left", "bottom"]].set_visible(False)
    fig.legend([plt.Rectangle((0, 0), 1, 1, color=c) for c in (BLUE, ORANGE)],
               ["Players", "Owner, GM and coach"], loc="lower right",
               bbox_to_anchor=(0.97, 0.16), frameon=False)
    _title(fig, "What each factor is worth",
           "Wins gained from the bad to the good version of each. Lines: 95% intervals.")
    fig.subplots_adjust(left=0.33, right=0.96, top=0.86, bottom=0.11)
    return fig


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--forecast", type=Path, default=FORECAST)
    parser.add_argument("--drift", type=Path, default=DRIFT)
    parser.add_argument("--impact", type=Path, default=IMPACT)
    parser.add_argument("--output", type=Path, default=REPORTS)
    args = parser.parse_args(argv)
    forecast, drift, impact = (json.loads(path.read_text(encoding="utf-8"))
                               for path in (args.forecast, args.drift, args.impact))
    args.output.mkdir(parents=True, exist_ok=True)
    for name, figure in (("win_distributions_2027", win_chart(forecast)),
                         ("super_bowl_odds_2027_2029", title_odds_chart(forecast)),
                         ("drift_10yr_health", drift_chart(drift)),
                         ("franchise_trajectories_3yr", trajectory_chart(forecast)),
                         ("factor_impact", impact_chart(impact))):
        figure.savefig(args.output / f"{name}.png", facecolor="white")
        plt.close(figure)
        print(f"-> {args.output / name}.png")


if __name__ == "__main__":
    main()
