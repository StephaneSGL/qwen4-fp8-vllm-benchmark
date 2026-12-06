"""Draw both routing figures from the recorded estimates and confidence intervals."""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np


FIGURES = Path(__file__).resolve().parent
RESULTS = FIGURES.parent / "data" / "resultats-routage.json"


def draw_horizons(data):
    horizons = sorted(map(int, data))
    methods = [
        ("lexical_plus_route", "Last token and routes", "#1b6771", "o", "-"),
        ("lexical", "Last token", "#b4641c", "s", "--"),
        ("route_transition", "Expert transitions", "#7657a5", "D", "-."),
        ("global", "Overall frequency", "#536377", "^", ":"),
    ]
    fig, ax = plt.subplots(figsize=(7.3, 3.85), layout="constrained")
    for key, label, color, marker, linestyle in methods:
        recall = [data[str(h)][key] for h in horizons]
        ax.plot(horizons, recall, label=label, color=color, marker=marker,
                linestyle=linestyle, linewidth=1.8, markersize=4.5)
    ax.set_xscale("log", base=2)
    ax.set_xticks(horizons, labels=[str(h) for h in horizons])
    ax.set_ylim(0, 0.55)
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.set_title("Predicting the eight experts for a future token", loc="left",
                 fontsize=14, pad=10, fontweight="bold")
    ax.set_xlabel("Tokens ahead")
    ax.set_ylabel("Recall of active experts")
    ax.grid(axis="y", alpha=.22)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="lower center", ncol=2, fontsize=8.5, frameon=False)
    fig.savefig(FIGURES / "horizons-experts.png", dpi=180)
    plt.close(fig)


def draw_pairs(data):
    methods = [
        ("generateur", "Solution generator"),
        ("temoin", "Text, lengths and generator"),
        ("routes", "Router only"),
        ("temoin_routes", "Text, lengths, generator and router"),
    ]
    fig, ax = plt.subplots(figsize=(9.2, 4.5), layout="constrained")
    positions = np.arange(len(methods))[::-1]
    ax.axvline(.5, color="#707e87", linestyle=":", linewidth=1.2)
    for phase, label, color, marker, offset in [
        ("avant", "Before the step", "#216078", "o", .13),
        ("apres", "After reading the step", "#a24b23", "s", -.13),
    ]:
        points = [data[phase][key] for key, _ in methods]
        score = np.array([p["concordance"] for p in points])
        bounds = np.array([p["IC95_concordance"] for p in points])
        ax.errorbar(score, positions + offset,
                    xerr=np.array([score - bounds[:, 0], bounds[:, 1] - score]),
                    fmt=marker, label=label, color=color, elinewidth=1.4,
                    capsize=3, markersize=6)
    ax.set_yticks(positions, labels=[label for _, label in methods])
    ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.set_xlabel("Pairs in which the probe ranks the incorrect solution higher")
    fig.suptitle("Identifying the solution with the first error", x=.01, ha="left",
                 weight="bold", fontsize=15)
    ax.set_title("ProcessBench  |  200 paired problems  |  95% intervals  |  half credit for ties",
                 loc="left", fontsize=10, color="#3e505b", pad=8)
    ax.margins(x=.1, y=.23)
    ax.grid(axis="x", alpha=.19)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.legend(loc="lower right", frameon=False, ncol=2, fontsize=9)
    fig.savefig(FIGURES / "paires-maths.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    results = json.loads(RESULTS.read_text(encoding="utf-8"))
    draw_horizons(results["horizons"])
    draw_pairs(results["processbench"])
