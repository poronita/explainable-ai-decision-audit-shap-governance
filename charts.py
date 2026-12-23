"""Draws the two figures used in the README.  Usage: python charts.py"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from audit import FEATURES, build_records, make_districts, train

OUT = Path(__file__).parent / "docs"
OUT.mkdir(exist_ok=True)


def bars(names, values, colours, title, path):
    fig, ax = plt.subplots(figsize=(9, 4.2))
    ax.barh(names, values, color=colours, height=0.6)
    ax.invert_yaxis()
    ax.axvline(0, color="#888", lw=1)
    ax.set_title(title, loc="left", fontsize=12, fontweight="bold")
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.tick_params(length=0)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


data = make_districts(700, seed=1)
records = build_records(train(data), data, make_districts(60, seed=3))
names = list(FEATURES)

mean = [np.mean([abs(r["contributions"][f]) for r in records]) for f in names]
order = np.argsort(mean)[::-1]
bars([FEATURES[names[i]] for i in order], [mean[i] for i in order], "#2a78d6",
     "What moves the score across 60 districts (points, average)", OUT / "drivers.png")

one = records[0]["contributions"]
ranked = sorted(one, key=lambda f: -abs(one[f]))
bars([FEATURES[f] for f in ranked], [one[f] for f in ranked],
     ["#d9534f" if one[f] > 0 else "#2a78d6" for f in ranked],
     f"Why {records[0]['district']} scored {records[0]['score']}: red raises, blue lowers",
     OUT / "one-decision.png")
