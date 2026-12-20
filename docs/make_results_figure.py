"""Draw docs/results.png from the baseline results in the README.

The numbers are the README's "ML Baseline" tables: held-out accuracy of the
random forest, mean of seeds 0-4, 2,000 rows each. Re-run `python main.py
baseline` to reproduce them, update the numbers below, then run:

    pip install matplotlib
    python docs/make_results_figure.py
"""

from pathlib import Path

import matplotlib.pyplot as plt

# Default data (--signal 1.0): accuracy by the inputs the model sees.
FEATURE_SETS = [
    ("Error codes only", 42),
    ("Operator notes only", 56),
    ("Sensors only", 75),
    ("Sensors + codes", 77),
    ("Sensors + notes", 81),
    ("Sensors + codes + notes\n(same inputs as the LLM)", 83),
]
MAJORITY_GUESS = 20

# Accuracy as the fault signal in the sensors gets weaker.
SIGNAL = [0.0, 0.1, 0.2, 0.3, 0.5, 1.0]
BY_SIGNAL = {
    "Sensors + codes + notes": [65, 66, 70, 71, 78, 83],
    "Sensors + notes": [58, 58, 64, 67, 75, 81],
    "Sensors + codes": [41, 45, 54, 57, 71, 77],
    "Sensors only": [17, 25, 40, 49, 65, 75],
}

BLUE, ORANGE, AQUA, VIOLET = "#257de0", "#f47230", "#00b894", "#6a4ce2"
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"


def _style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=10, length=0)


OUTPUT = Path(__file__).with_name("results.png")


def main(out: Path = OUTPUT) -> None:
    plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": TEXT})
    fig, (left, right) = plt.subplots(
        1, 2, figsize=(12, 4.6), gridspec_kw={"width_ratios": [1.05, 1]}
    )

    # Left: which inputs carry the signal.
    names = [n for n, _ in FEATURE_SETS]
    values = [v for _, v in FEATURE_SETS]
    colors = ["#a9c9ef"] * (len(values) - 1) + [BLUE]
    bars = left.barh(names, values, color=colors, height=0.62)
    for bar, value in zip(bars, values, strict=True):
        left.text(value + 1.2, bar.get_y() + bar.get_height() / 2, f"{value}%", va="center")
    left.axvline(MAJORITY_GUESS, color=MUTED, linestyle=(0, (3, 3)), linewidth=1)
    left.text(
        MAJORITY_GUESS + 1,
        -0.75,
        f"majority guess {MAJORITY_GUESS}%",
        color=MUTED,
        fontsize=9,
    )
    left.set_xlim(0, 100)
    left.set_ylim(-0.9, len(values) - 0.5)
    left.set_xlabel("Held-out accuracy (%)", color=MUTED)
    left.set_title("What each input is worth (default data)", loc="left", fontsize=12)
    left.xaxis.grid(True, color=GRID, linewidth=0.8)
    left.set_axisbelow(True)
    _style(left)

    # Right: how accuracy falls as the sensor signal weakens.
    for (name, ys), color in zip(BY_SIGNAL.items(), (BLUE, AQUA, ORANGE, VIOLET), strict=True):
        right.plot(SIGNAL, ys, color=color, linewidth=2, marker="o", markersize=5, label=name)
    right.set_xlim(-0.02, 1.02)
    right.set_ylim(0, 100)
    right.set_xlabel("Fault signal in the sensors (--signal)", color=MUTED)
    right.set_ylabel("Held-out accuracy (%)", color=MUTED)
    right.set_title("Notes keep the model useful when sensors fade", loc="left", fontsize=12)
    right.yaxis.grid(True, color=GRID, linewidth=0.8)
    right.legend(frameon=False, loc="lower right", fontsize=9)
    _style(right)

    fig.text(
        0.01,
        0.005,
        "Random forest, chronological 70/30 split, mean of 5 seeds, 2,000 synthetic log rows each.",
        color=MUTED,
        fontsize=8.5,
    )
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(out, dpi=160, facecolor="white")
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
