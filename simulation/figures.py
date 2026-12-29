"""Draw the simulation figures of the paper from the files in ``results``.

python simulation/figures.py [matched] [general] [cases] [--output DIR]
"""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from run import CASES_FILE, PRIMARY_SIZE, REPRESENTATIVE, RESULTS, SAMPLE_SIZES
from settings import MatchedSetting

TEAL, GREEN, YELLOW, ORANGE, CORAL = "#299D8F", "#8AB07C", "#E7C66B", "#F3A361", "#E66D50"
INK, MUTED, GRID, CREAM, UNSELECTED = "#22313A", "#5F6E76", "#E6EAEC", "#FAF3E3", "#F1F3F3"
FIGURES = Path(__file__).resolve().parent / "figures"
REGION_NAMES = ("NCR/NET", "Edema", "Enhancing")
STATES, GENES = MatchedSetting.states, MatchedSetting.genes
RANDOM = REPRESENTATIVE.replace("Top", "Random")

STYLE = {
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
    "font.size": 8,
    "axes.edgecolor": MUTED,
    "axes.linewidth": 0.7,
    "text.color": INK,
    "axes.labelcolor": INK,
    "xtick.color": INK,
    "ytick.color": INK,
    "pdf.fonttype": 42,
    "axes.spines.top": False,
    "axes.spines.right": False,
}

# color, marker, line style
MODEL_STYLE = {
    "Oracle": (MUTED, "", ":"),
    "Concat LR": (ORANGE, "D", "-"),
    "Neural concat": (YELLOW, "^", "-"),
    "Random": (GREEN, "s", "-"),
    "All (Softmax)": (TEAL, "o", "-"),
    "Top": (CORAL, "o", "-"),
    "Top warm start": (CORAL, "o", "--"),
}


class Results:
    """Mean and 95% confidence interval over repetitions for every condition and model."""

    def __init__(self, directory: Path, study: str):
        self.rows = defaultdict(list)
        for path in sorted(directory.glob(f"{study}_n*.csv")):
            with path.open(newline="") as handle:
                for row in csv.DictReader(handle):
                    self.rows[int(row["n"]), float(row["rho"]), row["model"]].append(row)

    def series(self, column: str, conditions) -> tuple[np.ndarray, np.ndarray]:
        values = [np.array([float(row[column]) for row in self.rows[c]]) for c in conditions]
        mean = np.array([v.mean() for v in values])
        return mean, np.array([1.96 * v.std(ddof=1) / np.sqrt(len(v)) for v in values])


def _style(model: str) -> dict:
    """Line style of a model; the k in names such as "Top-5 warm start" is ignored."""
    family, _, rest = model.partition("-")
    key = model if model in MODEL_STYLE else family + (" warm start" if "warm start" in rest else "")
    color, marker, line = MODEL_STYLE[key]
    return {
        "color": color,
        "marker": marker,
        "ls": line,
        "lw": 1.8 if key == "Top" else 1.3,
        "ms": 5,
        "mfc": "white" if key == "Top warm start" else color,
        "mec": INK,
        "mew": 0.6,
    }


def _plot(ax, x, series, model: str) -> None:
    ax.errorbar(x, *series, ecolor=INK, elinewidth=0.6, **_style(model))


def _sample_size_axis(ax) -> None:
    ax.set_xscale("log")
    ax.set_xticks(SAMPLE_SIZES, [str(n) if n < 1000 else f"{n // 1000}k" for n in SAMPLE_SIZES])
    ax.minorticks_off()
    ax.set_xlabel("Training patients N (log scale)")


def _label_panels(axes, titles, ylabels) -> None:
    for ax, title, ylabel in zip(axes, titles, ylabels):
        ax.set_title(title, fontsize=8, fontweight="bold", loc="left")
        ax.set_ylabel(ylabel)
        ax.yaxis.grid(True, color=GRID, lw=0.7)
        ax.set_axisbelow(True)


def _legend(fig, labels: dict[str, str]) -> None:
    fig.legend(
        [Line2D([], [], **_style(model)) for model in labels],
        list(labels.values()),
        loc="upper center",
        bbox_to_anchor=(0.5, 1.1),
        ncol=7,
        frameon=False,
        fontsize=7,
        handletextpad=0.4,
        columnspacing=1.2,
    )


def draw_matched(results: Path) -> plt.Figure:
    """Section 4: prediction, recovery, and support size in the matched setting."""
    data = Results(results, "matched")
    labels = {
        "Oracle": "Oracle",
        "Concat LR": "Concat LR",
        "Neural concat": "Neural concat",
        RANDOM: "Random-k",
        "All (Softmax)": "All (Softmax)",
        REPRESENTATIVE: "Top-k",
        f"{REPRESENTATIVE} warm start": "Top-k, warm start",
    }
    fig, axes = plt.subplots(1, 3, figsize=(7.1, 2.55), gridspec_kw={"wspace": 0.42})
    for model in labels:
        sizes = [n for n in SAMPLE_SIZES if (n, 1.0, model) in data.rows]
        conditions = [(n, 1.0, model) for n in sizes]
        _plot(axes[0], sizes, data.series("auc", conditions), model)
        if model not in ("Oracle", "Concat LR", "Neural concat"):
            _plot(axes[1], sizes, data.series("precision", conditions), model)
    for ax in axes[:2]:
        _sample_size_axis(ax)
    axes[1].axhline(1 / GENES, color=MUTED, lw=0.9, ls=":")
    axes[1].set_ylim(0, 1)

    for model in ("Oracle", "Concat LR", "Neural concat"):
        style = _style(model)
        axes[2].axhline(
            data.series("auc", [(PRIMARY_SIZE, 1.0, model)])[0][0], color=style["color"], ls=style["ls"], lw=1.3
        )
    for name, sizes in (("Random-{}", (5, 40)), ("Top-{}", (5, 10, 20, 40)), ("Top-{} warm start", (5, 40))):
        series = data.series("auc", [(PRIMARY_SIZE, 1.0, name.format(k)) for k in sizes])
        _plot(axes[2], sizes, series, name.format(5))
    _plot(axes[2], [GENES], data.series("auc", [(PRIMARY_SIZE, 1.0, "All (Softmax)")]), "All (Softmax)")
    axes[2].set_xscale("log")
    axes[2].set_xticks([5, 10, 20, 40, GENES], ["5", "10", "20", "40", str(GENES)])
    axes[2].minorticks_off()
    axes[2].set_xlabel("Genes kept per region k (log scale)")
    _label_panels(
        axes,
        ("a  Prediction", "b  Recovery of the true gene", "c  Support size, N = 4,000"),
        ("Test AUC", "Precision@1 of the weights", "Test AUC"),
    )
    _legend(fig, labels)
    return fig


def draw_general(results: Path) -> plt.Figure:
    """Appendix A: prediction, recovery, and signal type in the general setting."""
    data = Results(results, "general")
    predicted = ("Oracle", "Concat LR", "Neural concat", "Random-2", "All (Softmax)", "Top-2")
    fig, axes = plt.subplots(
        1, 3, figsize=(7.1, 2.55), gridspec_kw={"wspace": 0.42, "width_ratios": [1.15, 1.15, 0.95]}
    )
    for model in predicted:
        _plot(axes[0], SAMPLE_SIZES, data.series("auc", [(n, 1.0, model) for n in SAMPLE_SIZES]), model)
        shares = (0.0, 0.5, 1.0)
        _plot(axes[2], shares, data.series("auc", [(4000, rho, model) for rho in shares]), model)
    for model in ("All (Softmax)", "Top-2", "Top-2 warm start", "Random-2"):
        _plot(axes[1], SAMPLE_SIZES, data.series("precision", [(n, 1.0, model) for n in SAMPLE_SIZES]), model)
    for ax in axes[:2]:
        _sample_size_axis(ax)
    axes[1].axhline(2 / 40, color=MUTED, lw=0.9, ls=":")
    axes[1].set_ylim(0, 1)
    axes[2].set_yticks([0.78, 0.82, 0.86, 0.90])
    axes[2].yaxis.set_major_formatter("{x:.2f}")
    axes[2].set_xticks([0, 0.5, 1], ["0\nadditive", ".5", "1\ninteraction"])
    axes[2].set_xlabel("Interaction share ρ", labelpad=1)
    _label_panels(
        axes,
        ("a  Prediction, interactions only", "b  Recovery of true genes", "c  Signal type, N = 4,000"),
        ("Test AUC", "Precision@2 of the weights", "Test AUC"),
    )
    _legend(fig, {model: model for model in (*predicted, "Top-2 warm start")})
    return fig


def pick_cases(results: Path) -> list[dict]:
    """The success and the failure case of ``run.py retrain``, each with one test patient chosen by a fixed rule.

    Success: the first correctly classified patient whose true gene has the largest weight in all three
    regions. Failure: the first misclassified patient without a selected true gene.
    """
    maps = np.load(results / CASES_FILE)
    cases = []
    for name in ("success", "failure"):
        weights, truth = maps[f"{name}_alpha"].astype(float), maps[f"{name}_truth"]
        logit, label = maps[f"{name}_logit"].astype(float), maps[f"{name}_y"]
        correct = (logit > 0) == (label > 0.5)
        selected = ((weights > 0) & truth).any(-1)  # (patients, regions): the true gene is in the support
        first = np.take_along_axis(truth, weights.argmax(-1)[..., None], -1)[..., 0]
        eligible = correct & first.all(1) if name == "success" else ~correct & ~selected.any(1)
        patient = int(np.flatnonzero(eligible)[0])

        relevant = maps[f"{name}_active"]  # the relevant gene of each image state
        gene_order = [*relevant, *(g for g in range(GENES) if g not in relevant)]
        weights = weights[:, :, gene_order]
        state = (truth.argmax(-1)[..., None] == relevant).argmax(-1)  # (patients, regions)
        cases.append(
            {
                "repetition": int(maps[f"{name}_rep"]),
                "patient": patient,
                "mean_weight": np.array([weights[state == s].mean(0) for s in range(STATES)]),
                "weights": weights[patient],
                "label": int(label[patient]),
                "probability": 1 / (1 + np.exp(-logit[patient])),
                "state": state[patient],
            }
        )
    return cases


def draw_cases(results: Path) -> plt.Figure:
    """Case study: mean attention weight by image state, and the weights of one patient."""
    diverging = LinearSegmentedColormap.from_list("mean weight", [TEAL, CREAM, CORAL])
    sequential = LinearSegmentedColormap.from_list("weight", ["#F6C9BC", CORAL])
    titles = ("a  Success case", "b  Failure case")
    outcomes = ("all three true genes ranked first", "no true gene selected")
    fig = plt.figure(figsize=(7.1, 3.35))

    def outline(ax, x, y):
        box = Rectangle((x - 0.5, y - 0.5), 1, 1, fc="none", ec=INK, lw=1.3, zorder=5, clip_on=False)
        ax.add_patch(box)

    for column, case in enumerate(pick_cases(results)):
        left = 0.125 + column * 0.455
        upper = fig.add_axes([left, 0.5, 0.395, 0.41])
        lower = fig.add_axes([left, 0.12, 0.395, 0.185])

        relevant, others = case["mean_weight"][:, :STATES], case["mean_weight"][:, STATES:]
        table = np.c_[relevant, np.full(STATES, np.nan), others.max(1), others.mean(1)]
        norm = TwoSlopeNorm(1 / GENES, 0, 1)
        upper.imshow(table, cmap=diverging, norm=norm, aspect="auto", interpolation="nearest")
        for (row, gene), value in np.ndenumerate(table):
            if not np.isnan(value):
                upper.text(gene, row, f"{100 * value:.0f}", ha="center", va="center", fontsize=6.8)
        for s in range(STATES):
            outline(upper, s, s)
        upper.set_title(titles[column], fontsize=8.5, fontweight="bold", loc="left", pad=5)
        state_names = [f"image state {s + 1}" for s in range(STATES)]
        upper.set_yticks(range(STATES), state_names if column == 0 else [""] * STATES, fontsize=6.8)
        gene_names = [f"gene {s + 1}" for s in range(STATES)]
        upper.set_xticks(
            [*range(STATES), STATES + 1, STATES + 2], [*gene_names, "others\n(max)", "others\n(mean)"], fontsize=6.2
        )

        weights = case["weights"]
        largest_others = -np.sort(-weights[:, STATES:], 1)[:, :8]
        weights = np.c_[weights[:, :STATES], largest_others]
        lower.set_facecolor(UNSELECTED)
        shown = np.where(weights > 0, np.sqrt(weights), np.nan)
        lower.imshow(shown, cmap=sequential, vmin=0, vmax=1, aspect="auto", interpolation="nearest")
        lower.axvline(STATES - 0.5, color="white", lw=3, zorder=1)
        for boundary in np.arange(0.5, weights.shape[1] - 1):
            lower.axvline(boundary, color="white", lw=0.6)
        for region, state in enumerate(case["state"]):
            outline(lower, state, region)
            for gene in np.flatnonzero(weights[region] > 0.005):
                percent = f"{100 * weights[region, gene]:.0f}"
                lower.text(gene, region, percent, ha="center", va="center", fontsize=6)
        label, predicted = ("positive" if v else "negative" for v in (case["label"], case["probability"] > 0.5))
        lower.set_title(
            f"One patient: {outcomes[column]}\nlabel {label}, predicted {predicted} (p = {case['probability']:.2f})",
            fontsize=7,
            loc="left",
            pad=3,
        )
        names = [f"state {s + 1}" for s in case["state"]]
        if column == 0:
            names = [f"{region}, {name}" for region, name in zip(REGION_NAMES, names)]
        lower.set_yticks(range(len(names)), names, fontsize=6.8)
        lower.set_xticks([2.5, 9.5], ["genes 1 to 6", "other genes, largest weights first"], fontsize=6.8)
        for ax in (upper, lower):
            ax.tick_params(length=0)
            ax.spines[:].set_visible(False)

    note = "Upper panels: mean attention weight (%) of a gene for regions in the given image state; "
    fig.text(0.125, 0.985, f"{note}equal weights would give {100 / GENES:.1f}%", fontsize=7, color=MUTED, va="bottom")
    fig.legend(
        [
            Rectangle((0, 0), 1, 1, fc="none", ec=INK, lw=1.3),
            Rectangle((0, 0), 1, 1, fc=CORAL),
            Rectangle((0, 0), 1, 1, fc=UNSELECTED, ec="#C9D0D3", lw=0.5),
        ],
        ["true gene for this image state", "selected by the model, with weight in %", "not selected"],
        loc="lower center",
        bbox_to_anchor=(0.53, -0.03),
        ncol=3,
        frameon=False,
        fontsize=7,
    )
    return fig


DRAW = {"matched": draw_matched, "general": draw_general, "cases": draw_cases}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("names", nargs="*", metavar="figure", help="matched, general, cases; default: all")
    parser.add_argument("--results", type=Path, default=RESULTS)
    parser.add_argument("--output", type=Path, default=FIGURES)
    args = parser.parse_args()
    if unknown := set(args.names) - set(DRAW):
        parser.error(f"unknown figure: {', '.join(sorted(unknown))}")
    plt.rcParams.update(STYLE)
    args.output.mkdir(parents=True, exist_ok=True)
    for name in args.names or DRAW:
        fig = DRAW[name](args.results)
        for suffix, dpi in (("pdf", None), ("png", 300)):
            path = args.output / f"simulation_{name}.{suffix}"
            fig.savefig(path, dpi=dpi or "figure", bbox_inches="tight", pad_inches=0.03)
        plt.close(fig)


if __name__ == "__main__":
    main()
