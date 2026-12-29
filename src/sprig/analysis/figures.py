"""Generate publication-ready figures for the SPRIG manuscript from experiment CSV outputs."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from scipy.stats import mannwhitneyu
from sklearn.metrics import roc_auc_score

from .uncertainty import load_mc_predictions

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

TEAL, GREEN, YELLOW, ORANGE, CORAL = "#299D8F", "#8AB07C", "#E7C66B", "#F3A361", "#E66D50"
INK, MUTED, GRID, DARK_TEAL = "#22313A", "#5F6E76", "#E6EAEC", "#1F7A6F"

DISPLAY_NAMES = {
    "sprig_top5": "SPRIG Top-5",
    "sprig_top5_warm_start": "SPRIG Top-5 (warm start)",
    "sprig_top10": "Top-10",
    "sprig_top20": "Top-20",
    "sprig_top40": "Top-40",
    "sprig_top40_warm_start": "Top-40 (warm start)",
    "sprig_all": "SPRIG All (Softmax)",
    "sprig_entmax15": "SPRIG Entmax-1.5",
    "sprig_sparsemax": "SPRIG Sparsemax",
    "sprig_adaptive_0p01": "SPRIG Adaptive sigmoid",
    "sprig_no_messages": "No messages (k = 0)",
    "sprig_random5": "Random-5",
    "sprig_all_cut5": "All, cut to 5",
    "hybrid_A": "Hybrid A",
    "hybrid_B": "Hybrid B",
    "anchor": "Anchor",
    "hgt_complete": "HGT (complete)",
    "hgt_selected": "HGT (selected edges, weighted)",
    "simple_concat_lr": "Simple Concat LR",
    "mri_only_lr": "MRI-only LR",
    "genomic_only_lr": "Genomic-only LR",
}

ALIASES = {
    "Top-5 warm start": "SPRIG Top-5 (warm start)",
    "Top-5, warm start": "SPRIG Top-5 (warm start)",
    "k = 0": "No messages (k = 0)",
    "All cut to 5": "All, cut to 5",
    "All cut to 40": "All, cut to 40",
}


def _apply_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
            "font.size": 8,
            "axes.edgecolor": MUTED,
            "axes.linewidth": 0.75,
            "text.color": INK,
            "axes.labelcolor": INK,
            "xtick.color": INK,
            "ytick.color": INK,
            "pdf.fonttype": 42,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )


def _normalize_perf(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    if "model" not in out.columns and "experiment" in out.columns:
        out = out.rename(columns={"experiment": "model"})
    out["model"] = out["model"].map(lambda m: ALIASES.get(DISPLAY_NAMES.get(m, m), DISPLAY_NAMES.get(m, m)))
    return out.set_index("model")


def _save(fig, output: Path, stem: str) -> None:
    output.mkdir(parents=True, exist_ok=True)
    fig.savefig(output / f"{stem}.pdf", bbox_inches="tight", pad_inches=0.06)
    fig.savefig(output / f"{stem}.png", dpi=300, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)


def plot_brats_main(perf_df: pd.DataFrame, output: Path) -> Path:
    """Fig. 4: Discrimination vs. calibration Pareto plot and operational classification metrics."""
    _apply_style()
    bp = _normalize_perf(perf_df)
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(8.1, 3.75), gridspec_kw=dict(width_ratios=[1.18, 1.0], wspace=0.36)
    )

    ax1.axvspan(0.094, 0.112, ymin=0.69, ymax=1.0, color=TEAL, alpha=0.09, zorder=0)
    ax1.text(0.0952, 0.929, "Optimal", fontsize=6.4, color=DARK_TEAL, fontweight="bold", va="top")

    markers = [
        ("SPRIG All (Softmax)", TEAL, "o", 5.8, 3),
        ("SPRIG Sparsemax", TEAL, "o", 5.8, 3),
        ("SPRIG Entmax-1.5", TEAL, "o", 6.0, 3),
        ("SPRIG Adaptive sigmoid", TEAL, "o", 5.8, 3),
        ("Genomic-only LR", GREEN, "s", 6.5, 4),
        ("MRI-only LR", GREEN, "s", 6.5, 4),
        ("Hybrid A", YELLOW, "^", 6.8, 4),
        ("Hybrid B", YELLOW, "^", 6.8, 4),
        ("Anchor", YELLOW, "^", 6.8, 4),
        ("HGT (complete)", ORANGE, "D", 6.2, 4),
        ("HGT (selected edges, weighted)", ORANGE, "D", 6.2, 4),
        ("SPRIG Top-5", CORAL, "o", 8.2, 6),
        ("SPRIG Top-5 (warm start)", CORAL, "P", 8.8, 6),
    ]
    for key, col, mk, ms, z in markers:
        if key in bp.index:
            ax1.plot(
                bp.loc[key, "brier"],
                bp.loc[key, "ensemble_auc"],
                marker=mk,
                ms=ms,
                mfc=col,
                mec=INK,
                mew=0.8 if z >= 6 else 0.6,
                zorder=z,
            )

    annots = [
        ("SPRIG Top-5", "SPRIG Top-5", (0.128, 0.916), "left", True, CORAL),
        ("Genomic-only LR", "Genomic LR", (0.148, 0.884), "left", False, INK),
        ("SPRIG Top-5 (warm start)", "SPRIG Top-5 (WS)", (0.124, 0.854), "left", True, CORAL),
        ("MRI-only LR", "MRI LR", (0.203, 0.834), "center", False, INK),
        ("Hybrid A", "Hybrid A", (0.156, 0.829), "left", False, INK),
        ("Hybrid B", "Hybrid B", (0.165, 0.806), "left", False, INK),
        ("Anchor", "Anchor", (0.132, 0.798), "right", False, INK),
        ("HGT (complete)", "HGT (complete)", (0.156, 0.747), "right", False, INK),
        ("HGT (selected edges, weighted)", "HGT (selected)", (0.181, 0.715), "center", False, INK),
    ]
    for key, txt, xy_txt, ha, bold, col in annots:
        if key not in bp.index:
            continue
        x, y = float(bp.loc[key, "brier"]), float(bp.loc[key, "ensemble_auc"])
        label = f"{txt} ({x:.3f}, {y:.3f})" if bold else txt
        ap = (
            dict(arrowstyle="->", color=col, lw=0.75, shrinkA=1, shrinkB=4)
            if key in ("SPRIG Top-5", "SPRIG Top-5 (warm start)", "Genomic-only LR")
            else None
        )
        ax1.annotate(
            label,
            (x, y),
            xytext=xy_txt,
            fontsize=6.2,
            fontweight="bold" if bold else "normal",
            color=INK,
            ha=ha,
            va="center",
            arrowprops=ap,
        )

    ax1.set_xlim(0.094, 0.214)
    ax1.set_ylim(0.703, 0.936)
    ax1.set_xlabel("Brier score (lower = better calibration)")
    ax1.set_ylabel("Patient-level Ensemble AUC")
    ax1.grid(True, color=GRID, lw=0.7)
    ax1.set_axisbelow(True)
    ax1.set_title("(a)", loc="left", fontsize=9, fontweight="bold", color=TEAL, pad=28)
    ax1.text(
        0.085, 1.125, "Discrimination vs. calibration (BraTS)", transform=ax1.transAxes,
        fontsize=8.2, fontweight="bold", color=INK, va="bottom",
    )
    leg_a = [
        Line2D([], [], marker="o", ls="", mfc=CORAL, mec=INK, ms=5.8, label="SPRIG Top-5"),
        Line2D([], [], marker="P", ls="", mfc=CORAL, mec=INK, ms=6.2, label="SPRIG Top-5 (WS)"),
        Line2D([], [], marker="o", ls="", mfc=TEAL, mec=INK, ms=5.2, label="SPRIG variants"),
        Line2D([], [], marker="^", ls="", mfc=YELLOW, mec=INK, ms=5.4, label="Anchor / Hybrid"),
        Line2D([], [], marker="D", ls="", mfc=ORANGE, mec=INK, ms=5.2, label="HGT"),
        Line2D([], [], marker="s", ls="", mfc=GREEN, mec=INK, ms=5.2, label="Unimodal LR"),
    ]
    ax1.legend(
        handles=leg_a, loc="lower left", bbox_to_anchor=(-0.01, 1.005), frameon=False,
        fontsize=5.8, ncol=3, handletextpad=0.2, columnspacing=0.6,
    )

    models_b = [
        (k, lbl)
        for k, lbl in [
            ("SPRIG Top-5 (warm start)", "SPRIG Top-5\n(warm start)"),
            ("SPRIG Top-5", "SPRIG Top-5"),
            ("SPRIG All (Softmax)", "SPRIG All\n(Softmax)"),
            ("Hybrid B", "Hybrid B"),
            ("Hybrid A", "Hybrid A"),
            ("Anchor", "Anchor"),
            ("HGT (complete)", "HGT\n(complete)"),
        ]
        if k in bp.index
    ]
    y_pos = np.arange(len(models_b))
    h = 0.255
    acc = [float(bp.loc[k, "accuracy_mean"]) for k, _ in models_b]
    f1 = [float(bp.loc[k, "f1_mean"]) for k, _ in models_b]
    ba = [float(bp.loc[k, "balanced_accuracy_mean"]) for k, _ in models_b]

    ax2.barh(y_pos - h, f1, height=h, color=CORAL, edgecolor=INK, lw=0.5, label="F1-score")
    ax2.barh(y_pos, acc, height=h, color=TEAL, edgecolor=INK, lw=0.5, label="Accuracy")
    ax2.barh(y_pos + h, ba, height=h, color=YELLOW, edgecolor=INK, lw=0.5, label="Balanced acc.")
    if models_b:
        ax2.axhspan(-0.46, 0.46, color=CORAL, alpha=0.09, zorder=0)
    for idx in range(min(2, len(models_b))):
        ax2.text(f1[idx] + 0.007, y_pos[idx] - h, f"{f1[idx]:.3f}", va="center", fontsize=6.2, fontweight="bold" if idx == 0 else "normal")
        ax2.text(acc[idx] + 0.007, y_pos[idx], f"{acc[idx]:.3f}", va="center", fontsize=6.2, fontweight="bold" if idx == 0 else "normal")
        ax2.text(ba[idx] + 0.007, y_pos[idx] + h, f"{ba[idx]:.3f}", va="center", fontsize=6.2, fontweight="bold" if idx == 0 else "normal")

    ax2.set_yticks(y_pos, [lbl for _, lbl in models_b], fontsize=7.0)
    for idx, tick in enumerate(ax2.get_yticklabels()):
        if idx in (0, 1):
            tick.set_fontweight("bold")
    ax2.invert_yaxis()
    ax2.set_xlim(0.55, 0.995)
    ax2.set_xlabel("Score (5-seed mean)")
    ax2.xaxis.grid(True, color=GRID, lw=0.7)
    ax2.set_axisbelow(True)
    ax2.set_title("(b)", loc="left", fontsize=9, fontweight="bold", color=TEAL, pad=28)
    ax2.text(
        0.095, 1.125, "Classification metrics (BraTS)", transform=ax2.transAxes,
        fontsize=8.2, fontweight="bold", color=INK, va="bottom",
    )
    ax2.legend(
        loc="lower left", bbox_to_anchor=(0.0, 1.005), frameon=False,
        fontsize=6.2, ncol=3, handletextpad=0.3, columnspacing=0.8,
    )

    _save(fig, output, "fig4_brats_main")
    return output / "fig4_brats_main.pdf"


def plot_appendix_performance(perf_df: pd.DataFrame, output: Path) -> Path:
    """Appendix Fig. 4: Comprehensive AUC dot plot with both SPRIG Top-5 & warm start under Proposed."""
    _apply_style()
    bp = _normalize_perf(perf_df)
    groups = {
        "Unimodal reference": (GREEN, "s", ["Genomic-only LR", "MRI-only LR"]),
        "Early-fusion baseline": (ORANGE, "D", ["Simple Concat LR"]),
        "Graph / hybrid": (YELLOW, "^", ["Hybrid B", "Hybrid A", "HGT (complete)", "HGT (selected edges, weighted)", "Anchor"]),
        "SPRIG variant": (TEAL, "o", ["SPRIG Sparsemax", "SPRIG Adaptive sigmoid", "SPRIG Entmax-1.5", "SPRIG All (Softmax)"]),
        "Proposed": (CORAL, "o", ["SPRIG Top-5", "SPRIG Top-5 (warm start)"]),
        "Control": ("#FFFFFF", "o", ["No messages (k = 0)", "Random-5", "All, cut to 5"]),
    }

    fig, ax = plt.subplots(figsize=(6.4, 4.75))
    y, ticks, labels = 0.0, [], []
    for gname, (col, mk, members) in groups.items():
        present = [m for m in members if m in bp.index]
        if not present:
            continue
        present.sort(key=lambda m: -float(bp.loc[m, "auc_mean"]))
        hero = gname == "Proposed"
        for mname in present:
            mean, sd = float(bp.loc[mname, "auc_mean"]), float(bp.loc[mname, "auc_sd"])
            if hero:
                ax.axhspan(y - 0.5, y + 0.5, color=CORAL, alpha=0.13, lw=0)
            ax.plot([mean - sd, mean + sd], [y, y], color=INK, lw=0.9, zorder=2)
            for end in (mean - sd, mean + sd):
                ax.plot([end, end], [y - 0.14, y + 0.14], color=INK, lw=0.9, zorder=2)
            ax.plot(mean, y, mk, ms=8.0 if hero else 6.5, mfc=col, mec=INK, mew=0.75, zorder=3)
            ax.text(0.947, y, f"{mean:.3f} ± {sd:.3f}", va="center", ha="left", fontsize=7.5, fontweight="bold" if hero else "normal")
            ticks.append(y)
            labels.append(mname)
            y += 1.0
        y += 0.45

    ax.set_yticks(ticks, labels)
    ax.tick_params(axis="y", length=0)
    for tick in ax.get_yticklabels():
        if tick.get_text() in ("SPRIG Top-5", "SPRIG Top-5 (warm start)"):
            tick.set_fontweight("bold")
    ax.set_ylim(y - 0.75, -0.7)
    ax.set_xlim(0.68, 0.945)
    ax.set_xlabel("AUC (mean ± SD over five seeds)")
    ax.xaxis.grid(True, color=GRID, lw=0.7)
    ax.set_axisbelow(True)
    ax.text(0.947, -0.95, "mean ± SD", fontsize=7, color=MUTED, ha="left", va="center")
    ax.legend(
        [Line2D([], [], marker=mk, ls="", mfc=c, mec=INK, mew=0.7, ms=6) for c, mk, _ in groups.values()],
        list(groups),
        loc="upper center",
        bbox_to_anchor=(0.42, 1.10),
        ncol=6,
        frameon=False,
        fontsize=7,
        handletextpad=0.1,
        columnspacing=0.8,
    )
    _save(fig, output, "fig4_performance")
    return output / "fig4_performance.pdf"


def plot_warmstart_gains(
    sim_n1000_df: pd.DataFrame,
    perf_main_df: pd.DataFrame,
    perf_loss_df: pd.DataFrame,
    output: Path,
) -> Path:
    """Fig. 6: Simulation N=1,000 warm-start advantage and BraTS cross-protocol robustness."""
    _apply_style()
    bp = _normalize_perf(perf_main_df)
    bl = _normalize_perf(perf_loss_df)
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(8.2, 3.45), gridspec_kw=dict(width_ratios=[1.02, 1.08], wspace=0.28)
    )

    sim_models = [
        ("Top-5 warm start", "SPRIG Top-5 (WS)", CORAL),
        ("All (Softmax), cut to 5", "All, cut to 5", TEAL),
        ("All (Softmax)", "All (Softmax)", GREEN),
        ("Top-5", "Plain Top-5", ORANGE),
        ("Neural concat", "Neural concat", YELLOW),
    ]
    metrics = ["auc", "precision", "recall"]
    x = np.arange(len(metrics))
    w = 0.155
    for idx, (mkey, mlbl, col) in enumerate(sim_models):
        sub = sim_n1000_df[sim_n1000_df["model"] == mkey]
        means, cis = [], []
        for met in metrics:
            if mkey == "All (Softmax)" and met == "recall":
                means.append(np.nan)
                cis.append(0.0)
                continue
            vals = sub[met].dropna().to_numpy()
            if len(vals) == 0:
                means.append(np.nan)
                cis.append(0.0)
            else:
                means.append(float(vals.mean()))
                cis.append(float(1.96 * vals.std(ddof=1) / np.sqrt(len(vals))) if len(vals) > 1 else 0.0)
        offs = x + (idx - 2) * w
        for j in range(len(metrics)):
            if not np.isnan(means[j]):
                ax1.bar(
                    offs[j], means[j], width=w * 0.90, color=col, edgecolor=INK, lw=0.55,
                    yerr=cis[j], capsize=1.8, error_kw=dict(ecolor=INK, elinewidth=0.65),
                    label=mlbl if j == 0 else None, zorder=3,
                )
                if idx == 0:
                    ax1.text(
                        offs[j], means[j] + cis[j] + 0.02,
                        f"{means[j]:.3f}" if j == 0 else f"{means[j] * 100:.1f}%",
                        ha="center", va="bottom", fontsize=6.3, fontweight="bold", color=CORAL,
                    )

    ax1.set_xticks(x, ["Test AUC", "Precision@1", "Recall (at k=5)"], fontsize=7.5)
    ax1.set_ylim(0, 0.96)
    ax1.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8])
    ax1.set_ylabel("Score (mean ± 95% CI)")
    ax1.yaxis.grid(True, color=GRID, lw=0.7)
    ax1.set_axisbelow(True)
    ax1.set_title("(a)", loc="left", fontsize=9, fontweight="bold", color=TEAL, pad=28)
    ax1.text(
        0.088, 1.135, "Simulation (N = 1,000): warm-start advantage", transform=ax1.transAxes,
        fontsize=8.0, fontweight="bold", color=INK, va="bottom",
    )
    ax1.legend(
        loc="lower left", bbox_to_anchor=(-0.02, 1.005), frameon=False,
        fontsize=5.8, ncol=3, columnspacing=0.55, handletextpad=0.25,
    )

    proto_models = [
        (k, lbl)
        for k, lbl in [
            ("SPRIG Top-5 (warm start)", "SPRIG Top-5 (WS)"),
            ("SPRIG Top-5", "SPRIG Top-5"),
            ("SPRIG All (Softmax)", "SPRIG All"),
            ("Hybrid B", "Hybrid B"),
            ("Hybrid A", "Hybrid A"),
            ("No messages (k = 0)", "No msg. (k=0)"),
            ("HGT (complete)", "HGT (complete)"),
        ]
        if k in bp.index and k in bl.index
    ]
    x2 = np.arange(len(proto_models))
    ba_auc = [float(bp.loc[k, "auc_mean"]) for k, _ in proto_models]
    vl_auc = [float(bl.loc[k, "auc_mean"]) for k, _ in proto_models]
    w2 = 0.34
    ax2.bar(x2 - w2 / 2, ba_auc, width=w2, color=TEAL, edgecolor=INK, lw=0.55, label="Balanced-acc. stopping (main)", zorder=3)
    ax2.bar(x2 + w2 / 2, vl_auc, width=w2, color=CORAL, edgecolor=INK, lw=0.55, label="Validation-loss stopping (post hoc)", zorder=3)
    if proto_models:
        ax2.axvspan(-0.48, 0.48, color=CORAL, alpha=0.09, zorder=0)
    for i in range(len(proto_models)):
        delta = vl_auc[i] - ba_auc[i]
        ax2.text(
            x2[i], max(ba_auc[i], vl_auc[i]) + 0.0045, f"{delta:+.3f}", ha="center", va="bottom",
            fontsize=6.2, fontweight="bold" if i == 0 else "normal", color=DARK_TEAL if delta >= 0 else MUTED,
        )
    ax2.set_xticks(x2, [lbl for _, lbl in proto_models], rotation=24, ha="right", rotation_mode="anchor", fontsize=6.8)
    if proto_models:
        ax2.get_xticklabels()[0].set_fontweight("bold")
    ax2.set_ylim(0.70, 0.905)
    ax2.set_ylabel("5-seed Mean AUC")
    ax2.yaxis.grid(True, color=GRID, lw=0.7)
    ax2.set_axisbelow(True)
    ax2.set_title("(b)", loc="left", fontsize=9, fontweight="bold", color=TEAL, pad=28)
    ax2.text(
        0.088, 1.135, "BraTS robustness across stopping criteria", transform=ax2.transAxes,
        fontsize=8.0, fontweight="bold", color=INK, va="bottom",
    )
    ax2.legend(
        loc="lower left", bbox_to_anchor=(0.0, 1.005), frameon=False,
        fontsize=6.0, ncol=1, handletextpad=0.35, labelspacing=0.25,
    )

    _save(fig, output, "fig6_warmstart_gains")
    return output / "fig6_warmstart_gains.pdf"


def plot_mc_uncertainty(models: dict[str, pd.DataFrame], output: Path) -> Path:
    """Fig. 7: MC dropout uncertainty separation and selective prediction risk-coverage curve."""
    _apply_style()
    normalized = {ALIASES.get(DISPLAY_NAMES.get(k, k), DISPLAY_NAMES.get(k, k)): v for k, v in models.items()}
    preferred = ["SPRIG Top-5", "SPRIG Top-5 (warm start)", "SPRIG All (Softmax)"]
    order = [m for m in preferred if m in normalized] + [m for m in normalized if m not in preferred]

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(8.3, 3.55), gridspec_kw=dict(width_ratios=[1.0, 1.12], wspace=0.30)
    )
    x = np.arange(len(order))
    w = 0.34
    ok_m, ok_ci, err_m, err_ci, pvals, ratios = [], [], [], [], [], []
    for name in order:
        sub = normalized[name]
        v_ok = sub.loc[sub["pred_mc"] == sub["IDH_label"], "var_mc"].to_numpy(dtype=float)
        v_err = sub.loc[sub["pred_mc"] != sub["IDH_label"], "var_mc"].to_numpy(dtype=float)
        ok_m.append(float(v_ok.mean() * 1000) if len(v_ok) else 0.0)
        ok_ci.append(float(1.96 * v_ok.std(ddof=1) / np.sqrt(len(v_ok)) * 1000) if len(v_ok) > 1 else 0.0)
        err_m.append(float(v_err.mean() * 1000) if len(v_err) else 0.0)
        err_ci.append(float(1.96 * v_err.std(ddof=1) / np.sqrt(len(v_err)) * 1000) if len(v_err) > 1 else 0.0)
        if len(v_ok) > 0 and len(v_err) > 0:
            pvals.append(float(mannwhitneyu(v_err, v_ok, alternative="greater")[1]))
            ratios.append(float(v_err.mean() / max(v_ok.mean(), 1e-12)))
        else:
            pvals.append(1.0)
            ratios.append(1.0)

    ax1.bar(
        x - w / 2, ok_m, width=w, color=TEAL, edgecolor=INK, lw=0.6,
        yerr=ok_ci, capsize=2.2, error_kw=dict(ecolor=INK, elinewidth=0.7),
        label="Correctly classified", zorder=3,
    )
    ax1.bar(
        x + w / 2, err_m, width=w, color=CORAL, edgecolor=INK, lw=0.6,
        yerr=err_ci, capsize=2.2, error_kw=dict(ecolor=INK, elinewidth=0.7),
        label="Misclassified", zorder=3,
    )
    top_val = max(
        [ok_m[i] + ok_ci[i] for i in range(len(order))]
        + [err_m[i] + err_ci[i] for i in range(len(order))]
        + [1.0]
    )
    for i in range(len(order)):
        y_top = max(ok_m[i] + ok_ci[i], err_m[i] + err_ci[i]) + 0.05 * top_val
        ax1.plot(
            [x[i] - w / 2, x[i] - w / 2, x[i] + w / 2, x[i] + w / 2],
            [y_top - 0.02 * top_val, y_top, y_top, y_top - 0.02 * top_val],
            color=INK,
            lw=0.7,
        )
        stars = "***" if pvals[i] < 1e-3 else "**" if pvals[i] < 1e-2 else "*" if pvals[i] < 0.05 else "n.s."
        ax1.text(
            x[i], y_top + 0.015 * top_val, f"{ratios[i]:.2f}x ({stars})",
            ha="center", va="bottom", fontsize=6.5, fontweight="bold", color=INK,
        )

    ax1.set_xticks(x, [m.replace(" (", "\n(") for m in order], fontsize=7.0)
    ax1.set_ylim(0, top_val * 1.22)
    ax1.set_ylabel(r"MC variance $\sigma^2$ ($\times 10^{-3}$, mean $\pm$ 95% CI)", fontsize=7.6)
    ax1.yaxis.grid(True, color=GRID, lw=0.7)
    ax1.set_axisbelow(True)
    ax1.set_title("(a)", loc="left", fontsize=9, fontweight="bold", color=TEAL, pad=24)
    ax1.text(0.085, 1.105, "Uncertainty separation (OOF)", transform=ax1.transAxes, fontsize=8.0, fontweight="bold", color=INK, va="bottom")
    ax1.legend(loc="lower left", bbox_to_anchor=(0.0, 1.005), frameon=False, fontsize=6.4, ncol=2, columnspacing=0.9)

    cov_pcts = [100, 95, 90, 85, 80, 75, 70]
    palette = [(CORAL, "o", "-", 2.0), (ORANGE, "P", "--", 1.8), (TEAL, "s", "-", 1.5), (GREEN, "^", ":", 1.4)]
    for idx, name in enumerate(order):
        sub = normalized[name]
        pat = (
            sub.groupby("subject_id", as_index=False)
            .agg(IDH_label=("IDH_label", "first"), prob_mc=("prob_mc", "mean"), var_mc=("var_mc", "mean"))
            .sort_values("var_mc", ascending=True)
            .reset_index(drop=True)
        )
        aucs = []
        for cp in cov_pcts:
            nk = max(2, int(round((cp / 100.0) * len(pat))))
            retained = pat.iloc[:nk]
            aucs.append(float(roc_auc_score(retained["IDH_label"], retained["prob_mc"])) if retained["IDH_label"].nunique() == 2 else np.nan)
        col, mk, ls, lw = palette[idx % len(palette)]
        short = name.replace("(warm start)", "(WS)")
        ax2.plot(cov_pcts, aucs, color=col, marker=mk, ls=ls, lw=lw, ms=5.8, mfc=col, mec=INK, mew=0.65, label=short, zorder=4 if idx == 0 else 3)

    ax2.invert_xaxis()
    ax2.set_xticks(cov_pcts, [f"{c}%" for c in cov_pcts], fontsize=7.0)
    ax2.set_xlim(103, 67)
    ax2.set_xlabel("Coverage (% retained after deferring uncertain cases)", fontsize=7.6)
    ax2.set_ylabel("Patient-level Ensemble AUC (retained cohort)", fontsize=7.6)
    ax2.grid(True, color=GRID, lw=0.7)
    ax2.set_axisbelow(True)
    ax2.set_title("(b)", loc="left", fontsize=9, fontweight="bold", color=TEAL, pad=24)
    ax2.text(0.085, 1.105, "Selective prediction via MC variance", transform=ax2.transAxes, fontsize=8.0, fontweight="bold", color=INK, va="bottom")
    ax2.legend(loc="lower left", bbox_to_anchor=(0.0, 1.005), frameon=False, fontsize=6.0, ncol=3, handletextpad=0.3, columnspacing=0.65)

    _save(fig, output, "fig7_mc_uncertainty")
    return output / "fig7_mc_uncertainty.pdf"


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--run-root", type=Path, required=True, help="pipeline output root (or main/ directory)")
    parser.add_argument("--output", type=Path, help="default: RUN_ROOT/figures")
    parser.add_argument("--simulation-results", type=Path, default=Path("simulation/results"))


def run(args: argparse.Namespace) -> None:
    """Generate publication figures from saved performance, stopping-sensitivity, and MC outputs."""
    root = args.run_root
    output = args.output or root / "figures"
    output.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []

    main_perf = root / "main/performance/performance.csv"
    if not main_perf.exists():
        main_perf = root / "performance/performance.csv"
    if main_perf.exists():
        perf_main_df = pd.read_csv(main_perf)
        written.append(plot_brats_main(perf_main_df, output))
        written.append(plot_appendix_performance(perf_main_df, output))

        loss_perf = root / "loss_stopping/performance/performance.csv"
        sim_n1000 = args.simulation_results / "matched_n1000.csv"
        if loss_perf.exists() and sim_n1000.exists():
            written.append(plot_warmstart_gains(pd.read_csv(sim_n1000), perf_main_df, pd.read_csv(loss_perf), output))

    mc_root = root / "main" if (root / "main").exists() else root
    try:
        mc_models = load_mc_predictions(mc_root)
    except FileNotFoundError:
        mc_models = {}
    if mc_models:
        written.append(plot_mc_uncertainty(mc_models, output))

    if not written:
        raise FileNotFoundError(f"No performance.csv or mc_predictions.csv found below {root}")
    for path in written:
        print(f"wrote {path}")
