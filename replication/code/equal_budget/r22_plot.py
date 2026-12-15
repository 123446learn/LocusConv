# Academic Figure Skill Asset Confirmation (verified against assets/figures/)
# (1) method comparison -> assets/figures/BarComparison -> param inherit
# (2) confidence-interval forest -> cross-type inherit from BarComparison -> param inherit
# (3) label-budget trend -> assets/figures/LineTrend -> param inherit
# (4) F1-error tradeoff -> cross-type inherit -> param inherit
# (5) multi-metric dot plot -> assets/figures/MarkerGeneDotPlot -> param inherit
# (6) heterogeneity forest -> cross-type inherit from BarComparison -> param inherit
# (7) mirrored Hi-C maps -> project fixed hic_heatmap_style -> native-bin rendering
# RULE: "native run" = load pre-rendered PNG via Image.open().ax.imshow().
#       "param inherit" = drawing function below that copies Class A/B/C values.
#       If a panel says "native run" and you write a drawing function, you broke the contract.

# Academic Figure Skill Typography Baseline — COPY VERBATIM, place at TOP of script
import matplotlib as mpl
mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans"],
    "font.size": 8,
    "axes.titlesize": 8,
    "axes.labelsize": 8,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "legend.fontsize": 8,
    "figure.titlesize": 9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.6,
    "xtick.direction": "out",
    "ytick.direction": "out",
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "legend.frameon": False,
})

# Academic Figure Skill Nature/Cell/Science Color Palette -- COPY VERBATIM
CATEGORICAL = ["#2166AC", "#B2182B", "#1B7837", "#F1A340", "#762A83", "#666666"]
CATEGORICAL_EXTENDED = [
    "#2166AC", "#B2182B", "#1B7837", "#F1A340", "#762A83", "#666666",
    "#4393C3", "#D6604D", "#5AAE61", "#B35806", "#9970AB", "#999999",
]
DIVERGING   = ["#2166AC", "#F7F7F7", "#B2182B"]
SEQUENTIAL  = ["#F7FBFF", "#6BAED6", "#08306B"]
ACCENT_RED  = "#B2182B"
GREY        = "#999999"
BLACK       = "#222222"

# Academic Figure Skill Export Baseline — COPY VERBATIM
mpl.rcParams.update({
    "pdf.fonttype": 42,         # TrueType font embedding
    "svg.fonttype": "none",     # editable text in SVG
    "savefig.bbox": "tight",    # trim whitespace
    "savefig.dpi": 300,
})
mpl.use("Agg")

def save_cns_figure(fig, filename):
    """Standard Academic Figure Skill export: vector PDF + 300dpi PNG preview."""
    fig.savefig(f"{filename}.pdf", bbox_inches="tight", dpi=300)
    fig.savefig(f"{filename}.png", bbox_inches="tight", dpi=300)


"""Generate publication-grade R22 figures from locked, verified tables only.

The script performs no model selection and does not open training or protected
response files. Figure 7 uses the fixed PP2 chr3 first scoring window exported
by the scorer before results were inspected; it is not a result-selected locus.
"""
from pathlib import Path
import os
import re
import sys

import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
from matplotlib.colors import Normalize
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
TABLES = Path(os.environ.get("R22_TABLES", ""))
EXPERIMENT = Path(os.environ.get("R22_EXPERIMENT", ""))
FIGURES = ROOT / "figures"
FIGURES.mkdir(exist_ok=True)
MM = 1 / 25.4
FULL_WIDTH = 183 * MM

STUDIES = ["PP2", "HeLa", "H9"]
ARMS = ["Off", "BlockShape", "Profiled", "Poisson"]
FULL = [f"{x}_all" for x in ARMS]
BASELINES = ["Normal", "Linear", "Template", "Fit_all"]
ORDER = FULL + BASELINES
LABEL = {
    "Off": "Structure only",
    "BlockShape": "Pairs + shares",
    "Profiled": "Pairs",
    "Poisson": "Full Poisson",
    "Normal": "Original normal",
    "Linear": "Normal regression",
    "Template": "Fixed template",
    "Fit": "Distance calibration",
}
SHORT = {
    "Off": "Structure",
    "BlockShape": "Pairs +\nshares",
    "Profiled": "Pairs",
    "Poisson": "Full\nPoisson",
    "Normal": "Normal",
    "Linear": "Regression",
    "Template": "Template",
    "Fit": "Calibration",
}
COLOR = {
    "Off": CATEGORICAL[0],
    "BlockShape": CATEGORICAL[2],
    "Profiled": CATEGORICAL[4],
    "Poisson": CATEGORICAL[3],
    "Normal": BLACK,
    "Linear": "#666666",
    "Template": "#A6A6A6",
    "Fit": ACCENT_RED,
}
METHOD_MARKER = {
    "Off": "o", "BlockShape": "s", "Profiled": "D", "Poisson": "^",
    "Normal": "P", "Linear": "X", "Template": "v", "Fit": "*",
}
METHOD_LINE = {
    "Off": "-", "BlockShape": "--", "Profiled": "-.", "Poisson": ":",
}
SCALE_MARKER = {250: "o", 500: "s"}


def base(model: str) -> str:
    return re.sub(r"_(10|30|120|all)$", "", model)


def label(model: str) -> str:
    return LABEL.get(base(model), model)


def short(model: str) -> str:
    return SHORT.get(base(model), model)


def color(model: str) -> str:
    return COLOR.get(base(model), "#374151")


def marker(model: str) -> str:
    return METHOD_MARKER.get(base(model), "o")


def require(path: Path, columns: set[str]) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Required locked table is missing: {path}")
    frame = pd.read_csv(path)
    missing = columns.difference(frame.columns)
    if missing:
        raise ValueError(f"{path.name} lacks columns: {sorted(missing)}")
    return frame


def panel(ax: plt.Axes, letter: str) -> None:
    ax.text(-0.15, 1.06, letter, transform=ax.transAxes, fontsize=9,
            fontweight="bold", va="top", ha="left")


def light_ygrid(ax: plt.Axes) -> None:
    ax.grid(axis="y", color="#E0E0E0", lw=0.35, alpha=0.65, zorder=0)


def light_xgrid(ax: plt.Axes) -> None:
    ax.grid(axis="x", color="#E0E0E0", lw=0.35, alpha=0.65, zorder=0)


def save(fig: plt.Figure, stem: str) -> None:
    path = FIGURES / stem
    save_cns_figure(fig, str(path))
    fig.savefig(path.with_suffix(".svg"), bbox_inches="tight", dpi=300)
    plt.close(fig)


def method_handles(models=ORDER):
    return [plt.Line2D([], [], marker=marker(m), ls="", ms=5.2,
                       markerfacecolor=color(m), markeredgecolor="white",
                       markeredgewidth=0.4, label=label(m)) for m in models]


def figure_full_budget(means: pd.DataFrame) -> None:
    """Absolute primary outcome: all four routes and all four strong baselines."""
    z = means[means.model.isin(ORDER)].copy()
    expected = {(s, m, k) for s in STUDIES for m in ORDER for k in (250, 500)}
    actual = set(z[["study", "model", "kb"]].itertuples(index=False, name=None))
    assert expected == actual
    fig, axes = plt.subplots(1, 3, figsize=(FULL_WIDTH, 76 * MM), sharey=True)
    x = np.arange(len(ORDER))
    for i, (ax, study) in enumerate(zip(axes, STUDIES)):
        q = z[z.study == study].set_index(["model", "kb"])
        for kb, offset in ((250, -0.13), (500, 0.13)):
            for j, model in enumerate(ORDER):
                ax.scatter(j + offset, q.loc[(model, kb), "f1"], s=24,
                           marker=SCALE_MARKER[kb], color=color(model),
                           edgecolor="white", linewidth=0.45, zorder=3)
        ax.set_title(study, fontweight="bold")
        ax.set_xticks(x, [short(m) for m in ORDER], rotation=52, ha="right")
        light_ygrid(ax)
        if i == 0:
            ax.set_ylabel("Exact-grid boundary F1")
        panel(ax, chr(ord("a") + i))
    scale_handles = [plt.Line2D([], [], marker=SCALE_MARKER[k], ls="", color=BLACK,
                                ms=4.8, label=f"{k} kb half-window") for k in (250, 500)]
    fig.legend(handles=scale_handles, ncol=2, loc="lower center",
               bbox_to_anchor=(0.5, -0.02), frameon=False)
    fig.subplots_adjust(left=0.08, right=0.995, top=0.88, bottom=0.35, wspace=0.12)
    save(fig, "FigR22_1_full_budget_f1")


def figure_objective_intervals(intervals: pd.DataFrame) -> None:
    """Pre-specified 36-comparison family with simultaneous spatial intervals."""
    comparisons = [
        ("Profiled_all", "Poisson_all"),
        ("Profiled_all", "BlockShape_all"),
        ("Profiled_all", "Off_all"),
        ("BlockShape_all", "Poisson_all"),
        ("BlockShape_all", "Off_all"),
        ("Poisson_all", "Off_all"),
    ]
    assert set(zip(intervals.arm, intervals.control)) == set(comparisons)
    fig, axes = plt.subplots(1, 3, figsize=(FULL_WIDTH, 93 * MM),
                             sharex=True, sharey=True)
    ymap = {comparison: i for i, comparison in enumerate(comparisons)}
    offsets = {250: -0.12, 500: 0.12}
    for i, (ax, study) in enumerate(zip(axes, STUDIES)):
        q = intervals[intervals.study == study]
        ax.axvline(0, color="#777777", lw=0.6, ls=(0, (3, 2)), zorder=0)
        for row in q.itertuples(index=False):
            y = ymap[(row.arm, row.control)] + offsets[int(row.kb)]
            c = color(row.arm)
            ax.plot([row.simultaneous_low_pp, row.simultaneous_high_pp], [y, y],
                    color=c, lw=1.05, solid_capstyle="round")
            ax.scatter(row.effect_pp, y, marker=SCALE_MARKER[int(row.kb)], s=22,
                       color=c, edgecolor="white", linewidth=0.4, zorder=3)
        ax.set_title(study, fontweight="bold")
        ax.set_xlabel("F1 difference (percentage points)\narm − control")
        light_xgrid(ax)
        panel(ax, chr(ord("a") + i))
    axes[0].set_yticks(range(len(comparisons)),
                       [f"{label(a)} − {label(c)}" for a, c in comparisons])
    axes[0].invert_yaxis()
    handles = [plt.Line2D([], [], marker=SCALE_MARKER[k], ls="", color=BLACK,
                          ms=4.8, label=f"{k} kb") for k in (250, 500)]
    axes[-1].legend(handles=handles, loc="lower right", frameon=False)
    fig.subplots_adjust(left=0.22, right=0.995, top=0.90, bottom=0.20, wspace=0.08)
    save(fig, "FigR22_2_objective_intervals")


def figure_budget_curves(means: pd.DataFrame) -> None:
    """Descriptive budget curves; update count is fixed, so not pure label-dose effects."""
    levels = [("", "Frozen"), ("_10", "10"), ("_30", "30"),
              ("_120", "120"), ("_all", "All")]
    fig, axes = plt.subplots(2, 3, figsize=(FULL_WIDTH, 113 * MM),
                             sharex=True, sharey="row")
    for row, kb in enumerate((250, 500)):
        for col, study in enumerate(STUDIES):
            ax = axes[row, col]
            q = means[(means.study == study) & (means.kb == kb)].set_index("model")
            for arm in ARMS:
                names = [arm + suffix for suffix, _ in levels]
                assert set(names).issubset(q.index)
                ax.plot(range(len(levels)), q.loc[names, "f1"],
                        marker=marker(arm), ms=3.8, color=color(arm),
                        ls=METHOD_LINE[arm], lw=1.15, label=label(arm))
            ax.set_title(f"{study} · {kb} kb", fontweight="bold")
            ax.set_xticks(range(len(levels)), [text for _, text in levels])
            light_ygrid(ax)
            if col == 0:
                ax.set_ylabel("Exact-grid boundary F1")
            if row == 1:
                ax.set_xlabel("Target-label span (Mb)")
            panel(ax, chr(ord("a") + row * 3 + col))
    fig.legend(handles=method_handles(ARMS), ncol=4, loc="lower center",
               bbox_to_anchor=(0.5, 0.01), frameon=False)
    fig.subplots_adjust(left=0.09, right=0.995, top=0.93, bottom=0.17,
                        wspace=0.13, hspace=0.36)
    save(fig, "FigR22_3_budget_curves")


def figure_error_tradeoff(means: pd.DataFrame, errors: pd.DataFrame) -> None:
    """Localization versus common-support native and ICE-balanced matrix errors."""
    m = means[(means.kb == 250) & means.model.isin(ORDER)][
        ["study", "model", "f1"]]
    e = errors[errors.model.isin(ORDER)][
        ["study", "model", "common_log1p_cpm_rmse", "common_balanced_rmse"]]
    z = m.merge(e, on=["study", "model"], validate="one_to_one")
    assert len(z) == len(STUDIES) * len(ORDER)
    fig, axes = plt.subplots(2, 3, figsize=(FULL_WIDTH, 115 * MM))
    for col, study in enumerate(STUDIES):
        q = z[z.study == study]
        for row, (metric, metric_label) in enumerate((
            ("common_log1p_cpm_rmse", "Common-support log1p CPM RMSE"),
            ("common_balanced_rmse", "Common-support ICE-balanced RMSE"),
        )):
            ax = axes[row, col]
            for rr in q.itertuples(index=False):
                ax.scatter(rr.f1, getattr(rr, metric), s=30,
                           marker=marker(rr.model), color=color(rr.model),
                           edgecolor="white", linewidth=0.45, zorder=3)
            ax.set_title(study, fontweight="bold")
            ax.set_xlabel("Exact-grid boundary F1 (250 kb)")
            if col == 0:
                ax.set_ylabel(metric_label)
            ax.grid(color="#E0E0E0", lw=0.35, alpha=0.65, zorder=0)
            panel(ax, chr(ord("a") + row * 3 + col))
    fig.legend(handles=method_handles(), ncol=4, loc="lower center",
               bbox_to_anchor=(0.5, 0.0), frameon=False)
    fig.subplots_adjust(left=0.105, right=0.995, top=0.92, bottom=0.20,
                        wspace=0.25, hspace=0.45)
    save(fig, "FigR22_4_error_tradeoff")


def figure_secondary(means: pd.DataFrame) -> None:
    """All pre-specified secondary metrics, including weak response outcomes."""
    metrics = [
        ("shape", "Insulation-shape correlation"),
        ("response_spearman", "Response Spearman"),
        ("response_top20", "Positive-response Top20 coverage"),
        ("response_rmse", "Response RMSE"),
        ("distance_pcc", "Distance-stratified Pearson"),
    ]
    q = means[(means.kb == 250) & means.model.isin(ORDER)].copy()
    fig, axes = plt.subplots(2, 3, figsize=(FULL_WIDTH, 114 * MM))
    for i, (metric, title) in enumerate(metrics):
        ax = axes.flat[i]
        for si, study in enumerate(STUDIES):
            part = q[q.study == study].set_index("model")
            for mi, model in enumerate(ORDER):
                ax.scatter(si + (mi - 3.5) * 0.055, part.loc[model, metric], s=22,
                           marker=marker(model), color=color(model),
                           edgecolor="white", linewidth=0.35, zorder=3)
        ax.set_title(title, fontweight="bold")
        ax.set_xticks(range(3), STUDIES)
        light_ygrid(ax)
        if metric == "response_spearman":
            ax.axhline(0, color="#777777", lw=0.55, ls=(0, (3, 2)), zorder=0)
        panel(ax, chr(ord("a") + i))
    axes.flat[-1].axis("off")
    axes.flat[-1].legend(handles=method_handles(), ncol=2, loc="center",
                         frameon=False, handletextpad=0.5, columnspacing=1.0)
    axes.flat[-1].text(0.02, 0.93, "Method key", transform=axes.flat[-1].transAxes,
                       fontsize=8, fontweight="bold", ha="left", va="top")
    fig.subplots_adjust(left=0.08, right=0.995, top=0.92, bottom=0.10,
                        wspace=0.27, hspace=0.39)
    save(fig, "FigR22_5_secondary_metrics")


def figure_heterogeneity(by_chrom: pd.DataFrame, by_seed: pd.DataFrame) -> None:
    """Profiled-versus-Poisson differences by held chromosome and source seed."""
    fig, axes = plt.subplots(1, 2, figsize=(FULL_WIDTH, 100 * MM), sharex=True)
    study_color = {"PP2": CATEGORICAL[0], "HeLa": CATEGORICAL[3], "H9": CATEGORICAL[4]}
    for ax, data, unit, title in (
        (axes[0], by_chrom, "chrom", "Held-out chromosome"),
        (axes[1], by_seed, "seed", "Training seed"),
    ):
        q = data[(data.kb == 250) & data.model.isin(["Profiled_all", "Poisson_all"])]
        p = q.pivot_table(index=["study", unit], columns="model", values="f1")
        assert p.notna().all().all()
        p["effect"] = 100 * (p["Profiled_all"] - p["Poisson_all"])
        ax.axvline(0, color="#777777", lw=0.6, ls=(0, (3, 2)), zorder=0)
        for y, ((study, member), row) in enumerate(p.iterrows()):
            ax.scatter(row.effect, y, s=29, marker="o", color=study_color[study],
                       edgecolor="white", linewidth=0.45, zorder=3)
        ax.set_yticks(np.arange(len(p)), [f"{s} · {member}" for s, member in p.index])
        ax.set_xlabel("Pairs − Full Poisson F1 (percentage points)")
        ax.set_title(title, fontweight="bold")
        light_xgrid(ax)
    panel(axes[0], "a")
    panel(axes[1], "b")
    handles = [plt.Line2D([], [], marker="o", ls="", color=c, ms=5,
                          label=s) for s, c in study_color.items()]
    fig.legend(handles=handles, ncol=3, loc="lower center",
               bbox_to_anchor=(0.5, 0.01), frameon=False)
    fig.subplots_adjust(left=0.15, right=0.995, top=0.90, bottom=0.17, wspace=0.28)
    save(fig, "FigR22_6_heterogeneity")


def diamond_polygons(pp: np.ndarray, sign: float, bin_mb: float = 0.025):
    """Coordinate transform only: no interpolation, smoothing, or filled gaps."""
    polygons = []
    for i, j in pp:
        uv = np.array([[i, j], [i + 1, j], [i + 1, j + 1], [i, j + 1]], dtype=float)
        x = (uv[:, 0] + uv[:, 1]) * 0.5 * bin_mb
        y = sign * (uv[:, 1] - uv[:, 0]) * 0.5 * bin_mb
        polygons.append(np.column_stack([x, y]))
    return polygons


def figure_mirrored_maps() -> None:
    """Fixed PP2 chr3 first scoring window; prediction above, measurement below."""
    new_path = EXPERIMENT / "scored" / "PP2_chr3" / "plot.npz"
    old_path = (EXPERIMENT.parent.parent / "R19" / "adapt" / "scored" /
                "PP2_chr3" / "plot.npz")
    if not new_path.exists() or not old_path.exists():
        raise FileNotFoundError((new_path, old_path))
    with np.load(new_path) as new, np.load(old_path) as old:
        for key in ("lo", "pp", "Y", "Normal"):
            np.testing.assert_array_equal(new[key], old[key])
        lo = int(new["lo"])
        pp = new["pp"].copy()
        measured = new["Y"].copy()
        maps = {
            "Original normal": new["Normal"].copy(),
            "Structure only": old["Off_all"].copy(),
            "Pairs + shares": old["BlockShape_all"].copy(),
            "Pairs": new["Profiled_all"].copy(),
            "Full Poisson": new["Poisson_all"].copy(),
        }
    assert np.isfinite(measured).all() and all(np.isfinite(v).all() for v in maps.values())
    values = np.concatenate([measured, *maps.values()])
    transformed = np.log1p(values)
    norm = Normalize(vmin=0.0, vmax=float(transformed.max()))
    cmap = mpl.colors.LinearSegmentedColormap.from_list(
        "contact_burgundy", ["#FFFDFC","#FBE3D8","#F5B397","#DC6B60","#AC2D48","#67001F"], N=256)
    cmap.set_bad("#e5e5e5")
    upper = diamond_polygons(pp, +1)
    lower = diamond_polygons(pp, -1)
    fig, axes = plt.subplots(1, 5, figsize=(FULL_WIDTH, 78 * MM), sharex=True, sharey=True)
    for idx, (ax, (name, prediction)) in enumerate(zip(axes, maps.items())):
        pred_collection = PolyCollection(upper, array=np.log1p(prediction), cmap=cmap,
                                         norm=norm, edgecolors="none", rasterized=True)
        obs_collection = PolyCollection(lower, array=np.log1p(measured), cmap=cmap,
                                        norm=norm, edgecolors="none", rasterized=True)
        ax.add_collection(pred_collection)
        ax.add_collection(obs_collection)
        ax.axhline(0, color="#666666", lw=0.45)
        ax.set_title(name, fontweight="bold", pad=12)
        ax.set_aspect("equal", adjustable="box")
        ax.autoscale_view()
        ax.tick_params(axis="x", labelrotation=45)
        if idx == 0:
            ax.set_ylabel("Separation (Mb)", labelpad=6)
            ax.text(0.015, 0.77, "Prediction", transform=ax.transAxes,
                    ha="left", va="center", fontsize=6.5, color="#444444")
            ax.text(0.015, 0.23, "Measured target", transform=ax.transAxes,
                    ha="left", va="center", fontsize=6.5, color="#444444")
        else:
            ax.tick_params(labelleft=False)
        ax.text(-0.12, 1.16, chr(ord("a") + idx), transform=ax.transAxes,
                fontsize=9, fontweight="bold", va="top", ha="left")
    start_mb = lo * 0.025
    end_mb = (lo + 80) * 0.025
    for ax in axes:
        ax.set_xlim(start_mb, end_mb)
        ax.set_ylim(-0.50, 0.50)
        ax.set_yticks([-0.5, 0, 0.5], ["0.5", "0", "0.5"])
    cax = fig.add_axes([0.18, 0.205, 0.66, 0.035])
    cbar = fig.colorbar(mpl.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax,
                        orientation="horizontal")
    cbar.set_label("log1p contact intensity (CPM); shared scale")
    fig.supxlabel("chr3 position (Mb)", x=0.5, y=0.315, fontsize=8)
    fig.text(0.5, 0.035,
             "PP2 · chr3:0.25–2.25 Mb · 25 kb native bins · full budget · no interpolation",
             ha="center", va="bottom", fontsize=7)
    fig.subplots_adjust(left=0.095, right=0.995, top=0.76, bottom=0.40, wspace=0.08)
    save(fig, "FigR22_7_mirrored_maps")


def main() -> None:
    if not TABLES.exists() or not EXPERIMENT.exists():
        raise FileNotFoundError("Set R22_TABLES and R22_EXPERIMENT to verified R22 paths")
    if not (EXPERIMENT / "PREDICTIONS.json").exists():
        raise RuntimeError("Refusing to plot before PREDICTIONS.json exists")
    means = require(TABLES / "means.csv", {
        "study", "model", "kb", "f1", "shape", "response_spearman",
        "response_top20", "response_rmse", "distance_pcc",
    })
    intervals = require(TABLES / "intervals_objective36.csv", {
        "study", "kb", "arm", "control", "effect_pp",
        "simultaneous_low_pp", "simultaneous_high_pp",
    })
    errors = require(TABLES / "error_common_summary.csv", {
        "study", "model", "common_log1p_cpm_rmse", "common_balanced_rmse",
    })
    by_chrom = require(TABLES / "means_per_chromosome.csv", {
        "study", "chrom", "model", "kb", "f1",
    })
    by_seed = require(TABLES / "means_per_seed.csv", {
        "study", "seed", "model", "kb", "f1",
    })
    figure_full_budget(means)
    figure_objective_intervals(intervals)
    figure_budget_curves(means)
    figure_error_tradeoff(means, errors)
    figure_secondary(means)
    figure_heterogeneity(by_chrom, by_seed)
    figure_mirrored_maps()
    print(f"Wrote 7 verified-table figure sets to {FIGURES}")


if __name__ == "__main__":
    main()
