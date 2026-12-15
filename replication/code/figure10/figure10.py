"""Recreate Figure 10 from archived transfer scores and confidence limits."""
import argparse
import io
from pathlib import Path
from zipfile import ZipFile

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

STUDIES = ["H9", "PP2", "HeLa"]
NETWORKS = {
    "Off": "Structure only",
    "Profiled": "Pairs",
    "BlockShape": "Pairs + shares",
    "Poisson": "Full Poisson",
    "BinShare": "Shares",
    "BlockTotal": "Total",
    "PairTotal": "Pairs + total",
    "Margins": "Shares + total",
    "Full": "NB counts",
}
BASELINES = {
    "Normal": "Normal map",
    "Template": "Distance template",
    "Linear": "Normal regression",
}
SWITCHES = [
    ("Profiled", "Off"),
    ("BlockShape", "BinShare"),
    ("PairTotal", "BlockTotal"),
    ("Poisson", "Margins"),
]

WIDTH, HEIGHT = 492, 215
INK, GREY, AXIS = "#142E46", "#445C70", "#91A4AD"
FADE, TEAL, BLUE, RUST = "#DAE3E9", "#007B77", "#2363A1", "#B54A26"


def read_250(archive, filename):
    table = pd.read_csv(io.BytesIO(archive.read(filename)))
    return table.loc[table.kb == 250].copy()


def read_data(submission):
    """Check F1 and the four switches directly from the seed-level counts."""
    estimates = {}
    with ZipFile(submission / "Transfer_checks.zip") as archive:
        for prefix, setting in [("", "Tracks withheld at inference"),
                                ("matched/", "Contact only")]:
            scores = read_250(archive, prefix + "scores.csv")
            # The ensemble appears under mean3 and has a different estimand.
            s = scores.loc[scores.seed != "mean3"].copy()
            assert set(s.chrom) == {"chr3", "chr5", "chr7", "chr9"}
            assert not s.duplicated(["study", "model", "seed", "chrom"]).any()
            assert set(s.model) == set(NETWORKS) | set(BASELINES)
            sizes = s.groupby(["study", "model"]).size()
            assert len(sizes) == len(STUDIES) * (len(NETWORKS) + len(BASELINES))
            for (_, model), size in sizes.items():
                assert size == (4 if model in {"Normal", "Template"} else 12)
            s["recounted"] = 2 * s.tp / (s.calls + s.truth)
            np.testing.assert_allclose(s.recounted, s.f1, atol=1e-12, rtol=0)
            scores_by_model = s.groupby(["study", "model"]).recounted.mean().unstack()
            means = read_250(archive, prefix + "means.csv").pivot(
                index="study", columns="model", values="f1"
            ).loc[STUDIES, list(NETWORKS) + list(BASELINES)]
            np.testing.assert_allclose(
                scores_by_model.loc[means.index, means.columns], means,
                atol=1e-12, rtol=0,
            )
            effect = 100 * sum(means[a] - means[b] for a, b in SWITCHES) / 4
            joint = read_250(archive, prefix + "joint.csv")
            joint = joint.loc[(joint.group_mb == 10) &
                              (joint.contrast == "Mean pair effect")]
            joint = joint.set_index("study").loc[STUDIES]
            np.testing.assert_allclose(effect, joint.estimate, atol=1e-10, rtol=0)
            assert (joint.draws == 10000).all()
            estimates[setting] = joint[["estimate", "sim_low", "sim_high"]]
            if prefix == "matched/":
                table = means.T

        common = read_250(archive, "conditional/results/h9_inputs.csv").set_index("setting")
        assert len(common) == 3 and (common.n_blocks == 253).all()
        for setting, values in estimates.items():
            np.testing.assert_allclose(common.loc[setting, "effect"],
                                       values.loc["H9", "estimate"], atol=1e-10, rtol=0)
        # This H9 reference is pointwise. The other two series use the
        # simultaneous intervals across three backgrounds for each setting.
        ref = common.loc["Six tracks", ["effect", "point_low", "point_high"]]
    return ref.to_numpy(dtype=float), list(estimates.values()), table


def draw(submission, out):
    ref, comparisons, table = read_data(submission)
    font = "Arial" if any(f.name == "Arial" for f in fm.fontManager.ttflist) else "DejaVu Sans"
    mpl.rcParams.update({
        "font.family": font, "font.size": 8.2, "text.color": INK,
        "xtick.color": GREY, "axes.edgecolor": AXIS, "axes.linewidth": .5,
        "axes.spines.top": False, "axes.spines.right": False,
        "xtick.labelsize": 7.7, "xtick.major.size": 2.3, "xtick.major.pad": 3,
        "xtick.major.width": .5, "pdf.fonttype": 42, "ps.fonttype": 42,
        "figure.facecolor": "white", "savefig.facecolor": "white",
        "lines.solid_capstyle": "round", "lines.solid_joinstyle": "round",
    })
    fig = plt.figure(figsize=(WIDTH / 72, HEIGHT / 72))
    page = fig.add_axes([0, 0, 1, 1])
    page.set(xlim=(0, WIDTH), ylim=(HEIGHT, 0))
    page.axis("off")

    def label(x, y, text, size=8.3, color=INK, bold=False, align="left"):
        return fig.text(x / WIDTH, 1 - y / HEIGHT, text, ha=align, va="center",
                        fontsize=size, weight="bold" if bold else "normal", color=color)

    def rule(x0, x1, y, width=.6):
        page.plot([x0, x1], [y, y], color=FADE, lw=width)

    label(2, 9, "A", 11.8, bold=True)
    label(18, 9, "Effect of adding pair supervision", 10, bold=True)
    label(256, 9, "B", 11.8, bold=True)
    label(272, 9, "Boundary F1 with contact inputs", 10, bold=True)
    page.plot([245, 245], [5, 209], color=FADE, lw=.75)
    colors = [BLUE, RUST, TEAL]
    markers = ["D", "s", "o"]
    for i, name in enumerate(["Six tracks throughout (H9)", "Tracks withheld at transfer",
                              "Contact inputs throughout"]):
        y = 26 + i * 11.5
        page.scatter(9, y, s=19, c=colors[i], marker=markers[i])
        label(19, y, name, 8.05)
    top, bottom = 58, 184
    ax = fig.add_axes([42 / WIDTH, 1 - bottom / HEIGHT, 151 / WIDTH, (bottom - top) / HEIGHT])
    ax.set(xlim=(-6.5, 6.5), ylim=(bottom, top), xticks=np.arange(-6, 7, 2), yticks=[])
    ax.spines["left"].set_visible(False)
    ax.grid(axis="x", color=FADE, lw=.45)
    ax.axvline(0, color=AXIS, lw=.85)
    for study, rows in zip(STUDIES, [[67, 81, 95], [118, 132], [155, 169]]):
        values = [d.loc[study].to_numpy(dtype=float) for d in comparisons]
        if study == "H9":
            values.insert(0, ref)
        else:
            rule(4, 232, rows[0] - 11.5, .5)
        label(4, np.mean(rows), study, 8.65, bold=True)
        for j, (y, (value, low, high)) in enumerate(zip(rows, values)):
            assert -6.5 < low <= value <= high < 6.5
            i = j + int(study != "H9")
            color = colors[i]
            ax.plot([low, high], [y, y], color=color, lw=1.4)
            ax.scatter(value, y, s=33, fc=color, edgecolors="white", lw=.65,
                       zorder=5, marker=markers[i])
            label(202, y, f"{value:+.2f}".replace("-", "−"), 8.4, color, True)
    label(117, 207, "Mean F1 difference (points)", 8.2, GREY, align="center")

    columns = [365, 415, 465]
    for j, study in enumerate(STUDIES):
        label(columns[j], 26, study, 8.7, INK, True, "center")
    for group, color, members, start in [
        ("Frozen networks", TEAL, NETWORKS, 26),
        ("Normal baselines", BLUE, BASELINES, 160),
    ]:
        label(258, start, group, 8.7, color, True)
        rule(257, 490, start + 7, .85)
        winners = table.loc[list(members)].idxmax(axis=0)
        print(group, dict(winners))
        for i, (key, name) in enumerate(members.items()):
            y = start + 15 + 13.05 * i
            label(258, y, name, 8.15)
            for j, study in enumerate(STUDIES):
                high = key == winners[study]
                label(columns[j], y, f"{table.loc[key, study]:.4f}", 8.45,
                      color if high else INK, high, "center")
    rule(257, 490, 209, .75)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    bounds = [(t.get_text(), t.get_window_extent(renderer)) for t in fig.texts]
    for i, (name, box) in enumerate(bounds):
        assert fig.bbox.contains(box.x0, box.y0) and fig.bbox.contains(box.x1, box.y1), name
        for other_name, other_box in bounds[:i]:
            assert not box.overlaps(other_box), (name, other_name)
    out.mkdir(exist_ok=True, parents=True)
    for extension, dpi in [("pdf", 600), ("png", 600), ("small.png", 145)]:
        fig.savefig(out / ("Figure_10." + extension), dpi=dpi)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--submission", type=Path, required=True,
                        help="Directory containing Transfer_checks.zip")
    parser.add_argument("--out", type=Path, required=True, help="Output directory")
    args = parser.parse_args()
    draw(args.submission, args.out)
