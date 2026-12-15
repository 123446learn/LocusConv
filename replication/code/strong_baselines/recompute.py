"""Recompute frozen and tuned contrasts using only archived score tables."""
import argparse
import hashlib
import io
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

CHROMS = ["chr3", "chr5", "chr7", "chr9"]
STUDIES = ["H9", "PP2", "HeLa"]
SCALES = [250, 500]
SEEDS = ["s7", "s17", "s29"]
ARMS = ["Off", "Profiled", "BinShare", "BlockTotal", "BlockShape",
        "PairTotal", "Margins", "Poisson"]
TUNE = [("BlockShape_all", k) for k in ("BlockShape", "Fit_all", "Template", "Off_all")]
TUNE += [("BlockShape_120", k) for k in ("Template", "Fit_120")]
EXTRA = [("BlockShape_all", k) for k in ("Normal", "Linear")]
DRAWS = 10000
CELL = ["study", "chrom", "block"]
SCORE = ["study", "kb", "model"]
CLUSTER = ["study", "kb", "model", "seed", "chrom"]


def near(a, b):
    np.testing.assert_allclose(a, b, rtol=1e-11, atol=1e-10, equal_nan=True)


def read_files(z, manifest):
    for path, expected in manifest.items():
        data = z.read(path)
        if hashlib.sha256(data).hexdigest() != expected:
            raise ValueError("Unexpected input table: " + path)
        yield path, pd.read_csv(io.BytesIO(data), compression="gzip" if path.endswith(".gz") else None)


def save(table, out, name):
    table.to_csv(out / (name + ".csv"), index=False, float_format="%.12g", lineterminator="\n")


def subset(df, regime):
    keep = ["mean3", "fixed"] if regime == "tuning" else SEEDS + ["fixed"]
    return df.loc[df.seed.isin(keep)].copy()


def score_means(blocks, scores, means, out, regime):
    # Recover per-chromosome F1 and its numerators and denominators from the block counts.
    grouped = blocks.groupby(CLUSTER)[["tp", "calls", "truth"]].sum()
    grouped["f1"] = 2 * grouped.tp / (grouped.calls + grouped.truth)
    per_chrom = scores.set_index(CLUSTER).sort_index()
    assert grouped.index.equals(per_chrom.index)
    near(grouped, per_chrom[grouped.columns])
    seed = scores.groupby(SCORE + ["seed"])[list(means.columns.difference(SCORE))].mean()
    assert (scores.groupby(SCORE + ["seed"]).size() == len(CHROMS)).all()
    ave = seed.groupby(level=SCORE).mean()
    expected = means.set_index(SCORE).sort_index()
    assert ave.index.equals(expected.index)
    near(ave, expected[ave.columns])
    if regime == "frozen":
        save(seed.reset_index(), out, "frozen_by_seed")
    save(ave.reset_index(), out, regime + "_scores")
    return ave


def matched_errors(regime, data, scores, support, out):
    # Shared genomic blocks across all models. Pair counts may differ after balancing.
    keys = ["study", "model", "seed", "chrom"]
    ref = scores.loc[scores.kb == 250, keys + ["n_pairs", "matrix_rmse"]].set_index(keys)
    assert not data.duplicated(CELL + ["model", "seed"]).any()
    assert (data.groupby(CELL).pairs.nunique() == 1).all()
    roster = data[["study", "model", "seed"]].drop_duplicates().groupby("study").size()
    # Each contributing block must have one record for every selected prediction.
    for study, count in roster.items():
        assert (data.loc[data.study == study].groupby(CELL).size() == count).all()
    accepted = set(map(tuple, support.loc[support.status == "ok", CELL].values))
    omitted = support[(support.study == "PP2") & (support.chrom == "chr9") & (support.block == 16)]
    assert omitted.pairs.tolist() == [2960]
    scored = set(map(tuple, data[CELL].values))
    assert accepted - scored == {("PP2", "chr9", 16)} and not (scored - accepted)
    factors = {"raw_cpm_rmse": "pairs", "log1p_cpm_rmse": "pairs", "balanced_rmse": "balanced_pairs"}
    assert (data.pairs >= data.balanced_pairs).all() and (data.balanced_pairs > 0).all()
    for field, weight in factors.items():
        assert np.isfinite(data[field]).all()
        data[field] = data[field].pow(2) * data[weight]
    by_chr = data.groupby(keys)[["pairs", "balanced_pairs"] + list(factors)].sum()
    by_chr["common_blocks"] = data.groupby(keys).size()
    assert by_chr.index.equals(ref.sort_index().index)
    for field, weight in factors.items():
        by_chr[field] = np.sqrt(by_chr[field] / by_chr[weight])
    by_chr = by_chr.join(ref).reset_index()
    by_chr["extra_pairs_in_full_matrix"] = by_chr.n_pairs - by_chr.pairs
    extra = np.where((by_chr.study == "PP2") & (by_chr.chrom == "chr9"), 2960, 0)
    near(by_chr.extra_pairs_in_full_matrix, extra)
    same = by_chr.extra_pairs_in_full_matrix == 0
    near(by_chr.loc[same, "matrix_rmse"], by_chr.loc[same, "log1p_cpm_rmse"])
    sums = ["common_blocks", "pairs", "balanced_pairs", "n_pairs", "extra_pairs_in_full_matrix"]
    rmses = list(factors) + ["matrix_rmse"]
    op = {**{k: "sum" for k in sums}, **{k: "mean" for k in rmses}}
    per_seed = by_chr.groupby(keys[:3]).agg(op)
    per_arm = per_seed.groupby(level=keys[:2]).mean().reset_index()
    if regime == "frozen":
        save(per_seed.reset_index(), out, "matched_errors_by_seed")
        save(per_arm, out, "matched_errors")
    else:
        save(per_arm, out, "tuning_errors")
    return scored


def bootstrap(blocks, models, regime, group):
    # Fixed baselines are repeated only along the seed axis for paired subtraction.
    seeds = SEEDS if regime == "frozen" else ["mean3"]
    use = blocks[blocks.model.isin(models)].copy()
    use["group"] = use.block // group
    use["denominator"] = use.calls + use.truth
    use["numerator"] = 2 * use.tp
    keys = ["study", "chrom", "group", "kb", "model", "seed"]
    d = use.groupby(keys)[["numerator", "denominator"]].sum()
    assert (use.groupby(CELL + ["kb"]).truth.nunique() == 1).all()
    fixed = set(use.loc[use.seed == "fixed", "model"])
    rng = np.random.default_rng(20261215)
    order = STUDIES if regime == "frozen" else ["PP2", "HeLa", "H9"]
    result = {}
    for i, study in enumerate(order):
        if regime == "frozen":
            rng = np.random.default_rng(261215 + 100 * group + i)
        raw = np.zeros((DRAWS + 1, len(SCALES), len(models)))
        for chrom in CHROMS:
            g = d.loc[(study, chrom)]
            ids = sorted(g.index.get_level_values("group").unique())
            n = len(ids)
            # The two windows use the same draws. Row zero is the full sample.
            idx = [(j, kb, m, "fixed" if m in fixed else s)
                   for j in ids for kb in SCALES for m in models for s in seeds]
            counts = g.reindex(pd.MultiIndex.from_tuples(idx, names=g.index.names))
            if counts.isna().any().any():
                raise ValueError("Unpaired block group")
            w = np.vstack((np.ones(n), rng.multinomial(n, np.full(n, 1/n), size=DRAWS)))
            shape = (DRAWS + 1, len(SCALES), len(models), len(seeds), 2)
            c = (w @ counts.values.reshape(n, -1)).reshape(shape)
            if (c[..., 1] <= 0).any():
                raise ValueError("Empty sample denominator")
            raw += (c[..., 0] / c[..., 1]).mean(axis=-1) / len(CHROMS)
        for j, kb in enumerate(SCALES):
            for k, model in enumerate(models):
                result[study, kb, model] = raw[:, j, k]
    return result


def bands(delta):
    sigma = delta[1:].std(axis=0, ddof=1)
    assert (sigma > 0).all()
    bound = np.quantile(np.max(np.abs(delta[1:] - delta[0]) / sigma, axis=1), .95)
    return delta[0] - bound * sigma, delta[0] + bound * sigma, bound


def contrasts(blocks, means, regime, out, group, original=None):
    frozen = regime == "frozen"
    pairs = [(m, "Normal") for m in ARMS] if frozen else TUNE + EXTRA
    models = sorted({m for p in pairs for m in p})
    values = bootstrap(blocks, models, regime, group)
    for k, y in values.items():
        near(y[0], means.loc[k, "f1"])
    rows, diff = [], []
    for i, st in enumerate(STUDIES):
        for kb in SCALES:
            for arm, ctl in pairs:
                m, r = values[st, kb, arm], values[st, kb, ctl]
                diff.append((m - r) * 100)
                rows.append([st, kb, arm, ctl, m[0], r[0], group * 2.5, DRAWS,
                             261215 + 100 * group + i if frozen else 20261215])
    table = pd.DataFrame(rows, columns=["study", "kb", "arm", "control", "arm_F1",
                         "control_F1", "group_Mb", "draws", "rng"])
    delta = np.column_stack(diff)
    assert delta.shape == (DRAWS + 1, 48)
    table["delta_F1_pp"] = delta[0]
    table["point_low"], table["point_high"] = np.quantile(delta[1:], [.025, .975], axis=0)
    table["family48_low"], table["family48_high"], table["q48"] = bands(delta)
    if frozen:
        name = "frozen_48" if group == 4 else "frozen_48_2p5Mb"
    else:
        add = table.control.isin(["Normal", "Linear"]).values
        assert add.sum() == 12
        for mask, n in ((~add, 36), (add, 12)):
            table.loc[mask, "subset_size"] = n
            low, high, q = bands(delta[:, mask])
            table.loc[mask, "subset_low"] = low
            table.loc[mask, "subset_high"] = high
            table.loc[mask, "subset_q"] = q
        keys = ["study", "kb", "arm", "control"]
        cmp = table.loc[~add].set_index(keys).sort_index()
        expected = original.set_index(keys).sort_index()
        assert cmp.index.equals(expected.index)
        near(cmp[["delta_F1_pp", "subset_low", "subset_high", "subset_q"]],
             expected[["effect", "low", "high", "multiplier"]])
        save(table.loc[~add].copy(), out, "tuning_36")
        name = "tuning_48"
    save(table, out, name)
    print(name, len(table), "contrasts,", (table.delta_F1_pp < 0).sum(), "negative,",
          (table.family48_high < 0).sum(), "with simultaneous upper limits below zero")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--submission", type=Path, required=True,
                        help="Directory containing Transfer_checks.zip")
    parser.add_argument("--out", type=Path, required=True, help="New output directory")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(Path(__file__).with_name("inputs.json").read_text(encoding="utf-8"))
    with ZipFile(args.submission / "Transfer_checks.zip") as archive:
        files = dict(read_files(archive, manifest))
    for regime in ("frozen", "tuning"):
        frozen = regime == "frozen"
        prefix = "matched/" if frozen else "LocusConv_tuning/"
        ext = "" if frozen else ".gz"
        blocks = subset(files[prefix + "blocks.csv" + ext], regime)
        scores = subset(files[prefix + "scores.csv" + ext], regime)
        means = score_means(blocks, scores, files[prefix + "means.csv"], args.out, regime)
        errors = pd.concat([v for k, v in files.items() if k.startswith(prefix) and k.endswith("/errors.csv.gz")])
        common = matched_errors(regime, subset(errors, regime), scores, files["matched/support.csv"], args.out)
        assert set(map(tuple, blocks[CELL].values)) == common
        counts = blocks.groupby(CELL + ["kb"]).size()
        assert len(counts) == len(common) * len(SCALES) and counts.nunique() == 1
        assert not blocks.duplicated(CLUSTER + ["block"]).any()
        contrasts(blocks, means, regime, args.out, 4, files["LocusConv_tuning/intervals.csv"])
        if frozen:
            contrasts(blocks, means, regime, args.out, 1)
    print("Checked", len(manifest), "input tables and all 36 archived tuning intervals.")


if __name__ == "__main__":
    main()
