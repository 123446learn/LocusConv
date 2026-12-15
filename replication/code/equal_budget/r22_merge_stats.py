"""Merge R16/R19/R22 tables and compute the pre-specified R22 summaries.

The script retains every per-seed and per-chromosome row.  The primary means
use ensemble maps (or deterministic fixed baselines) and equal chromosome
weights.  F1 intervals use paired 10 Mb spatial groups and are conditional on
the observed maps; they are not biological-replicate confidence intervals.
"""
from pathlib import Path
from itertools import combinations
import hashlib
import json
import os
import sys

WORK = Path(__file__).resolve().parents[1] / "LocusConv_tuning" / "training"
sys.path.insert(0, str(WORK))
from adapt_data import *  # noqa: E402,F403

SOURCE = D
OUT = Path(os.environ["R22_EXPERIMENT"]).resolve()
RESULT = OUT / "LocusConv_tuning"
DESIGN = Path(__file__).resolve().with_name("BUDGET.md")

FROZEN = {"BlockShape", "Off", "Profiled", "Poisson", "Linear", "Normal", "Template"}
OLD_ADAPTED = {
    *(f"BlockShape_{level}" for level in budgets),
    *(f"Off_{level}" for level in budgets),
    *(f"Fit_{level}" for level in budgets),
}
NEW_ADAPTED = {
    *(f"Profiled_{level}" for level in budgets),
    *(f"Poisson_{level}" for level in budgets),
}
TABLES = ("scores.csv", "blocks.csv", "distances.csv.gz", "events.csv.gz", "errors.csv.gz")
KEYS = {
    "scores.csv": ["study", "chrom", "model", "seed", "kb"],
    "blocks.csv": ["study", "chrom", "model", "seed", "kb", "block"],
    "distances.csv.gz": ["study", "chrom", "model", "seed", "kb"],
    "events.csv.gz": ["study", "chrom", "model", "seed", "kb", "bin25"],
    "errors.csv.gz": ["study", "chrom", "model", "seed", "block"],
}


def read_checked(folder, filename):
    record = J(folder / "done.json")
    assert record["files"][filename] == sha(folder / filename)
    return pd.read_csv(folder / filename), record


def merge_tables():
    RESULT.mkdir(parents=True, exist_ok=True)
    lock_new = J(OUT / "PREDICTIONS.json")
    assert lock_new["design"] == sha(DESIGN) and len(lock_new["files"]) == 48
    rows = {}
    for filename in TABLES:
        pieces = []
        for study in studies:
            for chrom in CH:
                name = f"{study}_{chrom}"
                frozen, _ = read_checked(M / "scored" / name, filename)
                old, _ = read_checked(SOURCE / "scored" / name, filename)
                new, rec = read_checked(OUT / "scored" / name, filename)
                assert rec["code"] == sha(Path(__file__).resolve().with_name("r22_score.py"))
                assert rec["lock"] == sha(OUT / "PREDICTIONS.json")
                frozen = frozen[frozen.model.isin(FROZEN)]
                old = old[old.model.isin(OLD_ADAPTED)]
                new = new[new.model.isin(NEW_ADAPTED)]
                assert set(frozen.model) == FROZEN
                assert set(old.model) == OLD_ADAPTED
                assert set(new.model) == NEW_ADAPTED
                pieces.extend((frozen, old, new))
        frame = pd.concat(pieces, ignore_index=True)
        assert not frame.duplicated(KEYS[filename]).any()
        path = RESULT / (filename if filename.endswith(".gz") else filename + ".gz")
        frame.to_csv(
            path, index=False,
            compression={"method": "gzip", "mtime": 0, "compresslevel": 2},
        )
        rows[path.name] = len(frame)
        print(filename, frame.shape, flush=True)
    assert rows["scores.csv.gz"] == 12 * 180
    assert rows["distances.csv.gz"] == 12 * 90 * 37
    return rows


def verify_internal(scores, blocks_frame, distances):
    ids = ["study", "chrom", "model", "seed", "kb"]
    aggregate = blocks_frame.groupby(ids)[["tp", "calls", "truth"]].sum().sort_index()
    indexed = scores.set_index(ids).sort_index()
    assert aggregate.index.equals(indexed.index)
    np.testing.assert_array_equal(aggregate, indexed[aggregate.columns])
    np.testing.assert_allclose(
        2 * aggregate.tp / (aggregate.calls + aggregate.truth), indexed.f1,
        atol=1e-11,
    )
    assert (blocks_frame.groupby(["study", "chrom", "kb", "block"]).truth.nunique() == 1).all()
    assert (scores.groupby(["study", "chrom", "kb"])[["n_pairs", "truth", "blocks"]].nunique() == 1).all().all()
    distance_ids = ["study", "chrom", "model", "seed"]
    assert (distances.groupby(distance_ids).kb.nunique() == 37).all()
    observed = distances.groupby(distance_ids).r.mean().sort_index()
    scored = scores.groupby(distance_ids).distance_pcc.first().sort_index()
    assert observed.index.equals(scored.index)
    np.testing.assert_allclose(observed, scored, atol=1e-9)


def save_summaries(scores, errors):
    selected = scores[scores.seed.isin(["mean3", "fixed"])].copy()
    per_chrom = selected.sort_values(["study", "model", "kb", "chrom"])
    per_chrom.to_csv(RESULT / "means_per_chromosome.csv", index=False)
    means = selected.groupby(["study", "model", "kb"], as_index=False).mean(numeric_only=True)
    means.to_csv(RESULT / "means.csv", index=False)

    per_seed = scores[scores.seed.isin(["s7", "s17", "s29", "fixed"])].groupby(
        ["study", "model", "seed", "kb"], as_index=False
    ).mean(numeric_only=True)
    per_seed.to_csv(RESULT / "means_per_seed.csv", index=False)
    save_error_summaries(scores, errors)


def _primary_error_rows(frame):
    """Match manuscript S22: stochastic source seeds, plus fixed baselines."""
    return frame[frame.seed.isin(["s7", "s17", "s29", "fixed"])].copy()


def _common_balanceable_rows(errors):
    """Return the model-independent common/balanceable block intersection."""
    primary = _primary_error_rows(errors)
    keep = []
    audit = []
    for (study, chrom), panel in primary.groupby(["study", "chrom"], sort=True):
        identities = panel[["model", "seed"]].drop_duplicates()
        expected = len(identities)
        for block, part in panel.groupby("block", sort=True):
            complete = len(part[["model", "seed"]].drop_duplicates()) == expected
            assert part.pairs.nunique() == 1
            # The ICE-supported pair count can differ by predicted map because
            # an active row/column may disappear after balancing.  Common
            # support therefore requires every route to have a positive
            # denominator, while each route keeps its own balanced_pairs weight.
            balanceable = int(part.balanced_pairs.min()) > 0
            if complete and balanceable:
                keep.append((study, chrom, int(block)))
            audit.append(dict(
                study=study, chrom=chrom, block=int(block),
                present_model_seed=len(part[["model", "seed"]].drop_duplicates()),
                expected_model_seed=expected, pairs=int(part.pairs.iloc[0]),
                min_balanced_pairs=int(part.balanced_pairs.min()),
                max_balanced_pairs=int(part.balanced_pairs.max()),
                complete=complete, balanceable=balanceable,
                included_common=complete and balanceable,
            ))
    keys = set(keep)
    mask = [tuple(row) in keys for row in primary[["study", "chrom", "block"]].itertuples(index=False, name=None)]
    common = primary.loc[mask].copy()
    assert len(common) and common.balanced_pairs.min() > 0
    return common, pd.DataFrame(audit)


def _weighted_error_by_chrom_seed(common):
    rows = []
    ids = ["study", "chrom", "model", "seed"]
    for key, part in common.groupby(ids, sort=True):
        pair_denom = int(part.pairs.sum())
        balanced_denom = int(part.balanced_pairs.sum())
        assert pair_denom > 0 and balanced_denom > 0
        rows.append(dict(
            **dict(zip(ids, key)), common_blocks=part.block.nunique(),
            pairs_denominator=pair_denom,
            balanced_pairs_denominator=balanced_denom,
            common_log1p_cpm_rmse=float(np.sqrt(
                np.sum(part.log1p_cpm_rmse ** 2 * part.pairs) / pair_denom
            )),
            common_balanced_rmse=float(np.sqrt(
                np.sum(part.balanced_rmse ** 2 * part.balanced_pairs) / balanced_denom
            )),
            aggregation=(
                "within chromosome: sqrt(sum(block_RMSE^2 * denominator) / "
                "sum(denominator)); common balanceable blocks only"
            ),
        ))
    return pd.DataFrame(rows)


def _summary_equal_chrom_seed(per_chrom):
    rows = []
    for (study, model), part in per_chrom.groupby(["study", "model"], sort=True):
        rows.append(dict(
            study=study, model=model,
            common_log1p_cpm_rmse=part.common_log1p_cpm_rmse.mean(),
            common_balanced_rmse=part.common_balanced_rmse.mean(),
            n_chrom_seed=len(part), n_chrom=part.chrom.nunique(),
            n_seed=part.seed.nunique(),
            total_pairs_descriptive=int(part.pairs_denominator.sum()),
            total_balanced_pairs_descriptive=int(part.balanced_pairs_denominator.sum()),
            aggregation=(
                "equal mean over chromosome-by-seed RMSE values; s7/s17/s29 "
                "for stochastic models and fixed for deterministic baselines"
            ),
        ))
    return pd.DataFrame(rows)


def _full_support_log_rmse(scores):
    """Use matrix_rmse, which is evaluated on every retained matrix pair."""
    primary = scores[scores.seed.isin(["s7", "s17", "s29", "fixed"])].copy()
    check = primary.groupby(["study", "chrom", "model", "seed"])[
        ["matrix_rmse", "n_pairs"]
    ].nunique()
    assert (check == 1).all().all(), "matrix errors must be identical at 250/500 kb"
    full = primary[primary.kb == 250][
        ["study", "chrom", "model", "seed", "n_pairs", "matrix_rmse"]
    ].rename(columns={
        "n_pairs": "full_pairs_denominator",
        "matrix_rmse": "full_support_log1p_cpm_rmse",
    })
    full["support"] = (
        "all retained matrix pairs, including blocks without a structural profile"
    )
    summary = full.groupby(["study", "model"], as_index=False).agg(
        full_support_log1p_cpm_rmse=("full_support_log1p_cpm_rmse", "mean"),
        n_chrom_seed=("chrom", "size"), n_chrom=("chrom", "nunique"),
        n_seed=("seed", "nunique"),
        total_full_pairs_descriptive=("full_pairs_denominator", "sum"),
    )
    summary["aggregation"] = (
        "equal mean over chromosome-by-seed full-support log1p CPM RMSE values"
    )
    return full, summary


def _support_denominators(scores, common, audit):
    full = scores[scores.kb == 250].groupby(["study", "chrom"], as_index=False).agg(
        full_pairs=("n_pairs", "first")
    )
    unique_blocks = common.drop_duplicates(["study", "chrom", "block"])
    common_den = unique_blocks.groupby(["study", "chrom"], as_index=False).agg(
        common_blocks=("block", "nunique"), common_pairs=("pairs", "sum"),
    )
    balanced_route = common.groupby(
        ["study", "chrom", "model", "seed"], as_index=False
    ).balanced_pairs.sum()
    balanced_range = balanced_route.groupby(["study", "chrom"], as_index=False).agg(
        min_common_balanced_pairs=("balanced_pairs", "min"),
        max_common_balanced_pairs=("balanced_pairs", "max"),
    )
    common_den = common_den.merge(
        balanced_range, on=["study", "chrom"], validate="one_to_one"
    )
    out = full.merge(common_den, on=["study", "chrom"], how="left", validate="one_to_one")
    out["excluded_from_common_pairs"] = out.full_pairs - out.common_pairs
    assert (out.excluded_from_common_pairs >= 0).all()
    exclusions = []
    for study in studies:
        for chrom in CH:
            record = J(OUT / "scored" / f"{study}_{chrom}" / "done.json")
            failed = [int(x) for x in record["failed"]]
            extra = audit[
                (audit.study == study) & (audit.chrom == chrom) &
                (~audit.included_common)
            ].block.astype(int).tolist()
            excluded = sorted(set(failed + extra))
            row = out[(out.study == study) & (out.chrom == chrom)].iloc[0]
            exclusions.append(dict(
                study=study, chrom=chrom,
                excluded_blocks=";".join(map(str, excluded)),
                n_excluded_blocks=len(excluded),
                excluded_from_common_pairs=int(row.excluded_from_common_pairs),
                reason=(
                    "no finite structural profile or non-balanceable block; "
                    "retained in full-support matrix_rmse"
                ) if excluded else "none",
            ))
    return out, pd.DataFrame(exclusions)


def _validate_frozen_pp2_reference(summary):
    expected = {
        "Profiled": (0.05870, 0.01386),
        "BlockShape": (0.14729, 0.01394),
        "Poisson": (0.05419, 0.01438),
    }
    found = summary[summary.study == "PP2"].set_index("model")
    for model, target in expected.items():
        actual = found.loc[model, [
            "common_log1p_cpm_rmse", "common_balanced_rmse"
        ]].to_numpy(dtype=float)
        np.testing.assert_allclose(actual, target, atol=5e-5, rtol=0)


def save_error_summaries(scores, errors):
    # Descriptive legacy view: every block receives equal weight.  It is kept
    # explicitly labelled and is not the S22 estimand.
    primary = _primary_error_rows(errors)
    block_equal = primary.groupby(
        ["study", "chrom", "model", "seed"], as_index=False
    ).agg(
        blocks=("block", "nunique"), pairs_descriptive=("pairs", "sum"),
        balanced_pairs_descriptive=("balanced_pairs", "sum"),
        block_equal_raw_cpm_rmse=("raw_cpm_rmse", "mean"),
        block_equal_log1p_cpm_rmse=("log1p_cpm_rmse", "mean"),
        block_equal_balanced_rmse=("balanced_rmse", "mean"),
    )
    block_equal["aggregation"] = "unweighted arithmetic mean of block-level RMSE values"
    block_equal.to_csv(RESULT / "error_block_equal_by_chrom_seed.csv", index=False)
    block_summary = block_equal.groupby(["study", "model"], as_index=False).agg(
        block_equal_raw_cpm_rmse=("block_equal_raw_cpm_rmse", "mean"),
        block_equal_log1p_cpm_rmse=("block_equal_log1p_cpm_rmse", "mean"),
        block_equal_balanced_rmse=("block_equal_balanced_rmse", "mean"),
        n_chrom_seed=("chrom", "size"), n_chrom=("chrom", "nunique"),
        n_seed=("seed", "nunique"),
    )
    block_summary["aggregation"] = (
        "descriptive only: equal block mean within chromosome, then equal chromosome/seed mean"
    )
    block_summary.to_csv(RESULT / "error_block_equal_summary.csv", index=False)
    # Compatibility filename, now carrying an explicit aggregation label.
    block_summary.to_csv(RESULT / "error_means.csv", index=False)

    common, audit = _common_balanceable_rows(errors)
    common_by = _weighted_error_by_chrom_seed(common)
    common_summary = _summary_equal_chrom_seed(common_by)
    _validate_frozen_pp2_reference(common_summary)
    common_by.to_csv(RESULT / "error_common_by_chrom_seed.csv", index=False)
    common_summary.to_csv(RESULT / "error_common_summary.csv", index=False)
    audit.to_csv(RESULT / "error_common_block_audit.csv", index=False)

    full_by, full_summary = _full_support_log_rmse(scores)
    full_by.to_csv(RESULT / "error_full_support_by_chrom_seed.csv", index=False)
    full_summary.to_csv(RESULT / "error_full_support_summary.csv", index=False)

    denominators, exclusions = _support_denominators(scores, common, audit)
    pp2_chr9 = exclusions[(exclusions.study == "PP2") & (exclusions.chrom == "chr9")].iloc[0]
    assert "16" in pp2_chr9.excluded_blocks.split(";"), pp2_chr9.to_dict()
    denominators.to_csv(RESULT / "error_support_denominators.csv", index=False)
    exclusions.to_csv(RESULT / "error_support_exclusions.csv", index=False)


def bootstrap_weights(blocks_frame, repeats=10000):
    rng = np.random.default_rng(20261215)
    weights = {}
    for study in studies:
        for chrom, frame in blocks_frame[blocks_frame.study == study].groupby("chrom", sort=True):
            number = (frame.block // 4).nunique()
            weights[study, chrom] = np.vstack([
                np.ones(number),
                rng.multinomial(number, [1 / number] * number, size=repeats),
            ])
    return weights


def contrast_draws(blocks_frame, weights, study, kb, arm, control):
    models = [arm, control]
    all_chrom = []
    frame0 = blocks_frame[
        (blocks_frame.study == study) & (blocks_frame.kb == kb) &
        (blocks_frame.seed.isin(["mean3", "fixed"])) &
        (blocks_frame.model.isin(models))
    ]
    for chrom in CH:
        frame = frame0[frame0.chrom == chrom].copy()
        table = frame.groupby([frame.block // 4, "model"])[
            ["tp", "calls", "truth"]
        ].sum().unstack("model")
        table = table.reindex(columns=pd.MultiIndex.from_product([
            ["tp", "calls", "truth"], models
        ]))
        assert table.notna().all().all()
        array = table.to_numpy()
        tp, calls0, truth = (weights[study, chrom] @ array).reshape(
            len(weights[study, chrom]), 3, 2
        ).transpose(1, 0, 2)
        all_chrom.append(2 * tp / (calls0 + truth))
    mean_f1 = np.mean(all_chrom, axis=0)
    return 100 * (mean_f1[:, 0] - mean_f1[:, 1])


def simultaneous_family(blocks_frame, family_name, contrasts):
    weights = bootstrap_weights(blocks_frame)
    meta, draws = [], []
    for study in studies:
        for kb in (250, 500):
            for arm, control in contrasts:
                values = contrast_draws(blocks_frame, weights, study, kb, arm, control)
                draws.append(values)
                meta.append(dict(
                    family=family_name, study=study, kb=kb,
                    arm=arm, control=control, effect_pp=values[0],
                ))
    matrix0 = np.stack(draws, axis=1)
    sd = matrix0[1:].std(axis=0, ddof=1)
    assert np.isfinite(matrix0).all() and np.all(sd > 0)
    critical = np.quantile(
        np.max(np.abs((matrix0[1:] - matrix0[0]) / sd), axis=1), .95
    )
    out = pd.DataFrame(meta)
    out["spatial_se_pp"] = sd
    out["critical_value"] = critical
    out["pointwise_low_pp"] = np.quantile(matrix0[1:], .025, axis=0)
    out["pointwise_high_pp"] = np.quantile(matrix0[1:], .975, axis=0)
    out["simultaneous_low_pp"] = matrix0[0] - critical * sd
    out["simultaneous_high_pp"] = matrix0[0] + critical * sd
    return out


def intervals(blocks_frame):
    objectives = ["Off_all", "BlockShape_all", "Profiled_all", "Poisson_all"]
    objective_pairs = [
        ("Profiled_all", "Poisson_all"),
        ("Profiled_all", "BlockShape_all"),
        ("Profiled_all", "Off_all"),
        ("BlockShape_all", "Poisson_all"),
        ("BlockShape_all", "Off_all"),
        ("Poisson_all", "Off_all"),
    ]
    assert {frozenset(x) for x in objective_pairs} == {
        frozenset(x) for x in combinations(objectives, 2)
    }
    objective = simultaneous_family(blocks_frame, "objective36", objective_pairs)
    assert len(objective) == 36
    objective.to_csv(RESULT / "intervals_objective36.csv", index=False)

    baseline_pairs = [
        (arm, control)
        for arm in ("BlockShape_all", "Profiled_all", "Poisson_all")
        for control in ("Normal", "Linear", "Template", "Fit_all")
    ]
    baseline = simultaneous_family(blocks_frame, "baseline72", baseline_pairs)
    assert len(baseline) == 72
    baseline.to_csv(RESULT / "intervals_baseline72.csv", index=False)
    print(
        "interval families", len(objective), len(baseline),
        "critical values", objective.critical_value.iloc[0], baseline.critical_value.iloc[0],
        flush=True,
    )


def diagnostics():
    histories, updates = [], []
    prediction_lock = J(OUT / "PREDICTIONS.json")
    for rel, digest in prediction_lock["files"].items():
        path = OUT / rel
        assert sha(path) == digest
        item = J(path)
        trace = np.asarray(item["trace"])
        assert trace.shape == (96, 2, 18) and np.isfinite(trace).all()
        histories.append(dict(
            study=item["name"].split("_")[0], chrom=item["name"].split("_")[1],
            level=item["budget"], mb=2.5 * len(item["roster"]),
            pairs=item["pairs"], raw_target_count=item.get("counts"),
            weighted_target_sum=item.get("weighted_target_sum"),
            zero_endpoint_blocks=item.get("zero_endpoint_blocks", 0),
            zero_endpoint_total=item.get("zero_endpoint_total", 0),
            balance_error=item["balance_error"], endpoint_error=item["endpoint_error"],
            replay=item["zeroerr"], proof=max(item["proof"]),
            weights=item["weights"], predictions=item["pred"],
        ))
        for index, (arm, seed, fold0) in enumerate(item["spec"]):
            updates.append(dict(
                study=item["name"].split("_")[0], chrom=item["name"].split("_")[1],
                level=item["budget"], arm=arm, seed=seed, fold=fold0,
                first=trace[0, 0, index], last=trace[-1, 0, index],
                maxgrad=trace[:, 1, index].max(),
                encoder_change=item["change"]["src.encoder.local.weight"][index],
                decoder_change=item["change"]["src.decoder.0.weight"][index],
                head_change=item["change"]["src.profile_head.0.weight"][index],
            ))
    pd.DataFrame(histories).to_csv(RESULT / "budgets.csv", index=False)
    pd.DataFrame(updates).to_csv(RESULT / "updates.csv", index=False)


if __name__ == "__main__":
    rows = merge_tables()
    scores = pd.read_csv(RESULT / "scores.csv.gz")
    blocks_frame = pd.read_csv(RESULT / "blocks.csv.gz")
    distances = pd.read_csv(RESULT / "distances.csv.gz")
    errors = pd.read_csv(RESULT / "errors.csv.gz")
    verify_internal(scores, blocks_frame, distances)
    save_summaries(scores, errors)
    intervals(blocks_frame)
    diagnostics()
    artifacts = {}
    for path in sorted(RESULT.iterdir()):
        if path.is_file() and path.name != "MERGE.json":
            artifacts[path.name] = dict(sha256=sha(path), bytes=path.stat().st_size)
    write(RESULT / "MERGE.json", dict(
        code=sha(Path(__file__)), design=sha(DESIGN),
        predictions=sha(OUT / "PREDICTIONS.json"), rows=rows,
        artifacts=artifacts,
        estimand="equal-chromosome mean; ensemble maps or deterministic baselines",
        uncertainty="paired 10 Mb spatial-group bootstrap; conditional, not biological-replicate CI",
    ))
    print("R22 merge and statistics verified", len(artifacts), "artifacts", flush=True)
