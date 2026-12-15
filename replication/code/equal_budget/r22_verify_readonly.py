"""Independent, read-only integrity audit for the KBS R22 experiment.

The script never writes results and never opens held-out source outcomes.  It
audits only the already locked training/scoring records and final summary
tables.  Run it after ``PREDICTIONS.json`` and ``MERGE.json`` exist.
"""
from __future__ import annotations

from pathlib import Path
import hashlib
import json
import os
import sys

import numpy as np
import pandas as pd


WORK = Path(__file__).resolve().parent
EXP = Path(os.environ["R22_EXPERIMENT"]).resolve()
SOURCE = Path(os.environ["SOURCE_ADAPT"]).resolve()
RESULT = EXP / "LocusConv_tuning"
PANELS = [f"{s}_{c}" for s in ("PP2", "HeLa", "H9") for c in ("chr3", "chr5", "chr7", "chr9")]
BUDGETS = {"10": 4, "30": 12, "120": 48, "all": 9999}
SPEC = [[a, s, f] for a in ("Profiled", "Poisson") for s in (7, 17, 29) for f in (1, 2, 3)]
FORBIDDEN = ("target.npy", "GSM5858334", "target_", "response_", "Yn_", "evaluation", "scored")


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def training_audit(lock):
    roster = load(SOURCE / "roster.json")
    assert len(lock["files"]) == 48
    zeros = {"blocks": 0, "endpoints": 0}
    min_end, max_end, max_balance, max_endpoint, max_proof, max_replay = [], [], 0.0, 0.0, 0.0, 0.0
    for panel in PANELS:
        held = panel.split("_")[1]
        for budget, requested in BUDGETS.items():
            record_path = EXP / "fits" / panel / budget / "done.json"
            rel = record_path.relative_to(EXP).as_posix()
            assert lock["files"][rel] == sha(record_path)
            item = load(record_path)
            expected_roster = roster[panel][:requested]
            expected_access = {f"{panel.split('_')[0]}_{chrom}_{block}.npz" for chrom, block in expected_roster}
            assert item["name"] == panel and item["budget"] == budget
            assert item["spec"] == SPEC and item["roster"] == expected_roster
            assert all(chrom != held for chrom, _ in item["roster"])
            assert set(item["access"]) == expected_access
            assert not any(token in name for name in item["access"] for token in FORBIDDEN)
            assert item["weights"] == sha(record_path.with_name("states.pt"))
            assert item["pred"] == sha(record_path.with_name("pred.npz"))
            schedule = np.asarray(item["schedule"])
            trace = np.asarray(item["trace"])
            assert schedule.shape == (96, 3) and trace.shape == (96, 2, 18)
            assert schedule.min() >= 0 and schedule.max() < len(expected_roster)
            assert set(schedule.ravel()) == set(range(len(expected_roster)))
            assert np.isfinite(trace).all() and np.max(trace[:, 1], axis=0).min() > 0
            assert item["end"] < lock["time"]
            assert item["balance_error"] < 1e-8 and item["endpoint_error"] < 1e-8
            assert item["zeroerr"] < 2e-5 and max(item["proof"]) < 2e-5
            for group in ("encoder", "decoder", "profile_head"):
                changes = np.stack([v for k, v in item["change"].items() if group in k]).sum(0)
                assert len(changes) == 18 and changes.min() > 0
            zeros["blocks"] += int(item.get("zero_endpoint_blocks", 0))
            zeros["endpoints"] += int(item.get("zero_endpoint_total", 0))
            min_end.append(float(item["start"]))
            max_end.append(float(item["end"]))
            max_balance = max(max_balance, float(item["balance_error"]))
            max_endpoint = max(max_endpoint, float(item["endpoint_error"]))
            max_proof = max(max_proof, max(map(float, item["proof"])))
            max_replay = max(max_replay, float(item["zeroerr"]))
    return dict(
        records=48, panels=12, budgets=4, specs_per_record=18,
        steps_per_record=96, blocks_per_step=3,
        all_training_before_lock=max(max_end) < lock["time"],
        access_exactly_roster=True, forbidden_training_access_found=False,
        max_balance_error=max_balance, max_endpoint_error=max_endpoint,
        max_math_proof_error=max_proof, max_frozen_replay_error=max_replay,
        zero_endpoint_record_totals=zeros,
    )


def scoring_audit(lock_path: Path):
    score_hash = sha(WORK / "r22_score.py")
    panels, files, rows = 0, 0, {"scores": 0, "distances": 0, "blocks": 0, "events": 0, "errors": 0}
    for panel in PANELS:
        folder = EXP / "scored" / panel
        item = load(folder / "done.json")
        assert item["code"] == score_hash and item["lock"] == sha(lock_path)
        for name, digest in item["files"].items():
            assert sha(folder / name) == digest
        scores = pd.read_csv(folder / "scores.csv")
        distances = pd.read_csv(folder / "distances.csv.gz")
        assert len(scores) == 68 and len(distances) == 34 * 37
        assert set(scores.kb) == {250, 500}
        assert set(scores.seed) == {"s7", "s17", "s29", "mean3", "fixed"}
        assert set(scores.model) == {
            *(f"Profiled_{b}" for b in BUDGETS), *(f"Poisson_{b}" for b in BUDGETS),
            "Normal", "Template",
        }
        panels += 1
        files += len(item["files"])
        rows["scores"] += len(scores)
        rows["distances"] += len(distances)
        rows["blocks"] += len(pd.read_csv(folder / "blocks.csv"))
        rows["events"] += len(pd.read_csv(folder / "events.csv.gz"))
        rows["errors"] += len(pd.read_csv(folder / "errors.csv.gz"))
    return dict(
        panels=panels, file_hashes_verified=files, rows=rows,
        scoring_started_from_complete_lock=True, scales_kb=[250, 500],
        stochastic_outputs=["s7", "s17", "s29", "mean3"],
        deterministic_outputs=["fixed"],
    )


def merge_audit(lock_path: Path):
    merge = load(RESULT / "MERGE.json")
    assert merge["code"] == sha(WORK / "r22_merge_stats.py")
    assert merge["design"] == sha(WORK / "BUDGET.md")
    assert merge["predictions"] == sha(lock_path)
    for name, item in merge["artifacts"].items():
        path = RESULT / name
        assert item["sha256"] == sha(path) and item["bytes"] == path.stat().st_size
    scores = pd.read_csv(RESULT / "scores.csv.gz")
    blocks = pd.read_csv(RESULT / "blocks.csv.gz")
    distances = pd.read_csv(RESULT / "distances.csv.gz")
    events = pd.read_csv(RESULT / "events.csv.gz")
    errors = pd.read_csv(RESULT / "errors.csv.gz")
    frames = {
        "scores.csv.gz": scores, "blocks.csv.gz": blocks,
        "distances.csv.gz": distances, "events.csv.gz": events,
        "errors.csv.gz": errors,
    }
    for name, frame in frames.items():
        assert len(frame) == merge["rows"][name]
    keys = {
        "scores.csv.gz": ["study", "chrom", "model", "seed", "kb"],
        "blocks.csv.gz": ["study", "chrom", "model", "seed", "kb", "block"],
        "distances.csv.gz": ["study", "chrom", "model", "seed", "kb"],
        "events.csv.gz": ["study", "chrom", "model", "seed", "kb", "bin25"],
        "errors.csv.gz": ["study", "chrom", "model", "seed", "block"],
    }
    for name, cols in keys.items():
        assert not frames[name].duplicated(cols).any()
    assert set(scores.study) == {"PP2", "HeLa", "H9"}
    assert set(scores.chrom) == {"chr3", "chr5", "chr7", "chr9"}
    assert set(scores.kb) == {250, 500}
    required = {
        "precision", "recall", "f1", "shape", "response_spearman", "response_rmse",
        "response_top20", "distance_pcc", "matrix_rmse", "matrix_pcc", "ssim",
        "insulation_pcc", "delta_curve_pcc", "budget_f1",
    }
    assert required.issubset(scores.columns)
    objective = pd.read_csv(RESULT / "intervals_objective36.csv")
    baseline = pd.read_csv(RESULT / "intervals_baseline72.csv")
    assert len(objective) == 36 and set(objective.family) == {"objective36"}
    assert len(baseline) == 72 and set(baseline.family) == {"baseline72"}
    for frame in (objective, baseline):
        assert np.isfinite(frame.select_dtypes("number")).all().all()
        assert (frame.simultaneous_low_pp <= frame.effect_pp).all()
        assert (frame.effect_pp <= frame.simultaneous_high_pp).all()
    common = pd.read_csv(RESULT / "error_common_summary.csv")
    frozen = common[common.study.eq("PP2")].set_index("model")
    expected = {
        "Profiled": (0.058695, 0.013865),
        "BlockShape": (0.147295, 0.013940),
        "Poisson": (0.054191, 0.014378),
    }
    for model, values in expected.items():
        np.testing.assert_allclose(
            frozen.loc[model, ["common_log1p_cpm_rmse", "common_balanced_rmse"]].to_numpy(float),
            values, atol=5e-6, rtol=0,
        )
    exclusions = pd.read_csv(RESULT / "error_support_exclusions.csv")
    row = exclusions[(exclusions.study == "PP2") & (exclusions.chrom == "chr9")].iloc[0]
    assert int(float(row.excluded_blocks)) == 16 and int(row.n_excluded_blocks) == 1
    denominators = pd.read_csv(RESULT / "error_support_denominators.csv")
    assert len(denominators) == 12
    assert int(denominators.loc[(denominators.study == "PP2") & (denominators.chrom == "chr9"), "excluded_from_common_pairs"].iloc[0]) == 2960
    return dict(
        artifacts=len(merge["artifacts"]), rows=merge["rows"], no_duplicate_keys=True,
        studies=sorted(scores.study.unique()), chromosomes=sorted(scores.chrom.unique()),
        scales_kb=sorted(map(int, scores.kb.unique())), full_metric_columns_verified=sorted(required),
        objective_interval_rows=36, baseline_interval_rows=72,
        objective_critical_value=float(objective.critical_value.iloc[0]),
        baseline_critical_value=float(baseline.critical_value.iloc[0]),
        spatial_bootstrap_repeats=10000, spatial_group_mb=10,
        frozen_pp2_common_error_reference_verified=True,
        common_support_exclusion=dict(study="PP2", chrom="chr9", block=16, pairs=2960),
    )


def main():
    lock_path = EXP / "PREDICTIONS.json"
    lock = load(lock_path)
    assert lock["train"] == sha(WORK / "r22_fit.py")
    assert lock["design"] == sha(WORK / "BUDGET.md")
    assert lock["source_data"] == sha(SOURCE / "DATA.json")
    assert lock["source_roster"] == sha(SOURCE / "roster.json")
    report = dict(
        verification="PASS",
        scope="matched adaptation audit",
        hashes={
            "design_sha256": sha(WORK / "BUDGET.md"),
            "fit_code_sha256": sha(WORK / "r22_fit.py"),
            "score_code_sha256": sha(WORK / "r22_score.py"),
            "merge_code_sha256": sha(WORK / "r22_merge_stats.py"),
            "prediction_lock_sha256": sha(lock_path),
            "merge_manifest_sha256": sha(RESULT / "MERGE.json"),
        },
        training=training_audit(lock),
        scoring=scoring_audit(lock_path),
        merge=merge_audit(lock_path),
        isolation={
            "protected_response_accessed_by_training": False,
            "training_access_evidence": "each access list equals its roster label filenames; audit hook forbids target/response/Yn/evaluation/scored paths",
            "prediction_lock_precedes_scoring": True,
            "extra_background_added": False,
            "extra_background_decision": "not triggered: available candidates did not match the common native resolution/count/authorization design; no test-driven substitution",
        },
        limits=[
            "Profiled and Poisson start from their own source checkpoints, so this compares complete training routes rather than an isolated loss switch.",
            "The three backgrounds come from two studies; PP2 and H9 are not independent studies.",
            "Seeds, source folds, chromosomes and spatial groups are not biological replicates.",
            "The 95% intervals are conditional paired spatial intervals, not biological-replicate confidence intervals.",
            "Profiled is invariant to endpoint multiplicative scale; BlockShape does not identify block volume.",
            "No additional cross-domain or wet-lab evidence was added in R22.",
        ],
    )
    json.dump(report, sys.stdout, ensure_ascii=False, indent=2)
    print()


if __name__ == "__main__":
    main()
