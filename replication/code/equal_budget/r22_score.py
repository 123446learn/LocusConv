"""Score locked R22 Profiled and Poisson predictions with the released loop.

Held-chromosome outcomes are first opened inside ``process`` and only after a
complete, hash-verified ``PREDICTIONS.json`` exists.  This file therefore must
not be used as a training helper.
"""
from pathlib import Path
import concurrent.futures as cf
import os
import subprocess
import sys
import time

WORK = Path(__file__).resolve().parents[1] / "LocusConv_tuning" / "training"
sys.path.insert(0, str(WORK))
from adapt_data import *  # noqa: E402,F403
from metrics import *  # noqa: E402,F403
from evaluate import curves, balance, local_error  # noqa: E402
from linear import average  # noqa: E402
from threadpoolctl import threadpool_limits  # noqa: E402

SOURCE = D
OUT = Path(os.environ["R22_EXPERIMENT"]).resolve()
ARMS = ("Profiled", "Poisson")


def verify_prediction_lock():
    p = OUT / "PREDICTIONS.json"
    assert p.exists(), "predictions must be locked before held-label scoring"
    pin = J(p)
    assert pin["source_data"] == sha(SOURCE / "DATA.json")
    assert pin["source_roster"] == sha(SOURCE / "roster.json")
    assert len(pin["files"]) == 48
    for rel, digest in pin["files"].items():
        assert sha(OUT / rel) == digest
    return pin


def compute(study, chrom, pp, valid, normal, target, maps, template, failed):
    n = len(valid)
    blocks0 = np.setdiff1d(np.unique(pp[:, 0] // 100), failed)
    distance = np.diff(pp, axis=1).ravel()
    for method in sorted({method for method, seed in maps if seed != "fixed"}):
        maps[method, "mean3"] = np.mean(
            [maps[method, f"s{seed}"] for seed in SEEDS], axis=0
        )
    maps["Normal", "fixed"] = normal
    maps["Template", "fixed"] = template
    truth_curve = curves(study, pp, valid, blocks0, target)
    target_balanced = balance(study, pp, valid, blocks0, target)
    normal_curve = curves(study, pp, valid, blocks0, normal)
    ssim_state = ssim_prepare(n, pp, np.log1p(target))
    left, right = edges(pp, n)
    by_distance = {k: np.flatnonzero(distance == k) for k in range(2, 39)}
    raw = {}
    scores, dist, calls_list, events, losses = [], [], [], [], []
    stack = {"pp": pp.astype("i"), "N": normal, "Y": target}
    for window in (10, 20):
        raw[window] = valid & np.isfinite(truth_curve[window]) & np.isfinite(normal_curve[window])
        assert raw[window].sum() > 0
        stack[f"valid_{window}"] = raw[window]
        stack[f"Y_{window}"] = truth_curve[window]
        stack[f"N_{window}"] = normal_curve[window]
    for (method, seed), values in maps.items():
        meta = dict(study=study, chrom=chrom, model=method, seed=seed)
        pred_curve = curves(study, pp, valid, blocks0, values)
        pred_balanced = balance(study, pp, valid, blocks0, values)
        losses.extend([
            {**meta, **row}
            for row in local_error(pp, blocks0, values, target, pred_balanced, target_balanced)
        ])
        matrix_stats = stats(
            target, values, normal, pp, ssim_state, by_distance,
            left, right, meta, dist,
        )
        if seed in ("mean3", "fixed"):
            stack[method] = values
        for window, ok in raw.items():
            kb = 25 * window
            assert np.isfinite(pred_curve[window][ok]).all()
            if seed in ("mean3", "fixed"):
                stack[f"{method}_{window}"] = pred_curve[window]
            meta_window = dict(**meta, kb=kb)
            predicted = calls(pred_curve[window], ok)
            truth = calls(truth_curve[window], ok)
            normal_calls = calls(normal_curve[window], ok)
            fixed = set(budget_candidates(pred_curve[window], ok, len(normal_calls)))
            structural_stats = structural(
                pred_curve[window], truth_curve[window], normal_curve[window], ok
            )
            assert np.isclose(
                structural_stats["fixed_budget_boundary_recall"],
                len(fixed & truth) / len(truth),
            )
            scores.append(dict(
                **meta_window, n_pairs=len(pp), blocks=len(blocks0),
                **structural_stats, **matrix_stats,
                budget_tp=len(fixed & truth),
                budget_precision=len(fixed & truth) / len(fixed),
                budget_f1=2 * len(fixed & truth) / (len(fixed) + len(truth)),
            ))
            for pos in sorted(truth | predicted | fixed | normal_calls):
                events.append(dict(
                    **meta_window, bin25=pos, truth=int(pos in truth),
                    default=int(pos in predicted), fixed=int(pos in fixed),
                    normal=int(pos in normal_calls),
                ))
            for block in blocks0:
                region = set(range(block * 100, block * 100 + 100))
                local_truth = truth & region
                calls_list.append(dict(
                    **meta_window, block=block,
                    centers=ok[block * 100:block * 100 + 100].sum(),
                    truth=len(local_truth), tp=len(local_truth & predicted),
                    calls=len(region & predicted), budget_tp=len(local_truth & fixed),
                    budget_calls=len(region & fixed),
                ))
    return (scores, dist, calls_list, events, losses), stack


def process(study, chrom):
    configure()
    pin = verify_prediction_lock()
    name = f"{study}_{chrom}"
    out = OUT / "scored" / name
    out.mkdir(parents=True, exist_ok=True)
    done = out / "done.json"
    if done.exists():
        item = J(done)
        assert item["code"] == sha(Path(__file__))
        assert item["lock"] == sha(OUT / "PREDICTIONS.json")
        assert all(sha(out / rel) == digest for rel, digest in item["files"].items())
        return
    record = lock["records"][name]
    source_input = M / f"{name}_input.npz"
    assert sha(source_input) == record["input"]
    with np.load(source_input) as inp:
        pp, normal, valid = inp["pp"], inp["N"], inp["valid"]
    maps = {}
    for level in budgets:
        sub = OUT / "fits" / name / level
        train_record = sub / "done.json"
        rel = train_record.relative_to(OUT).as_posix()
        assert pin["files"][rel] == sha(train_record)
        item = J(train_record)
        assert item["pred"] == sha(sub / "pred.npz") and item["end"] < pin["time"]
        with np.load(sub / "pred.npz") as pred:
            for arm in ARMS:
                for seed in SEEDS:
                    maps[f"{arm}_{level}", f"s{seed}"] = pred[f"{arm}_s{seed}"]

    # First held-out-label access in this script: it occurs after the complete
    # prediction lock and every training record above have been verified.
    outcome, key, source_record = fetch(
        study, chrom, dict(H9="target", PP2="response", HeLa="Yn")[study]
    )
    assert int(outcome["length"]) == record["length"] and len(outcome["valid"]) == len(valid)
    counts0 = counts(pp, key, outcome)
    target = counts0 * 1e6 / float(outcome["depth"])
    if study == "H9":
        with np.load(ROOT / "evaluation" / f"H9_{chrom}.npz") as z:
            assert np.array_equal(z["pp"], pp) and np.allclose(z["Y"], target, atol=1e-8)
    n = len(valid)
    all_blocks = np.unique(pp[:, 0] // 100)
    reference, failed = blockprofiles(pp, valid, all_blocks, target)
    normal_profiles, normal_error = blockprofiles(pp, valid, all_blocks, normal)
    assert not normal_error
    missing = [
        int((valid & np.isfinite(normal_profiles[w]) & ~np.isfinite(reference[w])).sum())
        for w in (10, 20)
    ]
    mask_difference = int((~outcome["valid"][pp].all(axis=1)).sum())
    distance = pp[:, 1] - pp[:, 0]
    template = .5 * (normal + average(normal, distance)[distance])
    keep = outcome["valid"][pp].all(1)
    valid = valid & outcome["valid"]
    pp, normal, target, template = [x[keep] for x in (pp, normal, target, template)]
    maps = {key0: value[keep] for key0, value in maps.items()}
    assert np.array_equal(np.unique(pp[:, 0] // 100), all_blocks)
    reference, failed = blockprofiles(pp, valid, all_blocks, target)
    normal_profiles, normal_error = blockprofiles(pp, valid, all_blocks, normal)
    assert not normal_error
    eligible = [
        int((valid & np.isfinite(normal_profiles[w]) & np.isfinite(reference[w])).sum())
        for w in (10, 20)
    ]
    status = dict(
        eligible=eligible, retained=len(pp), study=study, chrom=chrom,
        treated_hash=source_record["sha256"], depth=int(outcome["depth"]),
        failed=failed, missing_centers=missing, treated_mask_diff=mask_difference,
        code=sha(Path(__file__)), lock=sha(OUT / "PREDICTIONS.json"),
    )
    write(out / "status.json", status)
    assert len(failed) < len(all_blocks)
    result, stack = compute(
        study, chrom, pp, valid, normal, target, maps, template, failed
    )
    files = {}
    for data, stem in zip(result, ("scores", "distances", "blocks", "events", "errors")):
        suffix = ".csv.gz" if stem in ("events", "distances", "errors") else ".csv"
        path = out / (stem + suffix)
        pd.DataFrame(data).to_csv(
            path, index=False, lineterminator="\n",
            compression={"method": "gzip", "mtime": 0}
            if stem in ("events", "distances", "errors") else None,
        )
        files[path.name] = sha(path)

    # Recompute the unchanged controls and require exact agreement with R16.
    old = M / "scored" / name
    previous = J(old / "done.json")
    assert all(previous[key0] == status[key0] for key0 in (
        "treated_hash", "depth", "retained", "eligible", "failed"
    ))
    assert len(result[0]) == 68 and len(result[1]) == 34 * 37
    current_scores = pd.read_csv(out / "scores.csv")
    old_scores = pd.read_csv(old / "scores.csv")
    keys = ["model", "kb"]
    cols = ["calls", "tp", "truth", "f1", "shape", "distance_pcc", "response_rmse"]
    def controls(frame):
        return frame.query("model in ('Normal','Template')").set_index(keys).sort_index()[cols]
    pd.testing.assert_frame_equal(
        controls(current_scores), controls(old_scores), atol=1e-10, rtol=1e-9
    )
    if chrom == "chr3":
        block = int(all_blocks[0])
        start = block * 100 + 10
        selected = (pp[:, 0] >= start) & (pp[:, 1] < start + 80)
        np.savez(
            out / "plot.npz", lo=start,
            **{key0: value[selected] for key0, value in stack.items() if len(value) == len(selected)},
        )
        files["plot.npz"] = sha(out / "plot.npz")
    write(done, dict(**status, files=files))
    print("verified", name, flush=True)


if __name__ == "__main__":
    if len(sys.argv) > 1:
        with threadpool_limits(limits=1):
            process(*sys.argv[1:])
    else:
        verify_prediction_lock()
        workers = int(os.environ.get("R22_SCORE_WORKERS", "5"))
        with cf.ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [
                pool.submit(
                    subprocess.run,
                    [sys.executable, "-B", str(Path(__file__).resolve()), study, chrom],
                    check=True,
                )
                for study in studies for chrom in CH
            ]
            for future in cf.as_completed(futures):
                future.result()
