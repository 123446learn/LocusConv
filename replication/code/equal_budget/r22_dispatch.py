"""Run the frozen R22 adaptation grid and lock predictions before scoring.

This dispatcher never opens held-chromosome outcomes.  It only launches
``r22_fit.py`` and validates its training-side audit records.
"""
from pathlib import Path
import concurrent.futures as cf
import json
import os
import subprocess
import sys
import time

WORK = Path(__file__).resolve().parents[1] / "LocusConv_tuning" / "training"
sys.path.insert(0, str(WORK))
from adapt_data import CH, J, SEEDS, FOLDS, budgets, sha, studies, write  # noqa: E402

SOURCE = Path(os.environ["SOURCE_ADAPT"]).resolve()
OUT = Path(os.environ["R22_EXPERIMENT"]).resolve()
FIT = Path(__file__).resolve().with_name("r22_fit.py")
DESIGN = Path(__file__).resolve().with_name("BUDGET.md")
ORDER = [x for x in os.environ.get("R22_BUDGETS", "all,10,30,120").split(",") if x]
EXPECTED_SPEC = [[arm, seed, fold] for arm in ("Profiled", "Poisson")
                 for seed in SEEDS for fold in FOLDS]


def worker(task):
    study, chrom = task
    name = f"{study}_{chrom}"
    record = OUT / "fits" / name
    if not all((record / level / "done.json").exists() for level in ORDER):
        (OUT / "logs").mkdir(parents=True, exist_ok=True)
        log = OUT / "logs" / f"{name}.log"
        env = dict(os.environ)
        env["R22_BUDGETS"] = ",".join(ORDER)
        with log.open("w", encoding="utf-8") as stream:
            subprocess.run(
                [sys.executable, "-B", "-u", str(FIT), study, chrom],
                check=True, stdout=stream, stderr=subprocess.STDOUT, env=env,
            )
    print(name, "training complete", flush=True)


def validate_done(study, chrom, level):
    name = f"{study}_{chrom}"
    sub = OUT / "fits" / name / level
    rec = sub / "done.json"
    item = J(rec)
    roster = J(SOURCE / "roster.json")[name][:budgets[level]]
    assert item["name"] == name and item["budget"] == level
    assert item["train"] == sha(FIT) and item["design"] == sha(DESIGN)
    assert item["source_data"] == sha(SOURCE / "DATA.json")
    assert item["source_roster"] == sha(SOURCE / "roster.json")
    assert item["weights"] == sha(sub / "states.pt")
    assert item["pred"] == sha(sub / "pred.npz")
    assert item["roster"] == roster and all(row[0] != chrom for row in roster)
    assert set(item["access"]) == {f"{study}_{c}_{b}.npz" for c, b in roster}
    assert item["spec"] == EXPECTED_SPEC
    assert len(item["schedule"]) == len(item["trace"]) == 96
    assert len(item["trace"][0][0]) == len(EXPECTED_SPEC)
    assert item["zeroerr"] < 2e-5
    assert item["balance_error"] < 1e-8 and item["endpoint_error"] < 1e-8
    assert max(item["proof"]) < 2e-5
    return rec


def verify_lock(path):
    lock = J(path)
    assert lock["source_data"] == sha(SOURCE / "DATA.json")
    assert lock["source_roster"] == sha(SOURCE / "roster.json")
    assert lock["train"] == sha(FIT) and lock["design"] == sha(DESIGN)
    assert lock["budgets"] == ORDER and lock["spec"] == EXPECTED_SPEC
    for rel, digest in lock["files"].items():
        assert sha(OUT / rel) == digest
    assert len(lock["files"]) == len(studies) * len(CH) * len(ORDER)
    print("prediction lock verified", len(lock["files"]), flush=True)


if __name__ == "__main__":
    assert SOURCE != OUT
    OUT.mkdir(parents=True, exist_ok=True)
    lock_path = OUT / "PREDICTIONS.json"
    if lock_path.exists():
        verify_lock(lock_path)
        raise SystemExit(0)
    assert set(ORDER) == set(budgets), "R22 requires all four frozen budgets"
    tasks = [(study, chrom) for study in studies for chrom in CH]
    workers = int(os.environ.get("R22_WORKERS", "3"))
    assert 1 <= workers <= len(tasks)
    with cf.ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(worker, task) for task in tasks]
        for future in cf.as_completed(futures):
            future.result()
    files = {}
    for study, chrom in tasks:
        for level in ORDER:
            rec = validate_done(study, chrom, level)
            files[rec.relative_to(OUT).as_posix()] = sha(rec)
    assert len(files) == 48
    write(lock_path, dict(
        time=time.time(), files=files, source_data=sha(SOURCE / "DATA.json"),
        source_roster=sha(SOURCE / "roster.json"), train=sha(FIT),
        design=sha(DESIGN), budgets=ORDER, spec=EXPECTED_SPEC,
        workers=workers,
    ))
    verify_lock(lock_path)
