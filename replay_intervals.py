"""Recover the paired bootstrap estimates and intervals using the article's analysis code."""
from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import zipfile

import check


ROOT = Path(__file__).resolve().parent
INPUTS = ("RESULTS.json", "metrics.csv", "blocks.csv", "errors.csv",
          "distances.csv", "events.csv.gz")
TABLES = ("terms", "groups", "per_fit_scores", "per_fit_errors", "macro",
          "chromosome", "seed", "mean_map", "errors", "effects", "average_effects")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tables", type=Path, default=ROOT / "Electronic_tables.zip")
    parser.add_argument("--output", type=Path, required=True, help="A new directory")
    args = parser.parse_args()
    if not __debug__:
        parser.error("Use standard Python with assertions enabled.")
    bundle = args.tables.resolve()
    expected = check.readj(ROOT / "companions.json")["tables_sha256"]
    if check.sha(bundle) != expected:
        parser.error("Electronic_tables.zip differs from the reference bundle.")
    target = args.output.resolve()
    if target == ROOT or target.exists():
        parser.error("Use a new output directory.")
    target.mkdir(parents=True)
    stats = {}
    with tempfile.TemporaryDirectory(dir=target) as folder:
        temp = Path(folder)
        with zipfile.ZipFile(bundle) as z:
            for series in ("all_results", "nested_results"):
                (temp / series).mkdir()
                for name in INPUTS:
                    (temp / series / name).write_bytes(z.read(f"{series}/{name}"))
            for item in TABLES:
                (temp / f"{item}.csv").write_bytes(z.read(f"summaries/nested/{item}.csv"))
        env = os.environ.copy()
        for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
            env[name] = "1"
        subprocess.run(
            [sys.executable, "-B", str(ROOT / "legacy" / "nested_effects.py"),
             "--base", str(temp / "all_results"), "--extra", str(temp / "nested_results"),
             "--out", str(target)], check=True, env=env
        )
        for item in TABLES:
            stats[item] = check.compare_csv(target / f"{item}.csv", temp / f"{item}.csv",
                                            atol=1e-10, rtol=1e-10)
    with (target / "average_effects.csv").open(encoding="utf-8-sig", newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["metric"] == "f1" and r["kb"] == "250"
                and float(r["group_mb"]) == 10 and r["added"] == "pair"]
    if len(rows) != 2 or {r["study"] for r in rows} != {"RPE", "H9"}:
        raise ValueError("The two focal contrasts were not found.")
    if stats["effects"]["rows"] != 432 or stats["average_effects"]["rows"] != 108:
        raise ValueError("Incomplete contrasts.")
    print("Reconstructed all 11 tables, 432 conditional and 108 mean effects.")
    for r in rows:
        delta, lo, hi = (100 * float(r[key]) for key in
                         ("delta", "simultaneous_lo", "simultaneous_hi"))
        print(f"{r['study']}   Pair supervision at 250 kb   {delta:+.4f} F1 points "
              f"(simultaneous 95% interval {lo:.4f} to {hi:.4f})")
    check.store(target / "report.json", {"success": True, "tables_sha256": expected,
                                         "checks": stats, "focus": rows})


if __name__ == "__main__":
    main()
