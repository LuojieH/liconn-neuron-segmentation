"""Parameter sweep for the postprocessing, on the GT box (+ margin) only.

Grid: ExtractFrags bias_short x bias_long (one process each, run in parallel), then GraphMWS merge thresholds
on each fragment graph. Selection rule, fixed before looking at results: lowest VOI (split + merge) on the
*tune* half of the GT box. The held-out half is only reported.

Usage: python studies/postprocessing/sweep_postprocess.py [--jobs 9]
Writes outputs/sweep/summary.json and prints a table.
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BIAS_SHORT = [-0.4, -0.5, -0.6]
BIAS_LONG = [-0.3, -0.4, -0.5, -0.7, -0.9]  # -0.3, -0.4 added after -0.5 won at the grid edge
THRESHOLDS = [0.3, 0.4, 0.5, 0.6, 0.7, 0.8]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=9)
    ap.add_argument("--workers", type=int, default=4, help="Volara workers per configuration")
    ap.add_argument("--outdir", default=str(ROOT / "outputs/sweep"))
    args = ap.parse_args()
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "OMP_NUM_THREADS": "2", "PYTHONNOUSERSITE": "1"}
    procs = []
    for bs, bl in itertools.product(BIAS_SHORT, BIAS_LONG):
        name = f"bs{bs:+.1f}_bl{bl:+.1f}"
        if (outdir / f"{name}_scores.json").exists():
            continue
        cmd = [sys.executable, str(ROOT / "pipeline/03_postprocess.py"), "--method", "graph", "--out", str(outdir / f"{name}.zarr"),
               "--affs", str(ROOT / "outputs/liconn10f.zarr/affs/s0"),
               "--gt-roi", "--bias-short", str(bs), "--bias-long", str(bl),
               "--thresholds", *map(str, THRESHOLDS), "--num-workers", str(args.workers)]
        while len([p for p in procs if p.poll() is None]) >= args.jobs:
            procs[0].wait() if procs[0].poll() is None else procs.pop(0)
        log = open(outdir / f"{name}.log", "w")
        procs.append(subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env))
    for p in procs:
        p.wait()

    rows = []
    for f in sorted(outdir.glob("*_scores.json")):
        for r in json.loads(f.read_text()):
            rows.append({"bias_short": r["fragments"]["bias_short"], "bias_long": r["fragments"]["bias_long"],
                         "threshold": r["threshold"], **{f"{reg}_{k}": r["scores"][reg][k]
                         for reg in ("tune", "held_out", "full")
                         for k in ("voi_total", "voi_over", "voi_under", "arand", "ari", "pq")}})
    rows.sort(key=lambda r: r["tune_voi_total"])
    (outdir / "summary.json").write_text(json.dumps(rows, indent=1))
    print(f"{'b_short':>7} {'b_long':>6} {'thr':>4} | tune VOI  split  merge ARAND   ARI    PQ | held-out VOI ARAND   PQ")
    for r in rows[:15]:
        print(f"{r['bias_short']:7.1f} {r['bias_long']:6.1f} {r['threshold']:4.1f} | {r['tune_voi_total']:8.3f} "
              f"{r['tune_voi_over']:6.3f} {r['tune_voi_under']:6.3f} {r['tune_arand']:5.3f} {r['tune_ari']:5.3f} "
              f"{r['tune_pq']:5.3f} | {r['held_out_voi_total']:12.3f} {r['held_out_arand']:5.3f} {r['held_out_pq']:5.3f}")
    print(f"selected (lowest tune VOI): {rows[0]['bias_short']}, {rows[0]['bias_long']}, threshold {rows[0]['threshold']}")


if __name__ == "__main__":
    main()
