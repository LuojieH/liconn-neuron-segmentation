"""Throughput scaling on this machine (4 RTX A5500, 64 CPU threads): the measured basis of RESULTS.md section 5,
"Scaling", throughput.

inference    pipeline/02_predict.py --fast on one sub-volume (768^3 voxels at 8 nm = 27 blocks of 256^3) with 1, 2
             and 4 GPU workers (--gpus: one daisy worker per GPU). Reports wall time (start-up and torch.compile
             included), each GPU's rate from the per-block timing, the scaling efficiency, and whether the
             affinities are identical to the 1-GPU run.
postprocess  the fragment step of the default pipeline (one block layout) on the GT box + 256 nm margin with 8, 16,
             32 and 64 CPU workers, Volara ExtractFrags and EdgeTables timed as separate runs (in the pipeline they
             run interleaved, so their split was not measured before).
Both stages are blockwise with a near-constant cost per block, so whole-volume times follow from these crops by the
number of blocks (RESULTS.md section 5 reports them that way, checked against the delivered run: the crop predicts
638 s for one layout's fragment step at 32 workers, the whole-volume run took 635 s). --whole runs both on the whole
volume instead (about 2 h).
Outputs: outputs/scaling/inference_scaling.json, outputs/scaling/postprocess_scaling.json (working data deleted).
Usage (after the pipeline): python studies/scaling/throughput_scaling.py inference [--gpu-sets 0 0,1 0,1,2,3] [--whole]
                            python studies/scaling/throughput_scaling.py postprocess [--workers 8 16 32 64] [--whole]
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import zarr

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
OUT = ROOT / "outputs/scaling"
AFFS = ROOT / "outputs/liconn10f.zarr/affs/s0"
CROP_INFER_ROI = [0, 2048, 2048, 6144, 6144, 6144]  # nm (z, y, x offset, then shape): 768^3 voxels, holds the GT box
CROP_PP_ROI = [432 - 256, 2912 - 256, 2912 - 256, 605 * 8 + 512, 602 * 8 + 512, 602 * 8 + 512]  # nm, GT box + 256 nm


def whole_volume_roi() -> list[int]:
    """The affinities' full extent in nm: (z, y, x) offset, then shape."""
    a = zarr.open_array(str(AFFS), mode="r")
    off, vs = a.attrs["offset"], a.attrs["voxel_size"]
    return [*map(int, off), *(int(n * v) for n, v in zip(a.shape[1:], vs))]


def clean(out: Path):
    for p in (out, out.parent / f"{out.stem}_volara_logs", out.parent / f"{out.stem}_predict_timing.jsonl",
              out.parent / f"{out.stem}_predict_throughput.json"):
        shutil.rmtree(p, ignore_errors=True) if p.is_dir() else p.unlink(missing_ok=True)


def inference(gpu_sets: list[list[int]], crop: bool = True):
    OUT.mkdir(parents=True, exist_ok=True)
    roi_nm = CROP_INFER_ROI if crop else whole_volume_roi()
    rows, ref = [], None
    for gpus in gpu_sets:
        out = OUT / f"infer_g{len(gpus)}.zarr"
        clean(out)
        cmd = [sys.executable, "pipeline/02_predict.py", "--fast", "--gpus", *map(str, gpus), "--out", str(out)]
        if crop:
            cmd += ["--roi", *map(str, roi_nm)]
        t0 = time.time()
        p = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
        wall = time.time() - t0
        if p.returncode:
            print(p.stdout[-3000:], p.stderr[-3000:])
            raise SystemExit(f"{gpus}: exit {p.returncode}")
        t = [json.loads(line) for line in open(out.parent / f"{out.stem}_predict_timing.jsonl")]
        vox = sum(r["voxels"] for r in t)
        per_gpu = {}
        for g in sorted({r["gpu"] for r in t}):
            rg = [r for r in t if r["gpu"] == g]
            busy = sum(r["read_s"] + r["compute_s"] + r["write_s"] for r in rg)
            rs = sorted(rg, key=lambda r: r["end_unix"])[1:]  # without the first block (torch.compile warm-up)
            steady = sum(r["voxels"] for r in rs) / sum(r["read_s"] + r["compute_s"] + r["write_s"] for r in rs) \
                if rs else None
            per_gpu[str(g)] = {"blocks": len(rg), "voxels": sum(r["voxels"] for r in rg), "busy_s": busy,
                               "vox_per_s": sum(r["voxels"] for r in rg) / busy, "steady_vox_per_s": steady}
        first = min(r["end_unix"] - (r["read_s"] + r["compute_s"] + r["write_s"]) for r in t)
        span = max(r["end_unix"] for r in t) - first  # first block start to last block end: no start-up
        a = zarr.open_array(str(out / "affs/s0"), mode="r")[:]
        row = {"gpus": gpus, "blocks": len(t), "voxels": vox, "wall_s": wall, "processing_span_s": span,
               "wall_vox_per_s": vox / wall, "span_vox_per_s": vox / span, "per_gpu": per_gpu,
               "startup_s": wall - span,
               "steady_vox_per_s_all_gpus": sum(v["steady_vox_per_s"] or 0 for v in per_gpu.values())}
        if ref is None:
            ref = a
        else:
            d = a != ref
            row["identical_to_1gpu"] = bool(not d.any())
            row["fraction_values_differing"] = float(d.mean())
            row["max_abs_difference"] = int(np.abs(a.astype(np.int16) - ref.astype(np.int16)).max())
        rows.append(row)
        print(json.dumps({k: v for k, v in row.items() if k != "per_gpu"}), flush=True)
    for r in rows:
        n = len(r["gpus"])
        r["speedup_wall"] = rows[0]["wall_s"] / r["wall_s"]
        r["speedup_span"] = rows[0]["processing_span_s"] / r["processing_span_s"]
        r["efficiency_wall"] = r["speedup_wall"] / n
        r["efficiency_span"] = r["speedup_span"] / n
    for gpus in gpu_sets:
        clean(OUT / f"infer_g{len(gpus)}.zarr")
    res = {"protocol": __doc__.split("postprocess")[0].strip(), "volume": "crop" if crop else "whole",
           "roi_nm": roi_nm, "runs": rows}
    (OUT / "inference_scaling.json").write_text(json.dumps(res, indent=1))
    print("\n GPUs | wall s | span s | Mvox/s (wall) | Mvox/s (span) | speed-up (span) | efficiency (span) | identical")
    for r in rows:
        print(f" {len(r['gpus']):4d} | {r['wall_s']:6.0f} | {r['processing_span_s']:6.0f} | "
              f"{r['wall_vox_per_s'] / 1e6:13.2f} | {r['span_vox_per_s'] / 1e6:13.2f} | {r['speedup_span']:15.2f} | "
              f"{r['efficiency_span']:17.2f} | {r.get('identical_to_1gpu', '-')}")


def postprocess(workers: list[int], crop: bool = True):
    from funlib.geometry import Coordinate, Roi
    from volara.datasets import Affs, Labels
    from volara.dbs import SQLite
    from volara.logging import set_log_basedir

    from liconn_seg.common import OFFSETS_ZYX
    from liconn_seg.postprocess.fragments import EdgeTables
    from liconn_seg.postprocess.graph import SeededExtractFrags

    OUT.mkdir(parents=True, exist_ok=True)
    roi_nm = CROP_PP_ROI if crop else whole_volume_roi()
    roi = Roi(roi_nm[:3], roi_nm[3:])
    bias = [0.0 if max(o) == 1 else -1.0 for o in OFFSETS_ZYX]  # the default's priorities
    bs, ctx = Coordinate(128, 128, 128), Coordinate(16, 16, 16)
    rows = []
    for w in workers:
        out = OUT / f"pp_w{w}"
        shutil.rmtree(out, ignore_errors=True)
        out.mkdir(parents=True)
        set_log_basedir(out / "logs")
        affs = Affs(store=AFFS)
        frags = Labels(store=out / "frags.zarr/fragments/s0")
        db = SQLite(path=out / "graph.db", edge_attrs={})
        extract = SeededExtractFrags(db=db, affs_data=affs, frags_data=frags, block_size=bs, context=ctx, bias=bias,
                                     noise_eps=0.001, remove_debris=100, roi=roi, num_workers=w)
        tables = EdgeTables(affs_data=affs, frags_data=frags, out_dir=out / "edge_tables", block_size=bs,
                            context=ctx, roi=roi, num_workers=w)
        t0 = time.perf_counter()
        extract.run_blockwise(multiprocessing=True)
        t1 = time.perf_counter()
        tables.run_blockwise(multiprocessing=True)
        t2 = time.perf_counter()
        nblocks = int(np.prod([-(-s // b) for s, b in zip(roi.shape / affs.array("r").voxel_size, bs)]))
        row = {"workers": w, "blocks": nblocks, "voxels": int(np.prod(roi.shape / affs.array("r").voxel_size)),
               "extract_frags_s": t1 - t0, "edge_tables_s": t2 - t1, "total_s": t2 - t0}
        rows.append(row)
        print(json.dumps(row), flush=True)
        shutil.rmtree(out, ignore_errors=True)
    for r in rows:
        r["speedup"] = rows[0]["total_s"] / r["total_s"]
        r["efficiency_vs_first"] = (rows[0]["total_s"] * rows[0]["workers"]) / (r["total_s"] * r["workers"])
        r["core_s_per_mvox"] = r["total_s"] * r["workers"] / (r["voxels"] / 1e6)
        r["edge_tables_share"] = r["edge_tables_s"] / r["total_s"]
    res = {"protocol": __doc__.split("postprocess")[1].split("Outputs")[0].strip(), "volume": "crop" if crop else "whole",
           "roi_nm": roi_nm, "runs": rows}
    (OUT / "postprocess_scaling.json").write_text(json.dumps(res, indent=1))
    print("\n workers | ExtractFrags s | EdgeTables s | total s | edge-table share | efficiency | core-s per Mvox")
    for r in rows:
        print(f" {r['workers']:7d} | {r['extract_frags_s']:14.0f} | {r['edge_tables_s']:12.0f} | {r['total_s']:7.0f} | "
              f"{r['edge_tables_share']:16.2f} | {r['efficiency_vs_first']:10.2f} | {r['core_s_per_mvox']:15.1f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["inference", "postprocess"])
    ap.add_argument("--gpu-sets", nargs="+", default=["0", "0,1", "0,1,2,3"])
    ap.add_argument("--workers", type=int, nargs="+", default=[8, 16, 32, 64])
    ap.add_argument("--whole", action="store_true", help="the whole volume instead of the test crops (about 2 h)")
    a = ap.parse_args()
    if a.cmd == "inference":
        inference([[int(g) for g in s.split(",")] for s in a.gpu_sets], not a.whole)
    else:
        postprocess(a.workers, not a.whole)
