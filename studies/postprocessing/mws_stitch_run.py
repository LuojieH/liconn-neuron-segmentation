"""Run the Volara port of mia-evals' blockwise mutex watershed (liconn_seg/postprocess/stitch.py) on a whole volume:
MwsBlocks -> MwsStitch -> MwsRelabel, then the GT-crop scores. With --compare, check that the result is the same
partition as a reference segmentation (e.g. mia-evals' own run, outputs/mia_blockwise.zarr).

Usage:
  # validation against mia-evals itself (same affinities, same 512^3 blocks):
  python studies/postprocessing/mws_stitch_run.py --affs outputs/liconn10f.zarr/affs/s0 --out outputs/stitch_check.zarr \
      --block 512 --workers 4 --compare outputs/mia_blockwise.zarr/segmentation/s0
  # on the default container:
  python studies/postprocessing/mws_stitch_run.py --out outputs/stitch10.zarr --block 512 --workers 4
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import zarr

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def same_partition(a_path: Path, b_path: Path, slab: int = 64) -> dict:
    """Do two label arrays define the same partition (same background, one-to-one labels)?"""
    a, b = zarr.open_array(str(a_path), mode="r"), zarr.open_array(str(b_path), mode="r")
    assert a.shape == b.shape, (a.shape, b.shape)
    pairs = set()
    bg_mismatch = 0
    for z in range(0, a.shape[0], slab):
        x, y = a[z:z + slab].ravel(), b[z:z + slab].ravel()
        bg_mismatch += int(((x == 0) != (y == 0)).sum())
        m = x > 0
        u = np.unique(np.stack([x[m].astype(np.uint64), y[m].astype(np.uint64)], 1), axis=0)
        pairs.update(map(tuple, u.tolist()))
    p = np.array(sorted(pairs), dtype=np.uint64).reshape(-1, 2)
    na, nb = len(np.unique(p[:, 0])), len(np.unique(p[:, 1]))
    return {"background_mismatch_voxels": bg_mismatch, "label_pairs": int(len(p)), "labels_a": int(na),
            "labels_b": int(nb), "identical_partition": bool(bg_mismatch == 0 and len(p) == na == nb)}


def main():
    from liconn_seg.evaluate import load_gt, score_regions, seg_on_gt_grid
    from liconn_seg.postprocess.stitch import run_stitch

    ap = argparse.ArgumentParser()
    ap.add_argument("--affs", default=str(ROOT / "outputs/liconn10f.zarr/affs/s0"))
    ap.add_argument("--out", default=str(ROOT / "outputs/stitch10.zarr"))
    ap.add_argument("--block", type=int, default=512)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--processes", type=int, default=8, help="stitch: face jobs in parallel")
    ap.add_argument("--min-size", type=int, default=20000)
    ap.add_argument("--compare", default=None, help="reference segmentation s0 to compare partitions with")
    a = ap.parse_args()
    out = Path(a.out)
    seg_path, meta = run_stitch(Path(a.affs), out, block=a.block, workers=a.workers, min_size=a.min_size,
                                processes=a.processes)
    stats, secs = meta["stitch_stats"], meta["seconds"]
    print("seconds", json.dumps({k: round(v, 1) for k, v in secs.items()}), "| stitch", json.dumps(
        {k: stats[k] for k in ("blocks", "clusters", "boundary_clusters", "crossing_pairs", "carried_mutexes",
                               "segments")}), flush=True)
    if a.compare:
        cmp = same_partition(Path(a.compare), out / "segmentation/s0")
        meta["compare"] = {"reference": a.compare, **cmp}
        print("compare with", a.compare, json.dumps(cmp), flush=True)
    res = score_regions(load_gt(), seg_on_gt_grid(out / "segmentation/s0"))
    for region, s in res.items():
        print(f"FINAL {region:8s}: VOI {s['voi_total']:.3f} (split {s['voi_over']:.3f}, merge {s['voi_under']:.3f}) "
              f"ARAND {s['arand']:.3f} PQ {s['pq']:.3f}", flush=True)
    (out.parent / f"{out.stem}_final.json").write_text(json.dumps({**meta, "scores": res}, indent=1, default=float))


if __name__ == "__main__":
    main()
