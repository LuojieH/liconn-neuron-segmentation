"""Skeleton-based scoring on the GT box, following the XPRESS challenge evaluation (ISBI 2023,
github.com/Yicong-Li/XPRESS, evaluation.py).

1. Skeletonise every GT object with kimimaro (TEASAR) on the native grid, anisotropy 25 x 10 x 10 nm (rounded at step 1, see common.py).
   Cached in outputs/skeletons/gt_skeletons.npz.
2. Read each segmentation's label at every skeleton node (both on the native GT grid, so nodes index directly).
   As in XPRESS, a node labelled 0 gets its own new label, so a neurite left unlabelled counts as a split.
3. Scores, per region (full box, tune half x < 241, held-out half x >= 241; edges crossing the split are cut):
   - ERL (funlib.evaluate.expected_run_length): expected length of error-free neurite from a random point on a
     skeleton; a segment that touches two GT skeletons counts 0. Reported in expanded-space microns and as a
     fraction of the ERL of a perfect segmentation (the GT scored against itself).
   - XPRESS's own normalisation, ERL / mean skeleton length (can exceed 1).
   - split edges: skeleton edges whose two nodes carry different labels; missed nodes: nodes labelled 0.
   - merged segments: segments holding nodes of two or more GT objects; merge pairs = sum of C(k, 2).
   - node VOI / Rand (funlib.evaluate.rand_voi on the node labels) and the XPRESS score
     0.5 * (1 - mean normalised VOI) + 0.5 * ERL / mean skeleton length.

Deviation from XPRESS: the skeleton id is the GT object id, not the connected component of its skeleton. XPRESS
re-splits skeletons into components after clipping to the ROI, so joining two pieces of the same neuron counts
as a merge there; with dense GT we know they are one object, so here it does not.

Usage: python studies/shared/skeleton_scores.py [--parallel 16]
Writes outputs/skeletons/scores.json and prints a table.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import fastremap
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from liconn_seg.common import rel  # noqa: E402
sys.path.insert(0, str(ROOT / "studies/shared"))
from crop_segs import SEGS, load  # noqa: E402
from liconn_seg.evaluate import TEASAR, load_gt, region_graph, score_graph, score_regions, skeletonise  # noqa: E402

OUT = ROOT / "outputs/skeletons"
CACHE = OUT / "gt_skeletons.npz"
from score_designs import ROWS as DESIGN_ROWS  # noqa: E402

ROWS = ["gt"] + DESIGN_ROWS  # the design rows of RESULTS.md; any registered row with --rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parallel", type=int, default=16)
    ap.add_argument("--rows", nargs="+", default=None, help="score only these rows (default: all of ROWS)")
    ap.add_argument("--out", default="scores.json", help="file name under outputs/skeletons")
    args = ap.parse_args()

    gt = load_gt()
    gt, remap = fastremap.renumber(gt, in_place=False)  # kimimaro wants compact labels; ids only used for grouping
    sk = skeletonise(gt.astype(np.uint32), args.parallel, CACHE)
    v = sk["vertices"]
    print(f"skeletons: {len(np.unique(sk['labels']))} objects, {len(v)} nodes, {len(sk['edges'])} edges, "
          f"{float(sk['inside_fraction']):.4f} of nodes inside their own object, {float(sk['seconds']):.0f} s")

    graphs = {r: region_graph(sk, r) for r in ("full", "tune", "held_out")}
    rows = []
    for name in (["gt"] + [r for r in args.rows if r != "gt"] if args.rows else ROWS):
        t = time.time()
        pred = gt if name == "gt" else load(name)
        node_lab = dict(enumerate(pred[v[:, 0], v[:, 1], v[:, 2]].astype(np.uint64).tolist()))
        row = {"name": name, "description": "GT against itself (perfect)" if name == "gt" else SEGS[name][0],
               "skeleton": {r: score_graph(g, node_lab) for r, g in graphs.items()}}
        if name != "gt":
            row["voxel"] = score_regions(load_gt(), pred)
        rows.append(row)
        print(f"{name}: {time.time() - t:.0f} s", flush=True)

    hdr = (f"{'held-out':14s} | {'ERL um':>7s} {'frac':>5s} {'xpress':>6s} | {'splits':>6s} {'missed':>6s} "
           f"{'merged':>6s} {'pairs':>5s} | {'nVOI s/m':>11s} | voxel VOI  ARAND  PQ")
    for region in ("held_out", "tune", "full"):
        print(f"\n== {region}  ({rows[0]['skeleton'][region]['skeletons']} skeletons, "
              f"{rows[0]['skeleton'][region]['skeleton_length_um']:.0f} um, perfect ERL "
              f"{rows[0]['skeleton'][region]['perfect_erl_um']:.1f} um)")
        print(hdr.replace("held-out", "row"))
        for r in rows:
            s = r["skeleton"][region]
            vx = r.get("voxel", {}).get(region)
            vtxt = f"{vx['voi_total']:.3f}  {vx['arand']:.3f}  {vx['pq']:.3f}" if vx else "-"
            print(f"{r['name']:14s} | {s['erl_um']:7.2f} {s['erl_fraction']:5.3f} {s['xpress_score']:6.3f} | "
                  f"{s['split_edges']:6d} {s['missed_nodes']:6d} {s['merged_segments']:6d} {s['merge_pairs']:5d} | "
                  f"{s['node_voi_split']:.2f}/{s['node_voi_merge']:.2f}   | {vtxt}")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / args.out).write_text(json.dumps({"protocol": __doc__, "teasar": TEASAR, "rows": rows},
                                                indent=1, default=float))
    print("wrote", rel(OUT / args.out))


if __name__ == "__main__":
    main()
