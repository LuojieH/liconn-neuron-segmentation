"""Step 4: score segmentations on the whole GT box (RESULTS.md tables).

Task metrics (metrics.py, unmodified): VOI (split / merge), ARAND, ARI, PQ on the segmentation as produced, on the
native GT grid (liconn_seg/evaluate.py: nearest-neighbour sampling of the 8 nm labels). Supplementary columns:
  filled VOI    VOI after every unlabelled voxel takes its nearest label (one background policy for all methods);
  skeletons     ERL and merged GT pairs (XPRESS protocol; needs funlib.evaluate, see setup/setup_envs.sh), with
                --skeletons. The GT skeletons are cached in outputs/skeletons/gt_skeletons.npz.

Usage:
  python pipeline/04_evaluate.py outputs/consensus10f.zarr/segmentation/s0 [more arrays ...] [--skeletons]
Writes outputs/evaluation/<name>.json per segmentation (name = the zarr container's stem) and prints a table.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from liconn_seg.common import ROOT, rel  # noqa: E402
from liconn_seg.evaluate import fill, load_gt, score, seg_on_gt_grid  # noqa: E402

OUT = ROOT / "outputs/evaluation"


def skeleton_scores(gt: np.ndarray, preds: dict[str, np.ndarray], parallel: int) -> dict[str, dict]:
    import fastremap

    from liconn_seg.evaluate import region_graph, score_graph, skeletonise

    compact, _ = fastremap.renumber(gt, in_place=False)  # kimimaro wants compact labels; ids only group nodes
    sk = skeletonise(compact.astype(np.uint32), parallel, ROOT / "outputs/skeletons/gt_skeletons.npz")
    g = region_graph(sk, "full")
    v = sk["vertices"]
    return {name: score_graph(g, dict(enumerate(p[v[:, 0], v[:, 1], v[:, 2]].astype(np.uint64).tolist())))
            for name, p in preds.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("segs", nargs="+", help="8 nm segmentation arrays (OME s0 with offset / voxel_size attributes)")
    ap.add_argument("--skeletons", action="store_true", help="add ERL and merged GT pairs")
    ap.add_argument("--parallel", type=int, default=16, help="processes for the one-time GT skeletonisation")
    args = ap.parse_args()

    gt = load_gt()
    preds, rows = {}, {}
    for s in args.segs:
        name = next((p.stem for p in Path(s).parents if p.suffix == ".zarr"), Path(s).name)
        preds[name] = seg_on_gt_grid(s)
        rows[name] = {"segmentation": rel(s), "as_produced": score(gt, preds[name]),
                      "filled": score(gt, fill(preds[name])), "unlabelled_fraction_in_gt_objects":
                      float(((preds[name] == 0) & (gt > 0)).sum() / (gt > 0).sum())}
    if args.skeletons:
        for name, sk in skeleton_scores(gt, preds, args.parallel).items():
            rows[name]["skeleton"] = sk

    print(f"{'segmentation':24s} | {'VOI (split / merge)':>21s} {'ARAND':>6s} {'ARI':>6s} {'PQ':>6s} | "
          f"{'filled VOI':>10s} {'ERL um':>7s} {'merged pairs':>12s}")
    OUT.mkdir(parents=True, exist_ok=True)
    for name, r in rows.items():
        a, f, k = r["as_produced"], r["filled"], r.get("skeleton")
        sk = f"{k['erl_um']:7.2f} {k['merge_pairs']:12d}" if k else f"{'-':>7s} {'-':>12s}"
        print(f"{name:24s} | {a['voi_total']:6.3f} ({a['voi_over']:.2f} / {a['voi_under']:.2f})  {a['arand']:6.3f} "
              f"{a['ari']:6.3f} {a['pq']:6.3f} | {f['voi_total']:10.3f} {sk}")
        (OUT / f"{name}.json").write_text(json.dumps({"region": "whole GT box", **r}, indent=1, default=float))
    print("wrote", rel(OUT))


if __name__ == "__main__":
    main()
