"""Step 3: affinities -> segmentation with Volara, then scored on the GT box (RESULTS.md section 2).

Methods, in the order of RESULTS.md, none with a parameter set on the GT:
  voxel      3.1  liconn_seg/postprocess/voxel_mws.py: exact mutex watershed, no blocks (mia-evals mws_stream), then
                  segments < 20,000 voxels deleted. Reference only: ~365 bytes/voxel, so it runs on a sub-volume that
                  holds the GT box (default crop), never on the whole volume.
  stitch     3.2  liconn_seg/postprocess/stitch.py: the same mutex watershed (mia-evals / Wolf et al. priorities:
                  short-range attract with a, long-range repel with 1 - a), exact inside 512^3 blocks, block faces
                  decided from the crossing voxel edges with the mutexes carried over from the blocks, then segments
                  < 20,000 voxels deleted (the model card's rule). ~40 GB of memory per worker.
  fragments  3.2  liconn_seg/postprocess/fragments.py: the fragment-graph mutex watershed on one block layout
                  (Volara ExtractFrags in 128^3 blocks, biases 0 / -1 -> EdgeTables -> graph mutex watershed ->
                  delete < 20,000 -> Volara Relabel).
  consensus  3.3  (default) liconn_seg/postprocess/consensus.py: `fragments` run on two block layouts (grid at the
                  origin, and shifted by half a block), combined by FFN's split consensus, pieces < 20,000 voxels
                  removed. A merge survives only if both layouts make it.
  graph           liconn_seg/postprocess/graph.py: fragments + region graph (stage A, once per bias pair), then
                  GraphMWS at each merge threshold (stage B) or threshold-free (--graph-mws), optional size rule /
                  expansion. Used by the parameter-search studies (studies/postprocessing/sweep_*.py) only.

Usage:
  default:   python pipeline/03_postprocess.py --out outputs/consensus10f.zarr --num-workers 32
  one layout python pipeline/03_postprocess.py --method fragments --out outputs/fast10f.zarr --num-workers 32
  stitched:  python pipeline/03_postprocess.py --method stitch --out outputs/stitch10f.zarr --num-workers 4
  exact:     python pipeline/03_postprocess.py --method voxel --out outputs/exact_mws_crop.zarr
  sweep worker (studies): python pipeline/03_postprocess.py --method graph --out outputs/sweep/x.zarr --gt-roi \
                              --thresholds 0.3 0.4 ...
Results: <out>_final.json (provenance + scores) and <out>_scores.json; whole-box scores are printed as "FINAL full".
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from funlib.geometry import Roi

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from liconn_seg.common import ROOT, rel  # noqa: E402
from liconn_seg.evaluate import load_gt, score_regions, seg_on_gt_grid  # noqa: E402
from liconn_seg.postprocess.graph import FragmentConfig, run_agglomeration, run_cleanup, run_fragments  # noqa: E402

# GT box on the 8 nm grid (gt_8nm/s0: offset 432, 2912, 2912 nm; shape 605, 602, 602) + 256 nm margin
GT_ROI_WITH_MARGIN = Roi((432 - 256, 2912 - 256, 2912 - 256), (605 * 8 + 512, 602 * 8 + 512, 602 * 8 + 512))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", choices=["consensus", "fragments", "stitch", "voxel", "graph"], default="consensus",
                    help="consensus (default): split consensus of two block layouts of the fragment-graph mutex "
                         "watershed; fragments: one layout; stitch: blockwise mutex watershed with voxel seam "
                         "stitching (mia-evals); voxel: exact mutex watershed on a sub-volume; graph: fragments + "
                         "region graph + GraphMWS (parameter-search studies)")
    ap.add_argument("--affs", default=str(ROOT / "outputs/liconn10f.zarr/affs/s0"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--gt-roi", action="store_true", help="process only the GT box + 256 nm margin")
    ap.add_argument("--bias-short", type=float, default=-0.5)
    ap.add_argument("--bias-long", type=float, default=-0.5)
    ap.add_argument("--sigma", type=int, nargs=3, default=None)
    ap.add_argument("--noise-eps", type=float, default=0.001)
    ap.add_argument("--remove-debris", type=int, default=100)
    ap.add_argument("--thresholds", type=float, nargs="+", default=[0.5])
    ap.add_argument("--graph-mws", action="store_true",
                    help="threshold-free GraphMWS (mia-evals priorities, long-range repulsion); ignores --thresholds")
    ap.add_argument("--num-workers", type=int, default=1)
    ap.add_argument("--block-size", type=int, nargs=3, default=None,
                    help="step-1 block (8 nm voxels); larger blocks leave fewer seams for the graph to stitch")
    ap.add_argument("--min-size", type=int, default=None, help="steps 5-6: size rule for segments smaller than this")
    ap.add_argument("--size-rule", choices=["merge", "delete"], default="merge",
                    help="merge small segments into their strongest neighbour, or delete them (model card / mia-evals)")
    ap.add_argument("--expand-distance", type=int, default=0, help="steps 5-6: grow into unlabelled voxels")
    args = ap.parse_args()
    if args.method != "graph":
        return {"consensus": run_consensus_default, "fragments": run_one_layout, "stitch": run_stitched,
                "voxel": run_voxel}[args.method](args)
    if args.block_size is None:
        args.block_size = [128, 128, 128]
    np.random.seed(0)  # ExtractFrags' noise_eps uses the global numpy RNG

    cfg = FragmentConfig(bias_short=args.bias_short, bias_long=args.bias_long,
                         sigma=tuple(args.sigma) if args.sigma else None, noise_eps=args.noise_eps,
                         remove_debris=args.remove_debris, long_score=args.graph_mws, num_workers=args.num_workers,
                         block_size=tuple(args.block_size))
    thresholds = [None] if args.graph_mws else args.thresholds
    out = Path(args.out)
    t0 = time.perf_counter()
    roi = run_fragments(Path(args.affs), out, cfg, roi=GT_ROI_WITH_MARGIN if args.gt_roi else None)
    t_frag = time.perf_counter() - t0
    gt = load_gt()
    results = []
    for thr in thresholds:
        t1 = time.perf_counter()
        seg_path = run_agglomeration(out, thr, roi)
        t_agg = time.perf_counter() - t1
        scores = score_regions(gt, seg_on_gt_grid(seg_path))
        results.append({"fragments": cfg.model_dump(), "threshold": thr, "segmentation": rel(seg_path),
                        "gt_roi_only": args.gt_roi, "seconds": {"fragments": t_frag, "agglomeration": t_agg},
                        "scores": scores})
        s = scores["tune"]
        print(f"{out.stem} {'graph-mws' if thr is None else f't={thr:.2f}'}: tune VOI {s['voi_total']:.3f} (split {s['voi_over']:.3f}, merge "
              f"{s['voi_under']:.3f}) ARAND {s['arand']:.3f} ARI {s['ari']:.3f} PQ {s['pq']:.3f}", flush=True)
    if args.min_size is not None:
        assert len(thresholds) == 1, "cleanup runs on a single threshold"
        t1 = time.perf_counter()
        seg_path = run_cleanup(out, thresholds[0], args.min_size, args.expand_distance, roi,
                               num_workers=args.num_workers, size_rule=args.size_rule)
        scores = score_regions(gt, seg_on_gt_grid(seg_path))
        results.append({"fragments": cfg.model_dump(), "threshold": thresholds[0], "min_size": args.min_size,
                        "size_rule": args.size_rule,
                        "expand_distance": args.expand_distance, "segmentation": rel(seg_path), "final": True,
                        "gt_roi_only": args.gt_roi, "seconds": {"cleanup": time.perf_counter() - t1},
                        "scores": scores})
        for region in ("tune", "held_out", "full"):
            s = scores[region]
            print(f"FINAL {region:8s}: VOI {s['voi_total']:.3f} (split {s['voi_over']:.3f}, merge {s['voi_under']:.3f}) "
                  f"ARAND {s['arand']:.3f} ARI {s['ari']:.3f} PQ {s['pq']:.3f} (SQ {s['sq']:.3f} RQ {s['rq']:.3f}; "
                  f"TP {s['pq_tp']} FP {s['pq_fp']} FN {s['pq_fn']})", flush=True)
    (out.parent / f"{out.stem}_scores.json").write_text(json.dumps(results, indent=1, default=float))


def report(seg_path: Path, meta: dict, out: Path, method: str) -> dict:
    """Score on the GT box, print, and write <out>_final.json (provenance + scores) and <out>_scores.json."""
    scores = score_regions(load_gt(), seg_on_gt_grid(seg_path))
    for region in ("full", "tune", "held_out"):
        s = scores[region]
        print(f"FINAL {region:8s}: VOI {s['voi_total']:.3f} (split {s['voi_over']:.3f}, merge {s['voi_under']:.3f}) "
              f"ARAND {s['arand']:.3f} ARI {s['ari']:.3f} PQ {s['pq']:.3f}", flush=True)
    (out.parent / f"{out.stem}_final.json").write_text(json.dumps({**meta, "scores": scores}, indent=1, default=float))
    (out.parent / f"{out.stem}_scores.json").write_text(json.dumps([{"segmentation": rel(seg_path), "final": True,
                                                                     "method": method, "scores": scores}],
                                                                   indent=1, default=float))
    return scores


def min_size(args) -> int:
    return 20000 if args.min_size is None else args.min_size


def run_consensus_default(args):
    """--method consensus (default): liconn_seg/postprocess/consensus.run_consensus."""
    from liconn_seg.postprocess.consensus import run_consensus

    out = Path(args.out)
    block = args.block_size[0] if args.block_size else 128
    seg_path, meta = run_consensus(Path(args.affs), out, workers=max(args.num_workers, 1), min_size=min_size(args),
                                   block=block)
    report(seg_path, meta, out, "consensus")


def run_one_layout(args):
    """--method fragments: the fragment-graph mutex watershed on one block layout (the grid at the origin)."""
    from liconn_seg.common import git_commit
    from liconn_seg.postprocess.fragments import run_fragment_graph

    out = Path(args.out)
    block = args.block_size[0] if args.block_size else 128
    t0 = time.perf_counter()
    seg_path = run_fragment_graph(Path(args.affs), out, max(args.num_workers, 1), score=False, block=block)
    meta = {"stage": "segmentation", "method": "fragment-graph mutex watershed, one block layout",
            "affinities": rel(args.affs), "block": block,
            "steps": [f"Volara ExtractFrags (mia-evals priorities, biases 0 / -1, {block}^3 blocks, context 16)",
                      "EdgeTables (sum / count of short- and long-range affinities per fragment pair)",
                      "graph mutex watershed (attract = mean short-range a, repel = mean long-range a - 1)",
                      "delete segments < 20,000 voxels", "Volara Relabel"],
            "seconds": {"total": time.perf_counter() - t0}, "git_commit": git_commit()}
    report(seg_path, meta, out, "fragments")


def run_stitched(args):
    """--method stitch: liconn_seg/postprocess/stitch.run_stitch (512^3 blocks by default)."""
    from liconn_seg.postprocess.stitch import run_stitch

    block = args.block_size[0] if args.block_size else 512
    assert args.block_size is None or len(set(args.block_size)) == 1, "stitch: cubic blocks only"
    out = Path(args.out)
    seg_path, meta = run_stitch(Path(args.affs), out, block=block, workers=args.num_workers,
                                min_size=min_size(args), roi=GT_ROI_WITH_MARGIN if args.gt_roi else None)
    report(seg_path, meta, out, "stitch")


def run_voxel(args):
    """--method voxel: liconn_seg/postprocess/voxel_mws.run_voxel_mws on its default crop around the GT box."""
    from liconn_seg.postprocess.voxel_mws import run_voxel_mws

    out = Path(args.out)
    seg_path, meta = run_voxel_mws(Path(args.affs), out, min_size=min_size(args))
    report(seg_path, meta, out, "voxel")


if __name__ == "__main__":
    main()
