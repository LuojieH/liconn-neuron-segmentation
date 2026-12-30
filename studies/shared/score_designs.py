"""Score every post-processing design on the GT box, two ways, so that the background policy does not decide the
ranking.

Some methods label every voxel (LSD's and abiss' watersheds flood the boundary bands); the mutex-watershed pipelines
leave the bands at 0 and delete small segments. The voxel metrics ignore GT background but count a predicted 0
inside a GT object as one big object, so filling the bands alone lowers VOI a lot (label expansion: 2.20 -> 1.27).

  as_is   metrics.py (VOI split/merge, ARAND, ARI, PQ) on the segmentation as produced;
  filled  the same after every unlabelled voxel of the GT box takes its nearest predicted label (Euclidean, native
          grid), the same policy for every method.
Skeleton metrics (ERL, merged pairs, split edges) come from skeleton_scores.py on the as-is segmentations; they read
labels at skeleton nodes, which sit inside objects, and are much less sensitive to the background policy.
Writes outputs/designs/scores.json.

Usage: python studies/shared/score_designs.py [--rows ...]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "studies/shared"))
from crop_segs import SEGS, load  # noqa: E402
from liconn_seg.evaluate import fill, load_gt, score_regions  # noqa: E402

ROWS = ["exact_mws", "stitch10f", "fast10f", "d1_lsd", "d1_lsd_del20k", "d2_abiss", "d2_abiss_del20k",
        "d3_consensus", "d4_multicut", "d4_multicut_del20k", "tuned",
        "d1_lsd_filt", "d1_lsd_filt_del20k", "d2_abiss_dec", "d2_abiss_dec_del20k",
        "d1_lsd_tuned", "d1_lsd_tuned_del20k", "d2_abiss_tuned",
        "d2_abiss_tuned_del20k", "stitch10f_b128", "d1_lsd_b128", "d1_lsd_b128_del20k", "d1_lsd_tuned_b128", "d1_lsd_tuned_b128_del20k", "d2_abiss_b128", "d2_abiss_b128_del20k", "d2_abiss_tuned_b128", "d2_abiss_tuned_b128_del20k", "d4_multicut_b128", "d4_multicut_b128_del20k"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", nargs="+", default=ROWS)
    a = ap.parse_args()
    gt = load_gt()
    path = ROOT / "outputs/designs/scores.json"
    out = json.loads(path.read_text()) if path.exists() else {}  # add / update rows, keep the others
    for name in a.rows:
        seg = np.asarray(load(name))
        r = {"description": SEGS[name][0], "unlabelled_frac_in_gt_objects": float((seg[gt > 0] == 0).mean()),
             "as_is": score_regions(gt, seg), "filled": score_regions(gt, fill(seg))}
        out[name] = r
        for mode in ("as_is", "filled"):
            f = r[mode]["full"]  # the whole GT box (tune / held-out halves are also stored)
            print(f"{name:20s} {mode:6s} GT box VOI {f['voi_total']:.3f} ({f['voi_over']:.2f}/{f['voi_under']:.2f}) "
                  f"ARAND {f['arand']:.3f} ARI {f['ari']:.3f} PQ {f['pq']:.3f}", flush=True)
        path.write_text(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    main()
