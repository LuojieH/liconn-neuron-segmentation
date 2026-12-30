"""Background-aware voxel metrics: a proposed addition to metrics.py for comparing post-processing methods.

metrics.py (as the task uses it) drops every GT-background voxel and keeps predicted 0 as an ordinary label. So
  - labelling the extracellular space costs nothing (a "crowded" segmentation that floods it is never penalised), and
  - every unlabelled voxel inside a neuron joins one giant predicted object, scored as a massive merge.
Both reward labelling everything. This script scores the background as a class of its own instead:
  - GT label 0 inside the box (background, per task.md) is one object; predicted 0 is the background label;
  - voxels within `tol` nm of a GT label change (either side) are ignored, because the GT draws thinner boundaries
    than the model predicts (tolerance fixed in advance at 30 nm, i.e. 3 native voxels in y / x; 20 and 50 nm are
    the sensitivity check);
  - VOI (split / merge), ARAND and ARI are then computed with metrics.py's own table functions on the rest.
It also scores foreground against background as a binary task (labeled = predicted label > 0, foreground = GT label
> 0, whole GT box, no tolerance): recall = fraction of GT-object voxels that are labeled, precision = fraction of
labeled voxels that lie on a GT object, and their F1. Low precision means the extracellular space is labeled. Whole
GT box, native grid, segmentations sampled as for every other score.
Writes outputs/designs/background_aware.json.
Usage (env liconn-seg): python studies/metrics/background_aware_metrics.py [--rows ...] [--tol 20 30 50]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "studies/shared"))
import metrics as M  # noqa: E402
from crop_segs import SEGS, load  # noqa: E402
from liconn_seg.common import NATIVE_VOXEL_NM  # noqa: E402
from liconn_seg.evaluate import load_gt  # noqa: E402

ROWS = ["exact_mws", "stitch10f", "fast10f", "d3_consensus", "d1_lsd_del20k", "d1_lsd_tuned_del20k",
        "d2_abiss_del20k", "d2_abiss_tuned_del20k", "d4_multicut_del20k"]


def boundary_distance(gt: np.ndarray) -> np.ndarray:
    """Distance (nm) of every voxel to the nearest voxel face where the GT label changes."""
    edge = np.zeros(gt.shape, bool)
    for ax in range(3):
        change = np.diff(gt, axis=ax) != 0
        lo, hi = [slice(None)] * 3, [slice(None)] * 3
        lo[ax], hi[ax] = slice(0, -1), slice(1, None)
        edge[tuple(lo)] |= change
        edge[tuple(hi)] |= change
    return ndi.distance_transform_edt(~edge, sampling=NATIVE_VOXEL_NM)


def score(gt: np.ndarray, pred: np.ndarray, keep: np.ndarray) -> dict:
    bg = int(gt.max()) + 1
    g = np.where(gt == 0, bg, gt)[keep]
    p = np.where(pred == 0, -1, pred)[keep]  # predicted 0 = the background label
    t = M.contingency(g, p, ignore_id=None)
    v = M.voi_from_table(t, base="bits")
    return {"voi_total": v["voi_sum"], "voi_split": v["voi_split"], "voi_merge": v["voi_merge"],
            "arand": M.rand_error_from_table(t), "ari": M.ari_from_table(t)}


def foreground_scores(gt: np.ndarray, pred: np.ndarray) -> dict:
    """Labeled (pred > 0) vs GT foreground (gt > 0) as a binary task: precision, recall and F1."""
    fg, lab = gt > 0, pred > 0
    tp = int((fg & lab).sum())
    precision, recall = tp / max(int(lab.sum()), 1), tp / max(int(fg.sum()), 1)
    return {"precision": precision, "recall": recall,
            "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", nargs="+", default=ROWS)
    ap.add_argument("--tol", nargs="+", type=float, default=[20.0, 30.0, 50.0])
    a = ap.parse_args()
    gt = load_gt().astype(np.int64)
    dist = boundary_distance(gt)
    keeps = {t: dist > t for t in a.tol}
    path = ROOT / "outputs/designs/background_aware.json"
    out = json.loads(path.read_text()) if path.exists() else {}
    out["_protocol"] = {"doc": __doc__.split("Writes")[0].strip(), "scored_fraction": {
        str(t): float(k.mean()) for t, k in keeps.items()},
        "gt_background_fraction_of_scored": {str(t): float((gt[k] == 0).mean()) for t, k in keeps.items()}}
    for name in a.rows:
        pred = np.asarray(load(name)).astype(np.int64)
        r = {"description": SEGS[name][0], **foreground_scores(gt, pred),
             "by_tolerance_nm": {str(t): score(gt, pred, k) for t, k in keeps.items()}}
        out[name] = r
        s = r["by_tolerance_nm"]
        print(f"{name:24s} precision {r['precision']:.3f} recall {r['recall']:.3f} F1 {r['f1']:.3f} | " + " | ".join(
            f"{t:g} nm VOI {s[str(t)]['voi_total']:.3f} ({s[str(t)]['voi_split']:.2f}/{s[str(t)]['voi_merge']:.2f}) "
            f"ARAND {s[str(t)]['arand']:.3f} ARI {s[str(t)]['ari']:.3f}" for t in a.tol), flush=True)
        path.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
