"""Tune the two cleanup steps (liconn_seg/postprocess/cleanup.py) on the GT box, for the bias/threshold chosen by the main
sweep. Coordinate search with the same selection rule (lowest VOI on the *tune* half): first min_size with no
expansion, then the expansion distance at the chosen min_size. Held-out half and full box are only reported.

Usage: python studies/postprocessing/sweep_cleanup.py   (after studies/postprocessing/sweep_postprocess.py)
Writes outputs/sweep/cleanup_summary.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import fastremap
import numpy as np
import zarr
from skimage.segmentation import expand_labels

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from liconn_seg.postprocess.cleanup import merge_small_lut  # noqa: E402
from liconn_seg.evaluate import load_gt, sample_on_gt_grid, score_regions  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
MIN_SIZES = [0, 1000, 5000, 20000, 50000]  # voxels at 8 nm (model card used 20000, but deleted them)
DISTANCES = [0, 2, 4, 8, 12, 16]  # voxels at 8 nm


def main():
    sweep = ROOT / "outputs/sweep"
    best = json.loads((sweep / "summary.json").read_text())[0]
    name = f"bs{best['bias_short']:+.1f}_bl{best['bias_long']:+.1f}"
    thr = best["threshold"]
    print(f"base: {name}, threshold {thr}", flush=True)
    frag_arr = zarr.open_array(str(sweep / f"{name}.zarr/fragments/s0"), mode="r")
    off, vs = frag_arr.attrs["offset"], frag_arr.attrs["voxel_size"]
    frags = frag_arr[:]
    lut = np.load(sweep / f"{name}_lut_t{thr:.2f}.npz")["fragment_segment_lut"]
    db = sweep / f"{name}_graph.db"
    gt = load_gt()
    rows = []

    def evaluate(seg, min_size, distance):
        sc = score_regions(gt, sample_on_gt_grid(seg, off, vs))
        rows.append({"min_size": min_size, "distance": distance, "scores": sc})
        t, h = sc["tune"], sc["held_out"]
        print(f"min_size {min_size:6d} dist {distance}: tune VOI {t['voi_total']:.3f} (split {t['voi_over']:.3f} "
              f"merge {t['voi_under']:.3f}) ARAND {t['arand']:.3f} PQ {t['pq']:.3f} (FP {t['pq_fp']}) | held-out "
              f"VOI {h['voi_total']:.3f} ARAND {h['arand']:.3f} PQ {h['pq']:.3f}", flush=True)
        return t["voi_total"]

    def relabel(new_lut):
        mapping = dict(zip(new_lut[0].tolist(), new_lut[1].tolist()))
        return fastremap.remap(frags, mapping, preserve_missing_labels=True, in_place=False)

    segs = {}
    for m in MIN_SIZES:
        segs[m] = relabel(merge_small_lut(db, lut, m) if m else lut)
        evaluate(segs[m], m, 0)
    best_m = min((r for r in rows if r["distance"] == 0), key=lambda r: r["scores"]["tune"]["voi_total"])["min_size"]
    for d in DISTANCES[1:]:
        evaluate(expand_labels(segs[best_m], distance=d), best_m, d)
    best_row = min(rows, key=lambda r: r["scores"]["tune"]["voi_total"])
    print(f"selected: min_size {best_row['min_size']}, distance {best_row['distance']}", flush=True)
    (sweep / "cleanup_summary.json").write_text(json.dumps(
        {"base": {"fragments": name, "threshold": thr}, "rows": rows,
         "selected": {"min_size": best_row["min_size"], "distance": best_row["distance"]}}, indent=1, default=float))


if __name__ == "__main__":
    main()
