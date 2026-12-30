"""One native z-slice of the GT box: raw, GT and six post-processing methods, with whole-box scores (metrics.py).

Writes outputs/figures/compare_all_methods.png (raw, GT and all seven methods), or compare_<set>_row.png for --set mws|designs (used in the presentation). Scores come from
outputs/designs/scores.json (score_designs.py).

Usage: python studies/shared/fig_compare_designs.py [--z 97] [--set all|mws|designs]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import zarr  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "studies/shared"))
sys.path.insert(0, str(ROOT))
from liconn_seg.common import rel  # noqa: E402
from crop_segs import load  # noqa: E402
from liconn_seg.common import GT_BOX_NATIVE  # noqa: E402

TITLES = {
    "exact_mws": "Exact voxel MWS (no blocks)",
    "stitch10f": "Blockwise MWS, voxel seams",
    "fast10f": "Fragment-graph MWS, one grid",
    "d3_consensus": "Default: two-grid consensus",
    "d1_lsd_del20k": "LSD / MALA (waterz)",
    "d2_abiss_del20k": "abiss (Seung lab)",
    "d4_multicut_del20k": "Multicut (elf, decomposed)",
    "d1_lsd_tuned_del20k": "LSD tuned on tune half (filter 0.3)",
    "d2_abiss_tuned_del20k": "abiss tuned on tune half",
}
SETS = {
    "all": ["exact_mws", "stitch10f", "fast10f", "d3_consensus", "d1_lsd_del20k", "d2_abiss_del20k",
            "d4_multicut_del20k"],
    "mws": ["exact_mws", "stitch10f", "fast10f", "d3_consensus"],
    "designs": ["d1_lsd_del20k", "d2_abiss_del20k", "d4_multicut_del20k", "d3_consensus"],
}


def colorize(seg: np.ndarray, seed: int = 3) -> np.ndarray:
    ids, inv = np.unique(seg, return_inverse=True)
    rng = np.random.default_rng(seed)
    pal = rng.uniform(0.25, 1.0, size=(len(ids), 3))
    pal[ids == 0] = 0
    return pal[inv].reshape(seg.shape + (3,))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--z", type=int, default=97, help="z index inside the GT box (native)")
    ap.add_argument("--set", choices=list(SETS), default="all")
    args = ap.parse_args()
    (z0, z1), (y0, y1), (x0, x1) = GT_BOX_NATIVE
    raw = zarr.open_array(str(ROOT / "outputs/liconn10f.zarr/native/raw/s0"), mode="r")[z0 + args.z, y0:y1, x0:x1]
    gt = zarr.open_array(str(ROOT / "outputs/liconn10f.zarr/native/gt/s0"), mode="r")
    gt = np.asarray(gt[args.z] if gt.shape[0] == z1 - z0 else gt[z0 + args.z, y0:y1, x0:x1])
    scores = json.loads((ROOT / "outputs/designs/scores.json").read_text())
    r = raw.astype(np.float32)
    r = np.clip((r - np.percentile(r, 1)) / (np.percentile(r, 99.5) - np.percentile(r, 1)), 0, 1)
    rgb = np.repeat(r[..., None], 3, -1)

    keys = SETS[args.set]
    if args.set == "all":
        fig, axes = plt.subplots(3, 3, figsize=(17, 18.6))
        panels = [("Raw (native z slice)", None, None), ("Ground truth", gt, None)]
    else:
        fig, axes = plt.subplots(1, 5, figsize=(25, 6.0))
        panels = [("Ground truth", gt, None)]
    for key in keys:
        panels.append((TITLES[key], np.asarray(load(key))[args.z], scores[key]))
    for ax, (title, seg, sc) in zip(axes.flat, panels):
        if seg is None:
            ax.imshow(rgb)
        else:
            m = (seg > 0)[..., None]
            ax.imshow(np.where(m, 0.55 * colorize(seg) + 0.45 * rgb, rgb))
        if sc is not None:
            a = sc["as_is"]["full"]  # the task's metrics on the whole GT box, as produced
            title += f"\nVOI {a['voi_total']:.2f} · ARAND {a['arand']:.2f} · PQ {a['pq']:.2f}"
        ax.set_title(title, fontsize={"all": 13}.get(args.set, 17), loc="left")
        ax.set_xticks([]); ax.set_yticks([])
    if args.set == "all":
        fig.suptitle(f"GT box, native z = {z0 + args.z} (25 × 10 × 10 nm voxels); scores on the whole GT box",
                     fontsize=14, x=0.01, ha="left")
    fig.tight_layout(h_pad=2.5)
    out = ROOT / {"all": "outputs/figures/compare_all_methods.png"}.get(args.set,
                                                                     f"outputs/figures/compare_{args.set}_row.png")
    fig.savefig(out, dpi=110, bbox_inches="tight", pad_inches=0.1)
    print(rel(out))


if __name__ == "__main__":
    main()
