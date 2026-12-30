"""Audit of the provided data (raw + GT): sanity checks behind the pre-processing decisions. CPU only, about a minute.

Checks: metadata consistency, raw slice quality, GT density / background meaning, disconnected and tiny
GT objects, object size dominance, and GT-to-prediction alignment (needs outputs/smoke/axis_check_window.npz
from the axis check, an archived study).

Usage: python studies/preprocessing/audit_inputs.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import zarr
from scipy import ndimage as ndi

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from liconn_seg.common import DATA_ZARR, GT_BOX_NATIVE, NATIVE_VOXEL_NM, NATIVE_VOXEL_NM_DECLARED, ROOT  # noqa: E402


def auroc(score, label):
    score, label = score.ravel(), label.ravel()
    r = np.empty(score.size)
    r[np.argsort(score, kind="stable")] = np.arange(1, score.size + 1)
    p = label.sum()
    return (r[label].sum() - p * (p + 1) / 2) / (p * (label.size - p))


def main():
    out = {}
    raw_a = zarr.open_array(str(DATA_ZARR / "raw/s0"), mode="r")
    gt_a = zarr.open_array(str(DATA_ZARR / "labels/gt/s0"), mode="r")
    gt_group = json.loads((DATA_ZARR / "labels/gt/zarr.json").read_text())["attributes"]["ome"]
    tr = gt_group["multiscales"][0]["datasets"][0]["coordinateTransformations"][1]["translation"]
    out["gt_translation_matches_box"] = bool(np.allclose(tr, GT_BOX_NATIVE[:, 0] * NATIVE_VOXEL_NM_DECLARED))
    out["gt_shape_matches_box"] = list(gt_a.shape) == (GT_BOX_NATIVE[:, 1] - GT_BOX_NATIVE[:, 0]).tolist()
    out["labels_group_has_zarr_json"] = (DATA_ZARR / "labels/zarr.json").exists()

    raw, gt = raw_a[:], gt_a[:]
    m = raw.reshape(raw.shape[0], -1).mean(1)
    d = np.abs(np.diff(raw.astype(np.float32), axis=0)).reshape(raw.shape[0] - 1, -1).mean(1)
    out["raw"] = {"min": int(raw.min()), "max": int(raw.max()), "p0.1_p99.9": np.percentile(raw, [0.1, 99.9]).tolist(),
                  "slice_mean_first_last": [float(m[:10].mean()), float(m[-10:].mean())],
                  "slice_diff_min_median_max": [float(d.min()), float(np.median(d)), float(d.max())]}

    fg = gt != 0
    ids, cnt = np.unique(gt[fg], return_counts=True)
    dist = ndi.distance_transform_edt(~fg, sampling=NATIVE_VOXEL_NM)
    out["gt"] = {"objects": int(ids.size), "background_fraction": float(1 - fg.mean()),
                 "bg_distance_to_label_nm_median_p99_max": [float(np.median(dist[~fg])),
                                                            float(np.percentile(dist[~fg], 99)), float(dist.max())],
                 "largest_objects_pct_of_fg": {int(i): round(100 * c / cnt.sum(), 1)
                                               for i, c in sorted(zip(ids, cnt), key=lambda t: -t[1])[:5]},
                 "objects_under_100_voxels": {int(i): int(c) for i, c in zip(ids, cnt) if c < 100},
                 "objects_under_1000_voxels": int((cnt < 1000).sum())}
    n_split, stray_pieces, stray_vox = 0, 0, 0
    for i, sl in enumerate(ndi.find_objects(gt), start=1):
        if sl is None:
            continue
        lab, n = ndi.label(gt[sl] == i, structure=np.ones((3, 3, 3), bool))
        if n <= 1:
            continue
        n_split += 1
        sizes = np.bincount(lab.ravel())
        main = sizes[1:].argmax() + 1
        for k, bb in enumerate(ndi.find_objects(lab), start=1):
            if k == main:
                continue
            glob = [slice(s.start + b.start, s.start + b.stop) for s, b in zip(sl, bb)]
            if not any(g.start == 0 or g.stop == gt.shape[a] for a, g in enumerate(glob)):
                stray_pieces += 1
                stray_vox += int(sizes[k])
    out["gt"]["ids_with_multiple_26conn_pieces"] = n_split
    out["gt"]["interior_stray_pieces"] = stray_pieces
    out["gt"]["interior_stray_fraction_of_fg"] = round(stray_vox / fg.sum(), 4)

    win = ROOT / "outputs/smoke/axis_check_window.npz"
    if win.exists():
        w = np.load(win)
        inside, g = w["aff"].astype(np.float32)[:3].mean(0), w["gt"] != 0
        c = (slice(12, -12),) * 3
        out["alignment_auroc"] = {
            "as_given": round(auroc(inside[c], g[c]), 4),
            "best_shift_within_pm2_vox": max(
                ((round(auroc(inside[c], np.roll(g, s, axis=(0, 1, 2))[c]), 4), s)
                 for s in [(a, b, e) for a in (-2, -1, 0, 1, 2) for b in (-2, -1, 0, 1, 2) for e in (-2, -1, 0, 1, 2)]),
                key=lambda t: t[0]),
            "y_x_swapped": round(auroc(inside[c], g.transpose(0, 2, 1)[c]), 4),
            "z_flipped": round(auroc(inside[c], g[::-1][c]), 4)}
    print(json.dumps(out, indent=1, default=str))
    (ROOT / "outputs/audit").mkdir(parents=True, exist_ok=True)
    (ROOT / "outputs/audit/audit_inputs.json").write_text(json.dumps(out, indent=1, default=str))


if __name__ == "__main__":
    main()
