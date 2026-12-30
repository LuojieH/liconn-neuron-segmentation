"""GT-free error proxies for a connectome segmentation, checked against GT on the GT box (RESULTS.md section 5,
"Evaluations without ground truth").

Two proxies, computed without GT from the segmentation and the model's own affinities:
  1. Affinity constraint violations (the analogue of Cellpose's flow error). On the 8 nm grid of the GT box:
     merge signal of an object = fraction (or count) of its internal long-range voxel pairs (offset 10, all three
     axes) whose affinity says "different" (< 0.5), and its hotspot: the largest such count inside any one 400 nm
     cube (a merge is a local bridge, which a whole-object fraction dilutes); split signal = fraction of the short-range pairs on its boundary with other
     objects whose affinity says "same" (>= 0.5).
  2. Dangling ends: kimimaro skeletons of the predicted objects (native grid, same TEASAR settings as the GT
     skeletons); endpoints farther than 300 nm from the box faces, per object (count and per µm of skeleton). A split
     leaves two interior ends; true neurite tips (spines, boutons) add noise.
GT errors, defined as in connectomics on the GT skeletons (pipeline/04_evaluate.py's cache): a (predicted object, GT
neuron) pair counts when it shares >= 5 skeleton nodes (~0.1 µm). An object is a MERGE if it pairs with >= 2 GT
neurons; it is a SPLIT PIECE if the GT neuron it shares most nodes with pairs with >= 2 objects. Population: objects
with at least one pair. Reported: AUROC of each proxy for its error (and object size as the naive baseline), and per
400 nm cube the Spearman correlation of violation density with the cube's merge VOI and of end density with its
split VOI (8 nm GT, GT-foreground voxels, cubes with >= 30 % foreground).
Outputs: outputs/qc/gt_free_proxies.json, the per-object signals in outputs/qc/gt_free_proxies_objects.npz (for the
bootstrap intervals of qc_bootstrap.py) and a table.
Usage (after the pipeline): python studies/metrics/gt_free_proxies.py [--seg outputs/consensus10f.zarr/segmentation/s0]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import zarr
from scipy.stats import rankdata, spearmanr

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import metrics as M  # noqa: E402
from liconn_seg.common import NATIVE_VOXEL_NM, rel  # noqa: E402
from liconn_seg.evaluate import TEASAR, load_gt, seg_on_gt_grid, skeletonise  # noqa: E402

BOX8 = (slice(54, 659), slice(364, 966), slice(364, 966))  # GT box on the 8 nm grid (gt_8nm/s0)
CUBE8 = 50  # 400 nm cubes
MIN_NODES = 5
FACE_NM = 300


def auroc(score: np.ndarray, label: np.ndarray) -> float:
    pos, neg = label.sum(), (~label).sum()
    if pos == 0 or neg == 0:
        return float("nan")
    r = rankdata(score)
    return float((r[label].sum() - pos * (pos + 1) / 2) / (pos * neg))


def main():
    import fastremap
    import kimimaro

    ap = argparse.ArgumentParser()
    ap.add_argument("--seg", default=str(ROOT / "outputs/consensus10f.zarr/segmentation/s0"))
    ap.add_argument("--affs", default=str(ROOT / "outputs/liconn10f.zarr/affs/s0"))
    a = ap.parse_args()

    # --- 8 nm crop: segmentation, affinities, GT (8 nm, for the cube errors) ---
    seg8_raw = np.asarray(zarr.open_array(a.seg, mode="r")[BOX8])
    seg8, remap = fastremap.renumber(seg8_raw, in_place=False)  # compact ids (0 stays 0)
    seg8 = seg8.astype(np.int64)
    n = int(seg8.max()) + 1
    affs = zarr.open_array(a.affs, mode="r")
    from liconn_seg.common import OFFSETS_ZYX
    viol, inside, attr, cross = (np.zeros(n) for _ in range(4))
    for c, off in enumerate(OFFSETS_ZYX):
        ax, d = int(np.argmax(off)), int(max(off))
        A = np.asarray(affs[(c,) + BOX8])
        lo, hi = [slice(None)] * 3, [slice(None)] * 3
        lo[ax], hi[ax] = slice(0, -d), slice(d, None)
        p, q, v = seg8[tuple(lo)], seg8[tuple(hi)], A[tuple(lo)]
        if d == 10:
            same = (p == q) & (p > 0)
            inside += np.bincount(p[same], minlength=n)
            viol += np.bincount(p[same & (v < 128)], minlength=n)
        else:
            x = (p != q) & (p > 0) & (q > 0)
            cross += np.bincount(p[x], minlength=n) + np.bincount(q[x], minlength=n)
            y = x & (v >= 128)
            attr += np.bincount(p[y], minlength=n) + np.bincount(q[y], minlength=n)
        print(f"affinity channel {c} done", flush=True)
    merge_sig = np.where(inside > 0, viol / np.maximum(inside, 1), 0)
    split_sig = np.where(cross > 0, attr / np.maximum(cross, 1), 0)

    # --- predicted skeletons on the native grid (same object ids via the remap) ---
    gt = load_gt()
    pred_nat = seg_on_gt_grid(a.seg)
    pred_nat = fastremap.remap(pred_nat, remap, preserve_missing_labels=True).astype(np.int64)
    sk = kimimaro.skeletonize(np.ascontiguousarray(pred_nat.astype(np.uint32)), teasar_params=TEASAR,
                              anisotropy=tuple(float(v) for v in NATIVE_VOXEL_NM), dust_threshold=0,
                              fix_branching=True, progress=False, parallel=4)
    shape_nm = np.array(pred_nat.shape) * NATIVE_VOXEL_NM
    ends, length = np.zeros(n), np.zeros(n)
    end_pos = []
    for lab, s in sk.items():
        if lab >= n:
            continue
        deg = np.bincount(s.edges.ravel(), minlength=len(s.vertices))
        e = s.vertices[deg == 1]
        interior = np.all((e > FACE_NM) & (e < shape_nm - FACE_NM), axis=1)
        ends[lab] = interior.sum()
        end_pos.append(e[interior])
        seg_len = np.linalg.norm(s.vertices[s.edges[:, 0]] - s.vertices[s.edges[:, 1]], axis=1).sum()
        length[lab] = seg_len / 1000
    end_pos = np.concatenate(end_pos) if end_pos else np.zeros((0, 3))
    end_density = np.where(length > 0, ends / np.maximum(length, 1e-9), 0)

    # --- GT errors from the GT skeletons ---
    compact, _ = fastremap.renumber(gt, in_place=False)
    g = skeletonise(compact.astype(np.uint32), 16, ROOT / "outputs/skeletons/gt_skeletons.npz")
    v = g["vertices"]
    node_pred = pred_nat[v[:, 0], v[:, 1], v[:, 2]]
    node_gt = g["labels"].astype(np.int64)
    ok = node_pred > 0
    pairs, cnt = np.unique(np.stack([node_pred[ok], node_gt[ok]]), axis=1, return_counts=True)
    keep = cnt >= MIN_NODES
    pairs, cnt = pairs[:, keep], cnt[keep]
    partners_of_pred = np.bincount(pairs[0], minlength=n)
    partners_of_gt = {gl: int((pairs[1] == gl).sum()) for gl in np.unique(pairs[1])}
    dom = {}
    for (pl, gl), c in zip(pairs.T, cnt):
        if c > dom.get(pl, (None, -1))[1]:
            dom[pl] = (gl, c)
    objs = np.array(sorted(dom))
    merged = partners_of_pred[objs] >= 2
    split = np.array([partners_of_gt[dom[o][0]] >= 2 for o in objs])
    size = np.bincount(seg8.ravel(), minlength=n)[objs].astype(float)

    obj = {"objects": int(len(objs)), "merged": int(merged.sum()), "split_pieces": int(split.sum()),
           "merge": {"violation_fraction": auroc(merge_sig[objs], merged),
                     "violation_count": auroc(viol[objs], merged),
                     "baseline_size": auroc(size, merged)},
           "split": {"boundary_attraction_fraction": auroc(split_sig[objs], split),
                     "interior_ends": auroc(ends[objs], split),
                     "interior_ends_per_um": auroc(end_density[objs], split),
                     "baseline_minus_size": auroc(-size, split)}}

    # --- 400 nm cubes ---
    gt8 = np.asarray(zarr.open_array(str(ROOT / "outputs/liconn10f.zarr/gt_8nm/s0"), mode="r")[:])
    vio_map = np.zeros(seg8.shape, np.float32)  # internal long-range violations, located at the pair's first voxel
    for c, off in enumerate(OFFSETS_ZYX):
        ax, d = int(np.argmax(off)), int(max(off))
        if d != 10:
            continue
        A = np.asarray(affs[(c,) + BOX8])
        lo, hi = [slice(None)] * 3, [slice(None)] * 3
        lo[ax], hi[ax] = slice(0, -d), slice(d, None)
        p, q = seg8[tuple(lo)], seg8[tuple(hi)]
        vio_map[tuple(lo)] += ((p == q) & (p > 0) & (A[tuple(lo)] < 128))
    hot = np.zeros(n)  # merge hotspot: an object's largest violation count inside any one 400 nm cube
    for z in range(0, seg8.shape[0], CUBE8):
        for y in range(0, seg8.shape[1], CUBE8):
            for x in range(0, seg8.shape[2], CUBE8):
                sl = (slice(z, z + CUBE8), slice(y, y + CUBE8), slice(x, x + CUBE8))
                hot = np.maximum(hot, np.bincount(seg8[sl].ravel(), weights=vio_map[sl].ravel(), minlength=n))
    obj["merge"]["violation_hotspot_400nm"] = auroc(hot[objs], merged)
    (ROOT / "outputs/qc").mkdir(parents=True, exist_ok=True)
    np.savez(ROOT / "outputs/qc/gt_free_proxies_objects.npz", objects=objs, merged=merged, split=split, size=size,
             violation_hotspot=hot[objs], violation_count=viol[objs], interior_ends_per_um=end_density[objs])
    e8 = np.floor(end_pos / 8).astype(int)  # native nm -> 8 nm voxel of the box (both start at the box corner)
    cubes = []
    for z in range(0, seg8.shape[0] - CUBE8 + 1, CUBE8):
        for y in range(0, seg8.shape[1] - CUBE8 + 1, CUBE8):
            for x in range(0, seg8.shape[2] - CUBE8 + 1, CUBE8):
                sl = (slice(z, z + CUBE8), slice(y, y + CUBE8), slice(x, x + CUBE8))
                fg = gt8[sl] > 0
                if fg.mean() < 0.3:
                    continue
                t = M.contingency(gt8[sl][fg], seg8[sl][fg], ignore_id=None)
                voi = M.voi_from_table(t)
                inb = np.all((e8 >= [z, y, x]) & (e8 < [z + CUBE8, y + CUBE8, x + CUBE8]), axis=1).sum()
                cubes.append((vio_map[sl].sum() / fg.sum(), inb, voi["voi_merge"], voi["voi_split"]))
    cubes = np.array(cubes)
    cube = {"cubes": int(len(cubes)),
            "violation_density_vs_merge_voi_spearman": float(spearmanr(cubes[:, 0], cubes[:, 2])[0]),
            "interior_ends_vs_split_voi_spearman": float(spearmanr(cubes[:, 1], cubes[:, 3])[0])}
    res = {"protocol": __doc__.split("Outputs")[0].strip(), "segmentation": rel(a.seg), "object_level": obj,
           "cube_level": cube}
    out = ROOT / "outputs/qc/gt_free_proxies.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1))
    print(json.dumps({"object_level": obj, "cube_level": cube}, indent=1))


if __name__ == "__main__":
    main()
