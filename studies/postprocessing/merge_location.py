"""Where do the block-made false merges sit relative to the block grid? Tests three possible anisotropies.

The affinity stored at voxel p is the pair (p, p + e) with e = +1 or +10 along one axis, so a block sees the pairs
crossing its upper face from inside and those crossing its lower face only through context. The data are also
anisotropic (z upsampled 3.1x from 25 nm) and the long-range repulsion is axis-aligned. So block-made merges might be
  (a) more frequent just below a block's upper face than just above its lower face (direction of the offsets),
  (b) more frequent at z faces than at y / x faces, or the reverse                  (anisotropy),
  (c) concentrated at block edges and corners                                       (axis-aligned repulsion).

Merged pairs are those of the skeleton metric (skeleton_scores.py): two GT objects with skeleton nodes in the same
predicted segment. Each merged pair of a blockwise run is
  block-only  if the exact mutex watershed (no blocks, same affinities and priorities) does not merge it, and
  shared      if the exact run merges it too (the affinities' own merge; the control, in the same tissue).
A merge is placed where the two objects come closest inside the merging segment: the midpoint of the closest pair of
their boundary voxels within that segment (anisotropic distance; 25 x 10 x 10 nm). It works for merges through a gap
or through a third object, unlike a contact surface. Positions are taken on the 8 nm grid, per axis inside the
run's block grid (mod B). A merge is "at a face" of an axis if it is within BAND voxels of one (the reach of the
long-range affinities); uniform placement would put 2 * BAND / B of merges there. 95 % intervals: binomial (Wilson).

Writes outputs/merge_location.json and outputs/figures/merge_location.png.
Usage (env liconn-seg): python studies/postprocessing/merge_location.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "studies/shared"))
from crop_segs import load  # noqa: E402
from liconn_seg.common import GT_BOX_NATIVE, NATIVE_VOXEL_NM  # noqa: E402
from liconn_seg.evaluate import load_gt  # noqa: E402

BAND = 10  # voxels (8 nm)
# (row, label, block size, grid offset in 8 nm voxels)
RUNS = [("fast10f", "fragment graph, one layout, 128³", 128, 0),
        ("d3_consensus", "consensus, vs layout A (origin)", 128, 0),
        ("d3_consensus", "consensus, vs layout B (shifted 64)", 128, 64),
        ("stitch10f", "mia-evals voxel stitching, 512³", 512, 0)]


def wilson(k: int, n: int) -> list[float]:
    if n == 0:
        return [float("nan")] * 2
    p, z = k / n, 1.96
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return [float(c - h), float(c + h)]


def merged_triples(seg: np.ndarray, node_zyx: np.ndarray, node_gt: np.ndarray) -> dict:
    """{(gt_a, gt_b): segment} for every merged pair (the segment holding the most nodes of the two)."""
    s = seg[tuple(node_zyx.T)]
    ok = (s > 0) & (node_gt > 0)
    s, g = s[ok], node_gt[ok]
    out: dict = {}
    for sg in np.unique(s):
        ids, cnt = np.unique(g[s == sg], return_counts=True)
        for i in range(len(ids)):
            for j in range(i + 1, len(ids)):
                key = (int(ids[i]), int(ids[j]))
                w = int(min(cnt[i], cnt[j]))
                if key not in out or w > out[key][1]:
                    out[key] = (int(sg), w)
    return {k: v[0] for k, v in out.items()}


def locate(seg: np.ndarray, gt: np.ndarray, pairs: dict, boxes: dict) -> dict:
    """Closest-approach midpoint (native voxel coordinates, float) of each merged pair inside its segment."""
    by_seg: dict = {}
    for key, sg in pairs.items():
        by_seg.setdefault(sg, []).append(key)
    out = {}
    for sg, keys in by_seg.items():
        sl = boxes[sg]
        m = seg[sl] == sg
        g = gt[sl]
        off = np.array([s.start for s in sl])
        bnd = {}
        for oid in {i for k in keys for i in k}:
            mo = m & (g == oid)
            b = mo & ~ndi.binary_erosion(mo)
            bnd[oid] = (np.argwhere(b) + off).astype(np.float64)
        for a, b in keys:
            pa, pb = bnd[a], bnd[b]
            if len(pa) == 0 or len(pb) == 0:
                continue
            ta = cKDTree(pa * NATIVE_VOXEL_NM)
            d, i = ta.query(pb * NATIVE_VOXEL_NM)
            j = int(np.argmin(d))
            out[(a, b)] = ((pa[i[j]] + pb[j]) / 2, float(d[j]))
    return out


def to_8nm(p: np.ndarray) -> np.ndarray:
    return (p + GT_BOX_NATIVE[:, 0] + 0.5) * NATIVE_VOXEL_NM / 8.0


def summarise(pos: np.ndarray, block: int, offset: int) -> dict:
    r = np.mod(pos + offset, block)
    lower, upper = r < BAND, r >= block - BAND
    near = lower | upper
    n = len(pos)
    res = {"n": n, "expected_at_face_per_axis": 2 * BAND / block}
    for a, ax in enumerate("zyx"):
        k = int(near[:, a].sum())
        res[f"{ax}_at_face"] = {"share": k / n if n else float("nan"), "ci95": wilson(k, n),
                                "lower": int(lower[:, a].sum()), "upper": int(upper[:, a].sum())}
    kk = near.sum(1)
    for k, name in [(0, "interior"), (1, "one_face"), (2, "edge"), (3, "corner")]:
        res[name] = int((kk == k).sum())
    lo, up = int(lower.sum()), int(upper.sum())
    res["all_axes_lower_vs_upper"] = {"lower": lo, "upper": up, "upper_share": up / (lo + up) if lo + up else float("nan"),
                                      "ci95": wilson(up, lo + up)}
    res["r"] = r.tolist()
    return res


def main():
    gt = load_gt()
    shape = gt.shape
    _, gt = np.unique(gt, return_inverse=True)
    gt = gt.reshape(shape).astype(np.int64)
    sk = np.load(ROOT / "outputs/skeletons/gt_skeletons.npz")
    node_zyx = sk["vertices"]
    node_gt = gt[tuple(node_zyx.T)]
    exact = np.asarray(load("exact_mws")).astype(np.int64)
    exact_pairs = set(merged_triples(exact, node_zyx, node_gt))
    out = {"protocol": __doc__.split("Writes")[0].strip(), "band_voxels_8nm": BAND,
           "exact_merged_pairs": len(exact_pairs)}
    cache, figdata = {}, {}
    for row, label, block, offset in RUNS:
        if row not in cache:
            seg = np.asarray(load(row)).astype(np.int64)
            _, segc = np.unique(seg, return_inverse=True)
            segc = segc.reshape(shape).astype(np.int64)  # compact ids, 0 stays 0
            boxes = {i + 1: s for i, s in enumerate(ndi.find_objects(segc)) if s is not None}
            pairs = merged_triples(segc, node_zyx, node_gt)
            cache[row] = (pairs, locate(segc, gt, pairs, boxes))
        pairs, loc = cache[row]
        res = {"row": row, "block": block, "grid_offset": offset, "merged_pairs": len(pairs), "located": len(loc)}
        for kind, keys in [("block_only", [k for k in loc if k not in exact_pairs]),
                           ("shared", [k for k in loc if k in exact_pairs])]:
            pos = to_8nm(np.array([loc[k][0] for k in keys])) if keys else np.zeros((0, 3))
            res[kind] = summarise(pos, block, offset)
            res[kind]["gap_nm_median"] = float(np.median([loc[k][1] for k in keys])) if keys else float("nan")
        out[label] = res
        figdata[label] = res
        b, s = res["block_only"], res["shared"]
        f = lambda d, ax: f"{100 * d[f'{ax}_at_face']['share']:.0f}%"
        print(f"{label:38s} merged {len(pairs):4d} | block-only {b['n']:4d}: at face z {f(b, 'z')} y {f(b, 'y')} "
              f"x {f(b, 'x')} (uniform {100 * b['expected_at_face_per_axis']:.0f}%), upper share "
              f"{b['all_axes_lower_vs_upper']['upper_share']:.2f}, edges {b['edge']} corners {b['corner']} | shared "
              f"{s['n']:4d}: at face z {f(s, 'z')} y {f(s, 'y')} x {f(s, 'x')}, upper share "
              f"{s['all_axes_lower_vs_upper']['upper_share']:.2f}", flush=True)
    for v in out.values():
        if isinstance(v, dict):
            for kind in ("block_only", "shared"):
                if kind in v:
                    v[kind].pop("r", None) if False else None
    (ROOT / "outputs/merge_location.json").write_text(json.dumps(
        {k: ({kk: ({x: y for x, y in vv.items() if x != "r"} if isinstance(vv, dict) else vv) for kk, vv in v.items()}
             if isinstance(v, dict) else v) for k, v in out.items()}, indent=1))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, len(figdata), figsize=(4.4 * len(figdata), 3.8), sharey=True)
    for axp, (label, res) in zip(axes, figdata.items()):
        B = res["block"]
        bins = np.linspace(0, B, 17)
        mid = (bins[:-1] + bins[1:]) / 2
        for kind, ls in [("block_only", "-"), ("shared", ":")]:
            r = np.array(res[kind]["r"]).reshape(-1, 3)
            for a, (name, col) in enumerate(zip("zyx", ["#1f5fa8", "#c2571a", "#2f8f5b"])):
                h, _ = np.histogram(r[:, a], bins)
                axp.plot(mid, h / max(len(r), 1) * 16, ls=ls, lw=2 if ls == "-" else 1.2, color=col,
                         label=f"{name}, {kind.replace('_', '-')}" if label == next(iter(figdata)) else None)
        axp.axhline(1, color="#888", lw=1, ls="--")
        axp.set_title(f"{label}\nblock-only {res['block_only']['n']}, shared {res['shared']['n']}", fontsize=9, loc="left")
        axp.set_xlabel("position inside the block (8 nm voxels; 0 = lower face)")
    axes[0].set_ylabel("merges per bin / uniform (1 = even)")
    axes[0].legend(frameon=False, fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(ROOT / "outputs/figures/merge_location.png", dpi=130)


if __name__ == "__main__":
    main()
