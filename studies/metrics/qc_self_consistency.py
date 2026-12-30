"""GT-free quality control by self-consistency (idea from SmartEM, Meirovitch et al., Nat Methods 2026, whose error
network is trained on disagreements between fast- and slow-scan segmentations), tested on the GT box.

The default pipeline already segments the volume twice: two block layouts (grid at the origin and shifted by 64
voxels), combined by the consensus. A = the final consensus segmentation; B_k = the two single-layout segmentations
(outputs/consensus10f_work/grid{0,64}.zarr). Their disagreement costs nothing extra in production and needs no GT;
the GT is used only to check whether disagreement finds A's errors.

Object level: population = objects of A with >= 2000 voxels in the box and >= 50 % of them on GT foreground
(the voxels the metrics can judge). Error = best IoU with a GT object <= 0.5 (PQ false positive), IoU taken on GT
foreground. Instability = 1 - best IoU with an object of B_k (label 0 never matches), averaged over k. A consensus
object is a piece of one object in each layout, so instability is high where the layouts disagree.
Baseline GT-free signal: small objects are suspect (score = -size).

Region level (SmartEM-like map): 400 nm cubes (16 x 40 x 40 native voxels). Disagreement = VOI(A, B_k) on all cube
voxels, averaged over k. Error = VOI(GT, A) on the cube's GT-foreground voxels. Cubes with >= 30 % foreground.
Baseline: number of A objects in the cube.

Usage (after the pipeline): python studies/metrics/qc_self_consistency.py
Writes outputs/qc/self_consistency.json, the per-object and per-cube values in outputs/qc/self_consistency_objects.npz
(for the bootstrap intervals of qc_bootstrap.py), outputs/qc/self_consistency.png and prints a table.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import rankdata, spearmanr

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from liconn_seg.common import rel  # noqa: E402
import zarr  # noqa: E402
from liconn_seg.evaluate import load_gt, sample_on_gt_grid, seg_on_gt_grid  # noqa: E402

OUT = ROOT / "outputs/qc"
FINAL = ROOT / "outputs/consensus10f.zarr/segmentation/s0"
WORK = ROOT / "outputs/consensus10f_work"
LAYOUTS = {"layout_grid0": (WORK / "grid0.zarr/segmentation/s0", 0),  # name -> (store, shift in voxels)
           "layout_grid64": (WORK / "grid64.zarr/segmentation/s0", 64)}


def load_layout(store: Path, shift: int) -> np.ndarray:
    """A single-layout segmentation on the native GT grid. The shifted layout ran on affinities with `shift` voxels
    of zeros prepended, so its voxel i is voxel i - shift of the volume."""
    arr = zarr.open_array(str(store), mode="r")
    off = np.asarray(arr.attrs["offset"], float) - shift * np.asarray(arr.attrs["voxel_size"], float)
    return sample_on_gt_grid(arr, off, arr.attrs["voxel_size"])
MIN_SIZE, MIN_FG_FRAC = 2000, 0.5
CUBE, MIN_CUBE_FG = (16, 40, 40), 0.3
FLAG = 0.2  # flag the top 20 % most suspicious


def auroc(score, y):
    y = np.asarray(y, bool)
    if y.all() or not y.any():
        return float("nan")
    r = rankdata(score)
    return float((r[y].sum() - y.sum() * (y.sum() + 1) / 2) / (y.sum() * (~y).sum()))


def overlaps(a, b):
    """Contingency of two flat label arrays: unique pairs and their counts."""
    key, cnt = np.unique(np.stack([a, b]), axis=1, return_counts=True)
    return key[0], key[1], cnt


def best_iou(a, b, size_a, size_b, skip_b0=True):
    """For every label of a: max IoU with a label of b."""
    la, lb, c = overlaps(a, b)
    if skip_b0:
        m = lb != 0
        la, lb, c = la[m], lb[m], c[m]
    iou = c / (size_a[la] + size_b[lb] - c)
    out = {}
    order = np.lexsort((iou, la))
    for l, v in zip(la[order], iou[order]):
        out[int(l)] = float(v)  # last one per label is the max
    return out


def sizes(x):
    u, c = np.unique(x, return_counts=True)
    return dict(zip(u.tolist(), c.tolist()))


class Lookup(dict):
    def __getitem__(self, k):  # vectorised lookup
        return np.array([dict.__getitem__(self, int(i)) for i in k], float)


def voi(a, b):
    if a.size == 0:
        return float("nan")
    _, _, c = overlaps(a, b)
    p = c / c.sum()
    pa = np.unique(a, return_counts=True)[1] / a.size
    pb = np.unique(b, return_counts=True)[1] / b.size
    h = lambda q: -(q * np.log2(q)).sum()  # noqa: E731
    return float(2 * h(p) - h(pa) - h(pb))


def object_level(gt, A, Bs):
    fg = gt > 0
    a, g = A.ravel(), gt.ravel()
    size_a = Lookup(sizes(a))
    fg_a = Lookup(sizes(a[fg.ravel()]))
    labels = np.array([l for l in size_a if l != 0 and size_a.get(l) >= MIN_SIZE
                       and fg_a.get(l, 0) >= MIN_FG_FRAC * size_a.get(l)])
    # IoU with GT on GT foreground
    m = fg.ravel()
    gt_iou = best_iou(a[m], g[m], Lookup({**{0: 0}, **sizes(a[m])}), Lookup(sizes(g[m])), skip_b0=True)
    err_iou = np.array([gt_iou.get(int(l), 0.0) for l in labels])
    inst = []
    for B in Bs:
        b = B.ravel()
        bi = best_iou(a, b, size_a, Lookup(sizes(b)))
        inst.append(np.array([1 - bi.get(int(l), 0.0) for l in labels]))
    inst = np.mean(inst, axis=0)
    # centroid x per label
    xcoord = np.broadcast_to(np.arange(A.shape[2]), A.shape).ravel()
    keep = np.isin(a, labels)
    u, inv = np.unique(a[keep], return_inverse=True)
    xs_sum = np.bincount(inv, weights=xcoord[keep])
    xs_n = np.bincount(inv)
    cx = dict(zip(u.tolist(), (xs_sum / xs_n).tolist()))
    xs = np.array([cx[int(l)] for l in labels])
    size = np.array([size_a.get(int(l)) for l in labels], float)
    return {"labels": labels, "instability": inst, "gt_iou": err_iou, "size": size, "cx": xs}


def object_stats(o, sel):
    err = o["gt_iou"][sel] <= 0.5
    inst, size = o["instability"][sel], o["size"][sel]
    n = sel.sum()
    k = max(1, int(round(FLAG * n)))
    top_inst = np.argsort(-inst)[:k]
    top_small = np.argsort(size)[:k]
    rho = spearmanr(inst, 1 - o["gt_iou"][sel]).statistic
    return {"objects": int(n), "errors": int(err.sum()), "error_rate": float(err.mean()),
            "auroc_instability": auroc(inst, err), "auroc_small_size": auroc(-size, err),
            "spearman_instability_vs_1-iou": float(rho),
            f"top{int(FLAG * 100)}_precision_instability": float(err[top_inst].mean()),
            f"top{int(FLAG * 100)}_recall_instability": float(err[top_inst].sum() / max(1, err.sum())),
            f"top{int(FLAG * 100)}_precision_small": float(err[top_small].mean()),
            f"top{int(FLAG * 100)}_recall_small": float(err[top_small].sum() / max(1, err.sum()))}


def cube_level(gt, A, Bs):
    rows = []
    nz, ny, nx = (s // c for s, c in zip(gt.shape, CUBE))
    for i in range(nz):
        for j in range(ny):
            for k in range(nx):
                sl = tuple(slice(n * c, (n + 1) * c) for n, c in zip((i, j, k), CUBE))
                g, a = gt[sl].ravel(), A[sl].ravel()
                fg = g > 0
                if fg.mean() < MIN_CUBE_FG:
                    continue
                rows.append((np.mean([voi(a, B[sl].ravel()) for B in Bs]), voi(g[fg], a[fg]),
                             len(np.unique(a[a > 0])), (k + 0.5) * CUBE[2]))
    d, e, nobj, cx = map(np.array, zip(*rows))
    return {"disagreement": d, "error_voi": e, "n_objects": nobj.astype(float), "cx": cx}


def cube_stats(c, sel):
    d, e, n = c["disagreement"][sel], c["error_voi"][sel], c["n_objects"][sel]
    k = max(1, int(round(FLAG * sel.sum())))
    share = lambda s: float(e[np.argsort(-s)[:k]].sum() / e.sum())  # noqa: E731
    return {"cubes": int(sel.sum()), "spearman_disagreement": float(spearmanr(d, e).statistic),
            "spearman_n_objects": float(spearmanr(n, e).statistic),
            f"top{int(FLAG * 100)}_error_share_disagreement": share(d),
            f"top{int(FLAG * 100)}_error_share_n_objects": share(n),
            f"top{int(FLAG * 100)}_error_share_random": FLAG}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    gt = load_gt()
    A = seg_on_gt_grid(FINAL)
    Bs = [load_layout(*v) for v in LAYOUTS.values()]
    pair = {k: voi(A.ravel(), B.ravel()) for k, B in zip(LAYOUTS, Bs)}
    pair["layout_grid0_vs_grid64"] = voi(Bs[0].ravel(), Bs[1].ravel())
    o = object_level(gt, A, Bs)
    c = cube_level(gt, A, Bs)
    allo, allc = np.ones(len(o["labels"]), bool), np.ones(len(c["cx"]), bool)
    res = {"run": rel(FINAL), "perturbed": {k: rel(v[0]) for k, v in LAYOUTS.items()}, "whole_box_voi": pair,
           "objects": object_stats(o, allo), "cubes": cube_stats(c, allc)}
    np.savez(OUT / "self_consistency_objects.npz", labels=o["labels"], instability=o["instability"],
             error=o["gt_iou"] <= 0.5, size=o["size"], cube_disagreement=c["disagreement"],
             cube_error_voi=c["error_voi"], cube_n_objects=c["n_objects"])
    s, q = res["objects"], res["cubes"]
    print("whole-box VOI:", {k: round(v, 3) for k, v in pair.items()})
    print(f"objects {s['objects']} (errors {s['errors']}, {s['error_rate']:.2f}) | AUROC instability "
          f"{s['auroc_instability']:.3f} vs small-size {s['auroc_small_size']:.3f} | top20 recall "
          f"{s['top20_recall_instability']:.2f} vs {s['top20_recall_small']:.2f}")
    print(f"cubes {q['cubes']} | Spearman disagreement {q['spearman_disagreement']:.3f} vs n_objects "
          f"{q['spearman_n_objects']:.3f} | top20 share of error VOI {q['top20_error_share_disagreement']:.2f} vs "
          f"{q['top20_error_share_n_objects']:.2f} (random 0.20)")
    (OUT / "self_consistency.json").write_text(json.dumps({"protocol": __doc__, "results": res}, indent=1,
                                                          default=float))
    plot(o, c)
    print("wrote", rel(OUT / "self_consistency.json"))


def plot(o, c):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(2, 1, figsize=(5.5, 8.5), squeeze=False)
    for col, pipe in enumerate(["default (consensus vs its two layouts)"]):
        err = o["gt_iou"] <= 0.5
        a = ax[0, col]
        a.scatter(o["instability"][~err], o["gt_iou"][~err], s=10, c="#2a6fdb", label="matched (IoU > 0.5)")
        a.scatter(o["instability"][err], o["gt_iou"][err], s=10, c="#d9534f", label="error (IoU <= 0.5)")
        a.axhline(0.5, c="0.6", lw=0.8, ls="--")
        a.set(xlabel="instability across layouts (1 - best IoU, no GT)", ylabel="best IoU with GT",
              title=f"{pipe}: objects")
        a.legend(fontsize=8, frameon=False)
        b = ax[1, col]
        b.scatter(c["disagreement"], c["error_voi"], s=5, c="0.3", alpha=0.5)
        b.set(xlabel="VOI to the layouts in cube (no GT)", ylabel="VOI vs GT in cube", title=f"{pipe}: 400 nm cubes")
    fig.tight_layout()
    fig.savefig(OUT / "self_consistency.png", dpi=150)


if __name__ == "__main__":
    main()
