"""Structural priors as GT-free merge flags: a neuron is a tree (no crossings, no loops) whose calibre changes slowly.
Checked against GT-defined merges on the GT box (RESULTS.md section 5, "Evaluations without ground truth").

Per predicted object (kimimaro skeleton on the native GT grid, same TEASAR settings as the GT skeletons; voxel mask):
  tree topology   x_pairs      pairs of branch points (degree >= 3) within 300 nm of each other: TEASAR draws a
                               crossing (X) as two nearby 3-way junctions; also per µm of skeleton
                  deg4         skeleton nodes with >= 4 branches
                  loops        tunnels through the object, b1 = b0 + b2 - Euler number (26-connectivity), skeletons
                               being trees by construction
  calibre jump    jump_max     at each junction, log of the largest ratio of median radius between the branches that
                               meet there, counting only branches >= 2 µm long (spines on dendrites do not count);
                               the object's maximum
                  jumps_3x     junctions where that ratio is >= 3
GT merges as in gt_free_proxies.py: an object is a MERGE if it holds >= 5 skeleton nodes of each of >= 2 GT neurons;
population: objects with >= 5 nodes of some GT neuron. Reported: AUROC of each flag for merges, with object size as
the baseline, for all objects, for the larger half (where size says less), and size-matched (pairs within
the same size quintile only: what a flag adds beyond size).
Outputs: outputs/qc/structural_priors.json and a table.
Usage: python studies/metrics/structural_priors.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from liconn_seg.common import NATIVE_VOXEL_NM, rel  # noqa: E402
from liconn_seg.evaluate import TEASAR, load_gt, seg_on_gt_grid, skeletonise  # noqa: E402

OUT = ROOT / "outputs"
MIN_NODES, X_DIST_NM, MIN_BRANCH_UM, JUMP_RATIO = 5, 300.0, 2.0, 3.0


def auroc(score, label):
    pos, neg = label.sum(), (~label).sum()
    if not pos or not neg:
        return float("nan")
    r = rankdata(score)
    return float((r[label].sum() - pos * (pos + 1) / 2) / (pos * neg))


def auroc_size_matched(score, label, size, k: int = 5):
    """AUROC counting only (merged, not merged) pairs within the same size quintile: what a flag adds beyond size."""
    edges = np.quantile(size, np.linspace(0, 1, k + 1)[1:-1])
    strata = np.digitize(size, edges)
    conc = tot = 0.0
    for s_ in np.unique(strata):
        m = strata == s_
        pos, neg = score[m & label], score[m & ~label]
        if len(pos) and len(neg):
            d = pos[:, None] - neg[None, :]
            conc += (d > 0).sum() + 0.5 * (d == 0).sum()
            tot += d.size
    return float(conc / tot) if tot else float("nan")


def branches(sk):
    """Split a skeleton into branches between nodes of degree != 2: list of (node ids, length nm)."""
    n = len(sk.vertices)
    adj = [[] for _ in range(n)]
    for a, b in sk.edges:
        adj[a].append(b), adj[b].append(a)
    deg = np.array([len(x) for x in adj])
    key = set(np.flatnonzero(deg != 2).tolist()) or {0}
    seen, out = set(), []
    for s in key:
        for nb in adj[s]:
            if (s, nb) in seen:
                continue
            path, prev, cur = [s], s, nb
            while True:
                path.append(cur)
                seen.add((prev, cur)), seen.add((cur, prev))
                if cur in key:
                    break
                nxt = [x for x in adj[cur] if x != prev]
                if not nxt:
                    break
                prev, cur = cur, nxt[0]
            v = sk.vertices[path]
            out.append((path, float(np.linalg.norm(np.diff(v, axis=0), axis=1).sum())))
    return out, deg


def features(sk) -> dict:
    from scipy.spatial import cKDTree
    br, deg = branches(sk)
    bp = np.flatnonzero(deg >= 3)
    xp = 0
    if len(bp) > 1:
        tree = cKDTree(sk.vertices[bp])
        xp = len(tree.query_pairs(X_DIST_NM))
    length_um = sum(l for _, l in br) / 1000
    rad = np.asarray(sk.radius, float)
    jump, n3 = 0.0, 0
    at = {}
    for path, l in br:
        if l / 1000 < MIN_BRANCH_UM:
            continue
        med = float(np.median(rad[path]))
        for end in (path[0], path[-1]):
            if deg[end] >= 3:
                at.setdefault(end, []).append(med)
    for meds in at.values():
        if len(meds) >= 2 and min(meds) > 0:
            r = max(meds) / min(meds)
            jump = max(jump, float(np.log(r)))
            n3 += r >= JUMP_RATIO
    return {"x_pairs": xp, "x_per_um": xp / max(length_um, 1e-6), "deg4": int((deg >= 4).sum()),
            "jump_max": jump, "jumps_3x": n3, "length_um": length_um}


def loops(mask: np.ndarray) -> int:
    import cc3d
    from skimage.measure import euler_number
    m = np.pad(mask, 1)
    chi = euler_number(m, connectivity=3)
    b0 = int(cc3d.connected_components(m, connectivity=26).max())
    bg = cc3d.connected_components(~m, connectivity=6)
    b2 = int(bg.max()) - 1  # background components other than the outside one (the pad joins the outside)
    return int(b0 + b2 - chi)


def main():
    import fastremap
    import kimimaro
    from scipy import ndimage as ndi

    gt = load_gt()
    pred = seg_on_gt_grid(OUT / "consensus10f.zarr/segmentation/s0")
    pred, _ = fastremap.renumber(pred, in_place=False)
    pred = pred.astype(np.int64)
    n = int(pred.max()) + 1
    compact, _ = fastremap.renumber(gt, in_place=False)
    g = skeletonise(compact.astype(np.uint32), 16, OUT / "skeletons/gt_skeletons.npz")
    v = g["vertices"]
    node_pred, node_gt = pred[v[:, 0], v[:, 1], v[:, 2]], g["labels"].astype(np.int64)
    ok = node_pred > 0
    pairs, cnt = np.unique(np.stack([node_pred[ok], node_gt[ok]]), axis=1, return_counts=True)
    keep = cnt >= MIN_NODES
    partners = np.bincount(pairs[0][keep], minlength=n)
    objs = np.flatnonzero(partners > 0)
    merged = partners[objs] >= 2
    size = np.bincount(pred.ravel(), minlength=n)[objs].astype(float)

    sks = kimimaro.skeletonize(np.ascontiguousarray(pred.astype(np.uint32)), teasar_params=TEASAR,
                               anisotropy=tuple(float(x) for x in NATIVE_VOXEL_NM), dust_threshold=0,
                               fix_branching=True, progress=False, parallel=8)
    boxes = ndi.find_objects(pred)
    feats = []
    for o in objs:
        f = features(sks[o]) if o in sks else {"x_pairs": 0, "x_per_um": 0, "deg4": 0, "jump_max": 0, "jumps_3x": 0,
                                                "length_um": 0}
        f["loops"] = loops(pred[boxes[o - 1]] == o)
        feats.append(f)
    keys = ["x_pairs", "x_per_um", "deg4", "loops", "jump_max", "jumps_3x"]
    F = {k: np.array([f[k] for f in feats], float) for k in keys}
    big = size >= np.median(size)
    res = {"protocol": __doc__.split("Outputs")[0].strip(), "objects": int(len(objs)), "merged": int(merged.sum()),
           "larger_half": {"objects": int(big.sum()), "merged": int(merged[big].sum())}, "auroc": {}}
    for name, sc in [("object size (baseline)", size)] + [(k, F[k]) for k in keys]:
        res["auroc"][name] = {"all": auroc(sc, merged), "larger_half": auroc(sc[big], merged[big]),
                              "size_matched": auroc_size_matched(sc, merged, size)}
    lens = np.array([l / 1000 for o in objs if o in sks for _, l in branches(sks[o])[0]])
    res["calibre_power"] = {"branches": int(len(lens)), "median_branch_um": float(np.median(lens)),
                            "share_branches_ge_2um": float(np.mean(lens >= MIN_BRANCH_UM)),
                            "note": "the GT box is ~4.8 um wide, so few junctions have two branches >= 2 um: the "
                                    "calibre-jump prior cannot be judged on it"}
    np.savez(OUT / "qc/structural_priors_objects.npz", objects=objs, merged=merged, size=size, **F)
    res["means"] = {k: {"merged": float(F[k][merged].mean()), "not_merged": float(F[k][~merged].mean())} for k in keys}
    (OUT / "qc").mkdir(parents=True, exist_ok=True)
    (OUT / "qc/structural_priors.json").write_text(json.dumps(res, indent=1))
    print(f"{res['objects']} objects, {res['merged']} merged; larger half {res['larger_half']}")
    print(f"{'flag':24s} | AUROC all | larger half | size-matched | mean merged / not")
    for name, a in res["auroc"].items():
        m = res["means"].get(name)
        mt = f"{m['merged']:.2f} / {m['not_merged']:.2f}" if m else "-"
        print(f"{name:24s} | {a['all']:9.2f} | {a['larger_half']:11.2f} | {a['size_matched']:12.2f} | {mt}")
    print("calibre power:", json.dumps(res["calibre_power"]))
    print("wrote", rel(OUT / "qc/structural_priors.json"))


if __name__ == "__main__":
    main()
