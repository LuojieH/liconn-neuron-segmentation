"""Size-rule test: merge small segments into their strongest neighbour instead of deleting them.

The default (liconn_seg/postprocess/consensus.py) deletes segments < 20,000 voxels (8 nm) twice: in each block layout (Volara
delete rule, the model card / mia-evals rule) and inside FFN's split consensus (intersection pieces < 20k -> 0).
Deleted voxels become background, which voxel metrics count as one large object and skeleton metrics as splits.
This script rebuilds the default from its own saved intermediates (outputs/consensus10f_work: fragments, fragment
sizes, edge tables, graph-MWS LUT of both layouts) with a merge rule instead, two ways:

  merge_layouts  in each layout, segments < 20k are absorbed, smallest first, into the neighbour with the highest
                 mean short-range affinity over their contact (the graph MWS's own attraction score, from the
                 saved edge tables; a merged segment's contacts are summed, so the mean stays a contact mean).
                 A small segment with no neighbour is still deleted. Then the same FFN split consensus, min 20k
                 (small intersection pieces still deleted).
  merge_all      the same merged layouts; FFN split with no size cut, then intersection pieces < 20k are merged
                 the same way, with contact affinities measured on the voxel grid (short-range channels, value at
                 p = pair (p, p + e)). Only isolated small pieces are deleted.

  delete         control: the default's own per-layout segmentations (delete rule) through the same consensus code
                 on the same crop; it must reproduce the default's scores.

Segment sizes for the layout rules come from the whole-volume graphs (fragment sizes in the graph db), so the
layout decisions are the whole-volume ones. The voxel steps (relabel, FFN split, contact affinities) run on the GT
box + 64 voxels of margin (~1/4 of the volume) to stay small next to other jobs; pieces crossing the crop edge are
counted only inside it, which the delete control measures.
Nothing is set on the GT: the 20k size, the affinity score and the smallest-first order are the default's.
Outputs: outputs/consensus10f_merge.zarr/{delete,merge_layouts,merge_all,layout0_merge}/s0 (crops with offset) and
         outputs/consensus10f_merge_work/meta.json.
Usage (env liconn-seg): python studies/postprocessing/size_rule_merge.py
"""
from __future__ import annotations

import json
import sqlite3
import sys
import time
from pathlib import Path

import fastremap
import numpy as np
import zarr

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from liconn_seg.common import rel  # noqa: E402
from liconn_seg.postprocess.fragments import load_tables  # noqa: E402

WORK = ROOT / "outputs/consensus10f_work"
AFFS = ROOT / "outputs/liconn10f.zarr/affs/s0"
OUT = ROOT / "outputs/consensus10f_merge.zarr"
MWORK = ROOT / "outputs/consensus10f_merge_work"
MIN_SIZE = 20000
SHIFT = 64
SLAB = 32
# GT box on the 8 nm grid: offset (54, 364, 364) voxels, shape (605, 602, 602); + margin, clipped to the volume
MARGIN = 64
LO = np.maximum(np.array([54, 364, 364]) - MARGIN, 0)
HI = np.minimum(np.array([54 + 605, 364 + 602, 364 + 602]) + MARGIN, [865, 1330, 1330])


def region(arr, shift: int = 0) -> np.ndarray:
    return np.asarray(arr[shift + LO[0]:shift + HI[0], shift + LO[1]:shift + HI[1], shift + LO[2]:shift + HI[2]])


def ffn_split(a: np.ndarray, b: np.ndarray, min_size: int) -> np.ndarray:
    for d in ("third_party/connectomics", "third_party/ffn"):
        if str(ROOT / d) not in sys.path:
            sys.path.insert(0, str(ROOT / d))
    from ffn.inference import segmentation as ffn_seg
    a = np.array(a, dtype=np.uint64, copy=True)  # FFN modifies its first input in place
    ffn_seg.split_segmentation_by_intersection(a, np.ascontiguousarray(b, dtype=np.uint64), min_size)
    return a


def merge_small(size: np.ndarray, eu, ev, esum, en, min_size: int) -> tuple[np.ndarray, dict]:
    """size[i] = voxels of segment i (index 0 unused); edges (eu < ev, unique) with contact affinity sum / count.
    Returns label map old -> new (0 = deleted) and counts."""
    n = len(size)
    adj: list[dict] = [dict() for _ in range(n)]
    for u, v, s, c in zip(eu.tolist(), ev.tolist(), esum.tolist(), en.tolist()):
        adj[u][v] = [s, c]
        adj[v][u] = [s, c]
    size = size.astype(np.int64).copy()
    parent = np.arange(n)
    merged = isolated = 0
    for s in np.argsort(size, kind="stable").tolist():
        if s == 0 or parent[s] != s or size[s] >= min_size:
            continue
        if not adj[s]:
            isolated += 1
            continue
        t = max(adj[s], key=lambda k: adj[s][k][0] / adj[s][k][1])
        parent[s] = t
        size[t] += size[s]
        merged += 1
        for k, (ss, cc) in adj[s].items():  # move s's contacts to t (sums add up)
            del adj[k][s]
            if k != t:
                cur = adj[t].get(k, [0.0, 0])
                adj[t][k] = adj[k][t] = [cur[0] + ss, cur[1] + cc]
        adj[s] = {}
    # resolve roots (parents always point to roots at merge time, but roots can merge later)
    root = parent.copy()
    while True:
        nxt = root[root]
        if (nxt == root).all():
            break
        root = nxt
    keep = size[root] >= min_size
    out = np.where(keep, root, 0)
    out[0] = 0
    return out, {"segments": int(n - 1), "merged": merged, "isolated_small_deleted": isolated,
                 "final_segments": int(len(np.unique(out[out > 0])))}


def layout_lut(name: str) -> tuple[np.ndarray, np.ndarray, dict]:
    """Fragment id -> merged label for one layout (sorted fragment ids, labels)."""
    con = sqlite3.connect(str(WORK / f"{name}_graph.db"))
    nodes = np.array(con.execute("select id, size from nodes").fetchall(), dtype=np.int64)
    con.close()
    lut = np.load(WORK / f"{name}_lut_mws.npz")["fragment_segment_lut"]
    o = np.argsort(nodes[:, 0])
    frag, fsize = nodes[o, 0], nodes[o, 1]
    seg_of = frag.copy()  # fragments without an MWS entry are their own segment
    i = np.searchsorted(frag, lut[0])
    assert (frag[i] == lut[0]).all()
    seg_of[i] = lut[1]
    useg, cseg = np.unique(seg_of, return_inverse=True)
    cseg = cseg + 1  # compact segment ids 1..S
    size = np.zeros(len(useg) + 1, np.int64)
    np.add.at(size, cseg, fsize)
    t = load_tables(WORK / f"{name}_edge_tables")
    m = t["s_n"] > 0
    iu, iv = np.searchsorted(frag, t["u"][m]), np.searchsorted(frag, t["v"][m])
    ok = (iu < len(frag)) & (iv < len(frag))
    ok[ok] &= (frag[iu[ok]] == t["u"][m][ok]) & (frag[iv[ok]] == t["v"][m][ok])
    su, sv = cseg[iu[ok]], cseg[iv[ok]]
    es, en = t["s_sum"][m][ok], t["s_n"][m][ok]
    d = su != sv
    a, b = np.minimum(su[d], sv[d]), np.maximum(su[d], sv[d])
    key = a.astype(np.int64) * (len(size) + 1) + b
    uk, inv = np.unique(key, return_inverse=True)
    esum, ecnt = np.bincount(inv, es[d]), np.bincount(inv, en[d])
    new, info = merge_small(size, uk // (len(size) + 1), uk % (len(size) + 1), esum, ecnt, MIN_SIZE)
    info["voxels_deleted"] = int(size[new == 0][1:].sum())
    return frag, new[cseg], info


def relabel_layout(name: str, frag: np.ndarray, lab: np.ndarray, shift: int) -> tuple[np.ndarray, int]:
    f = region(zarr.open_array(str(WORK / f"{name}.zarr/fragments/s0"), mode="r"), shift)
    i = np.searchsorted(frag, f)
    i[i >= len(frag)] = 0
    hit = frag[i] == f
    missing = int(((~hit) & (f > 0)).sum())
    return np.where(hit, lab[i], 0).astype(np.uint64), missing


def contact_edges(seg: np.ndarray) -> tuple:
    """Unique (u < v) label pairs touching along the short-range offsets, with affinity sum (0..1) and count."""
    A = zarr.open_array(str(AFFS), mode="r")
    Z = seg.shape[0]
    ys, xs = slice(LO[1], HI[1]), slice(LO[2], HI[2])
    n = int(seg.max()) + 1
    keys, sums, cnts = [], [], []
    for z0 in range(0, Z, SLAB):
        z1 = min(z0 + SLAB, Z)
        aff = A[0:3, LO[0] + z0:LO[0] + z1, ys, xs].astype(np.float32) / 255.0
        lab = seg[z0:min(z1 + 1, Z)]
        for c, (dz, dy, dx) in enumerate([(0, 0, 1), (0, 1, 0), (1, 0, 0)]):
            nz = z1 - z0 if z1 + dz <= Z else z1 - z0 - dz
            a = lab[:nz, :lab.shape[1] - dy, :lab.shape[2] - dx]
            b = lab[dz:nz + dz, dy:, dx:]
            w = aff[c, :nz, :lab.shape[1] - dy, :lab.shape[2] - dx]
            m = (a != b) & (a > 0) & (b > 0)
            u, v = a[m].astype(np.int64), b[m].astype(np.int64)
            k = np.minimum(u, v) * n + np.maximum(u, v)
            uk, inv = np.unique(k, return_inverse=True)
            keys.append(uk)
            sums.append(np.bincount(inv, w[m]))
            cnts.append(np.bincount(inv))
    k = np.concatenate(keys)
    uk, inv = np.unique(k, return_inverse=True)
    return uk // n, uk % n, np.bincount(inv, np.concatenate(sums)), np.bincount(inv, np.concatenate(cnts))


def write(arr: np.ndarray, path: str, meta: dict) -> None:
    g = zarr.open_group(str(OUT), mode="a")
    s0 = g.create_array(name=f"{path}/s0", shape=arr.shape, chunks=(128, 128, 128), dtype=np.uint64, overwrite=True)
    s0[:] = arr
    s0.attrs.update({"offset": (LO * 8).tolist(), "voxel_size": [8, 8, 8], "axis_names": ["z", "y", "x"],
                     "units": ["nm"] * 3, **meta})


def main():
    MWORK.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    meta = {"min_size": MIN_SIZE, "shift": SHIFT, "source": rel(WORK), "crop_lo": LO.tolist(), "crop_hi": HI.tolist()}
    # control: the default's own layouts (delete rule), same crop, same consensus code
    a = region(zarr.open_array(str(WORK / "grid0.zarr/segmentation/s0"), mode="r"))
    b = region(zarr.open_array(str(WORK / f"grid{SHIFT}.zarr/segmentation/s0"), mode="r"), SHIFT)
    seg = ffn_split(a, b, MIN_SIZE)
    meta["delete_labelled_frac"] = float((seg > 0).mean())
    write(seg, "delete", {"rule": "default: delete < 20k in each layout; FFN split consensus min 20k"})
    del a, b, seg
    lay = {}
    for name, shift in (("grid0", 0), (f"grid{SHIFT}", SHIFT)):
        frag, lab, info = layout_lut(name)
        lay[name], info["crop_voxels_not_in_graph"] = relabel_layout(name, frag, lab, shift)
        meta[name] = info
        print(name, info, f"{time.perf_counter() - t0:.0f} s", flush=True)
    write(lay["grid0"], "layout0_merge", {"rule": "one layout (grid at the origin), merge < 20k"})
    meta["layout0_merge_labelled_frac"] = float((lay["grid0"] > 0).mean())
    seg = ffn_split(lay["grid0"], lay[f"grid{SHIFT}"], MIN_SIZE)
    meta["merge_layouts_labelled_frac"] = float((seg > 0).mean())
    write(seg, "merge_layouts", {"rule": "merge < 20k in each layout; FFN split consensus min 20k"})
    del seg
    print("merge_layouts done", f"{time.perf_counter() - t0:.0f} s", flush=True)
    seg = ffn_split(lay["grid0"], lay[f"grid{SHIFT}"], 0)
    del lay
    seg, _ = fastremap.renumber(seg, in_place=True)
    size = np.bincount(seg.ravel())
    eu, ev, es, en = contact_edges(seg)
    new, info = merge_small(size, eu, ev, es, en, MIN_SIZE)
    info["voxels_deleted"] = int(size[new == 0][1:].sum())
    meta["consensus_merge"] = info
    seg = new.astype(np.uint64)[seg]
    meta["merge_all_labelled_frac"] = float((seg > 0).mean())
    write(seg, "merge_all", {"rule": "merge < 20k in each layout; FFN split, no cut; merge pieces < 20k"})
    meta["seconds"] = time.perf_counter() - t0
    (MWORK / "meta.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps(meta, indent=1), flush=True)


if __name__ == "__main__":
    main()
