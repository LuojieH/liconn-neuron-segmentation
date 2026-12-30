"""Consensus variants that resolve disagreements by the layout whose block centre is closer.

The default consensus (FFN split_segmentation_by_intersection) makes every (layout-A label, layout-B label) overlap
its own piece, so any disagreement between the two layouts becomes a cut, and pieces < 20k voxels are deleted.
Layout B's grid is shifted by half a block (64 voxels), so a voxel near an A face is mid-block in B and vice versa.
A cut by A is the same event as a merge by B, so a rule can only choose whom to follow where they disagree:

  control       no joins: every piece its own object, pieces < 20k deleted (the default, rebuilt on this crop).
  centre_all    two touching pieces that share one layout's label are joined if, over their contact, that layout is
                the more central one (its nearest block face, over the three axes, is farther than the other
                layout's) for the majority of the contact. Then the 20k rule.
  centre_small  large pieces as in the control; a piece < 20k voxels joins the touching piece that the more central
                layout puts it with (most contact in that layout's central zone), instead of being deleted.
                Then the 20k rule.

Inputs: the default's own layouts (outputs/consensus10f_work/grid0 and grid64 segmentations, delete < 20k applied).
The voxel steps run on the GT box + 64 voxels; object sizes for the 20k rule are counted on that crop (the size-rule
test showed the crop control reproduces the default's partition). Pieces where one layout is 0 follow FFN: (a, 0) is
a piece (and can be joined), (0, b) is background.
Outputs: outputs/centre_consensus.zarr/{control,all,small}/s0; rows centre_control, centre_all, centre_small.
Usage (env liconn-seg): python studies/postprocessing/centre_consensus.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import zarr
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

ROOT = Path(__file__).resolve().parents[2]
WORK = ROOT / "outputs/consensus10f_work"
OUT = ROOT / "outputs/centre_consensus.zarr"
MIN_SIZE, SHIFT, BLOCK, MARGIN = 20000, 64, 128, 64
LO = np.maximum(np.array([54, 364, 364]) - MARGIN, 0)
HI = np.minimum(np.array([54 + 605, 364 + 602, 364 + 602]) + MARGIN, [865, 1330, 1330])


def region(path: Path, shift: int = 0) -> np.ndarray:
    a = zarr.open_array(str(path), mode="r")
    return np.asarray(a[shift + LO[0]:shift + HI[0], shift + LO[1]:shift + HI[1], shift + LO[2]:shift + HI[2]])


def face_dist(offset: int) -> np.ndarray:
    """Per voxel of the crop: distance (voxels) to the nearest face of a 128^3 grid at `offset`, over all axes."""
    d = []
    for ax in range(3):
        c = (np.arange(LO[ax], HI[ax]) - offset) % BLOCK
        d.append(np.minimum(c, BLOCK - c).astype(np.float32))
    return np.minimum(np.minimum(d[0][:, None, None], d[1][None, :, None]), d[2][None, None, :])


def write(arr: np.ndarray, name: str, meta: dict) -> None:
    g = zarr.open_group(str(OUT), mode="a")
    s0 = g.create_array(name=f"{name}/s0", shape=arr.shape, chunks=(128, 128, 128), dtype=np.uint64, overwrite=True)
    s0[:] = arr
    s0.attrs.update({"offset": (LO * 8).tolist(), "voxel_size": [8, 8, 8], "axis_names": ["z", "y", "x"],
                     "units": ["nm"] * 3, **meta})


def size_rule(lab: np.ndarray) -> np.ndarray:
    _, inv, cnt = np.unique(lab, return_inverse=True, return_counts=True)
    keep = cnt >= MIN_SIZE
    out = np.where(keep[inv.reshape(lab.shape)], lab, 0)  # numpy 2 may return inv flat or shaped
    out[lab == 0] = 0
    return out


def main():
    def compact(x: np.ndarray) -> np.ndarray:
        """Labels -> 0..n (0 stays background); raw ids reach 5e9, so a * nb + b would overflow int64."""
        u, inv = np.unique(x, return_inverse=True)
        inv = inv.reshape(x.shape).astype(np.int64)
        return inv if u[0] == 0 else inv + 1

    a = compact(region(WORK / "grid0.zarr/segmentation/s0"))
    b = compact(region(WORK / f"grid{SHIFT}.zarr/segmentation/s0", SHIFT))
    # pieces: (a, b) overlaps with a > 0 (FFN: (a, 0) is a piece, (0, b) is background)
    nb = int(b.max()) + 1
    key = np.where(a > 0, a * nb + b, -1)
    uk, inv = np.unique(key, return_inverse=True)
    inv = inv.reshape(a.shape)
    has_neg = uk[0] == -1
    piece = inv + (0 if has_neg else 1)  # 0 = background
    if has_neg:
        uk = uk[1:]
    n = len(uk) + 1
    pa = np.concatenate([[0], uk // nb])  # layout-A label of each piece
    pb = np.concatenate([[0], uk % nb])  # layout-B label
    size = np.bincount(piece.ravel(), minlength=n)
    del key, inv
    central_a = face_dist(0) > face_dist(SHIFT)  # A is the more central layout at this voxel
    # contact table: (piece p < q) -> contacts in A-central zone, in B-central zone
    keys, ca, cb = [], [], []
    for ax in range(3):
        for z0 in range(0, a.shape[0], 64):
            z1 = min(z0 + 64 + (1 if ax == 0 else 0), a.shape[0])
            blk, zc = piece[z0:z1], central_a[z0:z1]
            lo, hi = [slice(None)] * 3, [slice(None)] * 3
            lo[ax], hi[ax] = slice(0, -1), slice(1, None)
            p, q, zz = blk[tuple(lo)], blk[tuple(hi)], zc[tuple(lo)]
            if ax == 0 and z1 < a.shape[0]:
                pass  # the extra row is only the upper partner of the last pair
            m = (p != q) & (p > 0) & (q > 0)
            pp, qq, cz = np.minimum(p[m], q[m]), np.maximum(p[m], q[m]), zz[m]
            k = pp.astype(np.int64) * n + qq
            u, iv = np.unique(k, return_inverse=True)
            keys.append(u)
            ca.append(np.bincount(iv, cz.astype(np.float64)))
            cb.append(np.bincount(iv, (~cz).astype(np.float64)))
    k = np.concatenate(keys)
    u, iv = np.unique(k, return_inverse=True)
    CA, CB = np.bincount(iv, np.concatenate(ca)), np.bincount(iv, np.concatenate(cb))
    P, Q = u // n, u % n
    same_a = (pa[P] == pa[Q]) & (pa[P] > 0)  # B made the cut (or B is 0 on one side)
    same_b = (pb[P] == pb[Q]) & (pb[P] > 0)  # A made the cut
    meta = {"pieces": int(n - 1), "touching_piece_pairs": int(len(u)), "crop_lo": LO.tolist(), "crop_hi": HI.tolist()}

    def relabel(join: np.ndarray, name: str, rule: str):
        g = coo_matrix((np.ones(join.sum()), (P[join], Q[join])), shape=(n, n))
        _, comp = connected_components(g, directed=False)
        comp = comp + 1
        comp[0] = 0
        lab = size_rule(comp[piece])
        write(lab.astype(np.uint64), name, {"rule": rule})
        meta[name] = {"joins": int(join.sum()), "labelled_frac": float((lab > 0).mean())}
        print(name, meta[name], flush=True)

    relabel(np.zeros(len(u), bool), "control", "default consensus rebuilt on the crop: no joins, delete < 20k")
    # centre_all: follow the layout that says "same" where it is the more central one
    join_all = (same_a & (CA > CB)) | (same_b & (CB > CA))
    relabel(join_all, "all", "join pieces where the layout saying 'same' is more central over the contact")
    # centre_small: each small piece joins its best partner by the central layout's word
    score = np.where(same_a, CA, 0.0) + np.where(same_b, CB, 0.0)  # contacts where the 'same' layout is central
    small_p, small_q = size[P] < MIN_SIZE, size[Q] < MIN_SIZE
    join = np.zeros(len(u), bool)
    ip, iq = np.flatnonzero(small_p & (score > 0)), np.flatnonzero(small_q & (score > 0))
    pair_idx = np.concatenate([ip, iq])  # one entry per (small piece, touching partner)
    owner = np.concatenate([P[ip], Q[iq]])
    o = np.lexsort((-score[pair_idx], owner))  # best partner first for every small piece
    first = np.r_[True, owner[o][1:] != owner[o][:-1]] if len(o) else np.zeros(0, bool)
    join[pair_idx[o][first]] = True
    relabel(join, "small", "small pieces (< 20k) join the touching piece the more central layout puts them with")
    (ROOT / "outputs/centre_consensus_meta.json").write_text(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()
