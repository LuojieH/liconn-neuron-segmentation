"""Does the model's affinity error depend on where a voxel sits in its inference tile, and does that reach the
segmentation?

Inference keeps the central 128^3 of each 256^3 window (64 voxels of context on every side). The affinity at voxel p
is the pair (p, p + e), e = +1 or +10 along z, y or x, so near a tile's upper face p + e lies in the next tile's core.
If the model behaved differently near tile faces, and in particular differently near the upper and the lower face, or
near z and y / x faces, the error would follow the tile grid. The default tiles sit on a 128^3 grid at the volume
origin, which is also the first post-processing layout's grid.

Test: the volume is predicted a second time with the tile grid shifted by (32, 64, 64) voxels (z can only move 32:
the run must start above the GT box). The same voxel pair is then near a tile face in one run and well inside a tile
in the other, so a paired difference isolates the tile position from the tissue.

  errors    model error against the GT affinities (8 nm GT; pair target 1 = same non-zero label, 0 = two different
            labels; pairs touching background are left out) for both runs, per channel (offset axis x {1, 10}),
            in bands of 10 voxels at the lower and at the upper face of each axis of each run's tile grid, and in the
            tile middle. Error = binary cross-entropy of the decoded probability sigmoid(logit) and the rate of wrong
            side of 0.5, on a random 25 % of the pairs. Paired difference default - shifted; 95 % intervals by
            bootstrap over default tiles.
  assemble  a full-size affinity array: the shifted run where it exists (z >= 32, y and x >= 64; all outside the GT
            box margin), the default elsewhere, with the default's metadata, so the default pipeline runs on it as is.
  segment   the default pipeline (two-layout consensus, liconn_seg/postprocess/consensus.py) on the shifted-tiling affinities;
            then its scores (score_designs / skeleton_scores rows "tiling_shift") and, on the GT box, where the two
            segmentations disagree relative to each run's tile faces.

Outputs under outputs/tiling_test/ (shift.zarr = the shifted run, from pipeline/02_predict.py --fast --roi).
Usage (env liconn-seg): python studies/inference/tiling_test.py errors|assemble|segment|compare
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import zarr

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from liconn_seg.common import OFFSETS_ZYX  # noqa: E402

T = ROOT / "outputs/tiling_test"
DEFAULT = ROOT / "outputs/liconn10f.zarr/affs/s0"
SHIFTED = T / "shift.zarr/affs/s0"
FULL = T / "affs_full.zarr/affs/s0"
SHIFT = np.array([32, 64, 64])  # voxels (8 nm)
TILE, BAND = 128, 10
GT_OFF = np.array([54, 364, 364])  # gt_8nm offset in voxels (432, 2912, 2912 nm)


def decode(a: np.ndarray) -> np.ndarray:
    """Stored uint8 = round(255 * sigmoid(0.2 * logit)) -> sigmoid(logit)."""
    s = np.clip(a.astype(np.float32) / 255.0, 1e-4, 1 - 1e-4)
    return 1.0 / (1.0 + np.exp(-5.0 * np.log(s / (1 - s))))


def load_region(path: Path, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    arr = zarr.open_array(str(path), mode="r")
    off = np.array(arr.attrs.get("offset", [0, 0, 0])) // 8
    sl = tuple(slice(int(a - o), int(b - o)) for a, b, o in zip(lo, hi, off))
    return np.asarray(arr[(slice(None),) + sl])


def errors():
    gt = np.asarray(zarr.open_array(str(ROOT / "outputs/liconn10f.zarr/gt_8nm/s0"), mode="r")).astype(np.int64)
    lo, hi = GT_OFF, GT_OFF + np.array(gt.shape)
    A, B = load_region(DEFAULT, lo, hi), load_region(SHIFTED, lo, hi)
    coords = [np.arange(a, b) for a, b in zip(lo, hi)]
    rng = np.random.default_rng(0)
    out = {"protocol": __doc__.split("Outputs")[0].strip(), "shift": SHIFT.tolist(), "band": BAND, "channels": {}}
    rows = []
    for c, off in enumerate(OFFSETS_ZYX):
        ax = int(np.argmax(off))
        d = int(max(off))
        name = "zyx"[ax] + str(d)
        sl0 = [slice(None)] * 3
        sl1 = [slice(None)] * 3
        sl0[ax], sl1[ax] = slice(0, -d), slice(d, None)
        g0, g1 = gt[tuple(sl0)], gt[tuple(sl1)]
        valid = (g0 > 0) & (g1 > 0) & (rng.random(g0.shape, dtype=np.float32) < 0.25)  # 25 % random sample
        target = (g0 == g1)[valid].astype(np.float32)
        pa, pb = decode(A[c][tuple(sl0)])[valid], decode(B[c][tuple(sl0)])[valid]
        bce = lambda p: -(target * np.log(np.clip(p, 1e-6, 1)) + (1 - target) * np.log(np.clip(1 - p, 1e-6, 1)))
        ea, eb = bce(pa), bce(pb)
        wa, wb = ((pa > 0.5) != (target > 0.5)).astype(np.float32), ((pb > 0.5) != (target > 0.5)).astype(np.float32)
        idx = np.argwhere(valid)
        pos = idx + lo  # absolute 8 nm coordinates of p
        ra, rb = np.mod(pos, TILE), np.mod(pos - SHIFT, TILE)
        tile_id = (pos // TILE) @ np.array([1 << 20, 1 << 10, 1])
        utile, tinv = np.unique(tile_id, return_inverse=True)
        res = {"pairs": int(valid.sum()), "same_object_share": float(target.mean()),
               "bce_default": float(ea.mean()), "bce_shifted": float(eb.mean()),
               "wrong_default": float(wa.mean()), "wrong_shifted": float(wb.mean())}

        def band_stats(mask):
            if mask.sum() == 0:
                return None
            diff = (ea - eb)[mask]
            wdiff = (wa - wb)[mask]
            # bootstrap over default tiles
            t = tinv[mask]
            n_t = len(utile)
            sums = np.bincount(t, diff, minlength=n_t)
            cnts = np.bincount(t, minlength=n_t)
            boots = []
            for _ in range(500):
                pick = rng.integers(0, n_t, n_t)
                k = np.bincount(pick, minlength=n_t)
                boots.append((k * sums).sum() / max((k * cnts).sum(), 1))
            return {"n": int(mask.sum()), "bce_default": float(ea[mask].mean()), "bce_shifted": float(eb[mask].mean()),
                    "bce_diff": float(diff.mean()), "bce_diff_ci95": [float(np.percentile(boots, 2.5)),
                                                                     float(np.percentile(boots, 97.5))],
                    "wrong_default": float(wa[mask].mean()), "wrong_shifted": float(wb[mask].mean()),
                    "wrong_diff": float(wdiff.mean())}

        for f, fname in enumerate("zyx"):
            res[f"default_tile_{fname}_lower"] = band_stats(ra[:, f] < BAND)
            res[f"default_tile_{fname}_upper"] = band_stats(ra[:, f] >= TILE - BAND)
            res[f"shifted_tile_{fname}_lower"] = band_stats(rb[:, f] < BAND)
            res[f"shifted_tile_{fname}_upper"] = band_stats(rb[:, f] >= TILE - BAND)
        mid = np.all((ra >= 20) & (ra < TILE - 20) & (rb >= 20) & (rb < TILE - 20), axis=1)
        res["both_mid_tile"] = band_stats(mid)
        out["channels"][name] = res
        for f, fname in enumerate("zyx"):
            for side in ("lower", "upper"):
                s = res[f"default_tile_{fname}_{side}"]
                rows.append((name, fname, side, s))
        print(f"{name}: pairs {res['pairs']:,}, BCE default {res['bce_default']:.4f} shifted {res['bce_shifted']:.4f}, "
              f"wrong {100 * res['wrong_default']:.2f}% / {100 * res['wrong_shifted']:.2f}%", flush=True)
        for f, fname in enumerate("zyx"):
            s1, s2 = res[f"default_tile_{fname}_lower"], res[f"default_tile_{fname}_upper"]
            print(f"   default tile {fname} faces: lower ΔBCE {s1['bce_diff']:+.4f} {np.round(s1['bce_diff_ci95'], 4)} "
                  f"Δwrong {100 * s1['wrong_diff']:+.2f}pt | upper ΔBCE {s2['bce_diff']:+.4f} "
                  f"{np.round(s2['bce_diff_ci95'], 4)} Δwrong {100 * s2['wrong_diff']:+.2f}pt", flush=True)
    (T / "errors.json").write_text(json.dumps(out, indent=1))


def assemble():
    src = zarr.open_array(str(DEFAULT), mode="r")
    sh = zarr.open_array(str(SHIFTED), mode="r")
    dst = zarr.create_array(str(FULL), shape=src.shape, chunks=src.chunks, dtype=src.dtype, overwrite=True)
    dst.attrs.update(dict(src.attrs))
    dst.attrs["tiling_shift_voxels"] = SHIFT.tolist()
    Z = src.shape[1]
    for z0 in range(0, Z, 64):
        z1 = min(z0 + 64, Z)
        block = np.asarray(src[:, z0:z1])
        a, b = max(z0, SHIFT[0]), z1
        if b > a:
            block[:, a - z0:b - z0, SHIFT[1]:, SHIFT[2]:] = np.asarray(sh[:, a - SHIFT[0]:b - SHIFT[0]])
        dst[:, z0:z1] = block
    g = zarr.open_group(str(FULL.parent), mode="a")
    g.attrs.update(dict(zarr.open_group(str(DEFAULT.parent), mode="r").attrs))
    print("assembled", FULL)


def segment():
    from liconn_seg.postprocess.consensus import run_consensus
    p, meta = run_consensus(FULL, T / "consensus_shift.zarr", workers=24)
    print("seconds", meta["seconds"])


def compare():
    """Where do the default and the shifted-tiling segmentations disagree, relative to each run's tile faces?"""
    sys.path.insert(0, str(ROOT / "studies/shared"))
    from crop_segs import load
    from liconn_seg.common import GT_BOX_NATIVE, NATIVE_VOXEL_NM
    import metrics as M
    a = np.asarray(load("d3_consensus")).astype(np.int64)
    b = np.asarray(load("tiling_shift")).astype(np.int64)
    t = M.contingency(a.ravel(), b.ravel(), ignore_id=None)
    v = M.voi_from_table(t)
    # a voxel "disagrees" if it is outside the best-matching partner of its object, in either direction
    key = a.ravel() * (b.max() + 1) + b.ravel()
    k, inv, cnt = np.unique(key, return_inverse=True, return_counts=True)
    ka, kb = k // (b.max() + 1), k % (b.max() + 1)

    def best(x, y):
        o = np.lexsort((-cnt, x))
        first = np.r_[True, x[o][1:] != x[o][:-1]]
        bestk = np.zeros(len(k), bool)
        bestk[o[first]] = True
        return bestk
    dis = ~(best(ka, kb)[inv] & best(kb, ka)[inv])
    dis &= (a.ravel() > 0) | (b.ravel() > 0)
    zyx = np.indices(a.shape).reshape(3, -1).T
    pos = (zyx + GT_BOX_NATIVE[:, 0] + 0.5) * NATIVE_VOXEL_NM / 8.0
    ra, rb = np.mod(pos, TILE), np.mod(pos - SHIFT, TILE)
    res = {"voi_between": v, "disagree_frac": float(dis.mean())}
    for f, fname in enumerate("zyx"):
        na = (ra[:, f] < BAND) | (ra[:, f] >= TILE - BAND)
        nb = (rb[:, f] < BAND) | (rb[:, f] >= TILE - BAND)
        res[fname] = {"near_default_face_share_of_disagreement": float(na[dis].mean()),
                      "near_shifted_face_share_of_disagreement": float(nb[dis].mean()),
                      "near_face_share_of_voxels": float(na.mean())}
    (T / "compare.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["errors", "assemble", "segment", "compare"])
    {"errors": errors, "assemble": assemble, "segment": segment, "compare": compare}[ap.parse_args().cmd]()
