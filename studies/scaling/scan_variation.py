"""Scan variation: how does quality change when a scan looks different, and do GT-free flags notice?
(RESULTS.md section 5, "Scaling", segmentation quality.)

A crop around the GT box is treated as its own small scan (native z 0-242, y and x 212-850, i.e. 8 nm 756 x 797 x
797, >= 96 voxels of real context around the GT box), perturbed on the native grid, and run through the unchanged
pipeline: per-scan percentile normalisation and Fourier resampling as in step 1, pipeline/02_predict.py --fast, the
default consensus (liconn_seg/postprocess/consensus.run_consensus, 32 workers), then scored on the GT box.
Conditions (all on the native raw):
  control     unperturbed crop (the reference: crop borders and block placement differ from the full volume)
  contrast    0.6 v + 120: a global intensity change, which the per-scan percentile normalisation should absorb
  gamma_0.6   lo + (hi - lo) ((v - lo) / (hi - lo))^0.6 above lo (control's percentile bounds): brighter mid-tones
  gamma_1.6   the same with exponent 1.6: darker mid-tones
  noise       + Gaussian noise, sigma = 10 % of control's normalisation range
  blur        Gaussian blur, sigma 1.5 native voxels (15 nm) in y and x
GT-free flags, computed without the GT: intensity drift (total-variation distance between the normalised 8 nm
intensity histograms of the scan and the control), uncertain affinities (fraction of short-range affinities in
0.3-0.7), the disagreement between the two block layouts (VOI between them) and the share of layout-1 voxels the
consensus leaves unlabelled. Scores: task metrics, filled VOI, ERL and merged pairs (cached GT skeletons from
pipeline/04_evaluate.py --skeletons).
Outputs: outputs/scaling/scan_variation.json; working data in outputs/scaling/scan/ (deleted by `clean`).
Usage (after the pipeline): python studies/scaling/scan_variation.py all [--gpus 0 1 2 3] [--parallel-segment 2]
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import zarr

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from liconn_seg.common import rel  # noqa: E402
OUT = ROOT / "outputs/scaling"
S = OUT / "scan"
NATIVE = ROOT / "outputs/liconn10f.zarr/native/raw/s0"
CROP = (slice(0, 242), slice(212, 850), slice(212, 850))  # native voxels (25 x 10 x 10 nm)
ORIGIN_NM = [0, 2120, 2120]  # 8 nm voxel (0, 265, 265): native and 8 nm grids share this corner
CONDITIONS = ["control", "contrast", "gamma_0.6", "gamma_1.6", "noise", "blur"]


def perturb(v: np.ndarray, cond: str, lo: float, hi: float) -> np.ndarray:
    from scipy.ndimage import gaussian_filter

    rng = np.random.default_rng(0)
    if cond == "control":
        return v
    if cond == "contrast":
        return 0.6 * v + 120
    if cond.startswith("gamma"):
        g = float(cond.split("_")[1])
        u = np.clip((v - lo) / (hi - lo), 0, None)
        return np.where(v > lo, lo + (hi - lo) * u ** g, v)
    if cond == "noise":
        return v + rng.normal(0, 0.10 * (hi - lo), v.shape).astype(np.float32)
    if cond == "blur":
        return gaussian_filter(v, sigma=(0, 1.5, 1.5))
    raise ValueError(cond)


def prepare(conds):
    from liconn_seg.common import NATIVE_VOXEL_NM, TARGET_VOXEL_NM, write_ome_group
    from liconn_seg.preprocess import resample_fourier

    S.mkdir(parents=True, exist_ok=True)
    raw = zarr.open_array(str(NATIVE), mode="r")[CROP].astype(np.float32)
    lo0, hi0 = (float(x) for x in np.percentile(raw, (0.1, 99.9)))
    shape8 = np.floor(np.array(raw.shape) * NATIVE_VOXEL_NM / TARGET_VOXEL_NM).astype(int)
    for c in conds:
        t0 = time.time()
        v = np.clip(perturb(raw, c, lo0, hi0), 0, 65535).astype(np.float32)
        lo, hi = (float(x) for x in np.percentile(v, (0.1, 99.9)))  # per-scan normalisation, as step 1
        r8 = resample_fourier(v, NATIVE_VOXEL_NM, TARGET_VOXEL_NM, shape8, out_dtype=np.uint16)
        out = S / f"{c}.zarr"
        shutil.rmtree(out, ignore_errors=True)
        a = zarr.create_array(str(out / "raw_8nm/s0"), shape=r8.shape, chunks=(128, 128, 128), dtype=r8.dtype)
        a[:] = r8
        a.attrs.update({"voxel_size": [TARGET_VOXEL_NM] * 3, "offset": [0, 0, 0], "axis_names": ["z", "y", "x"],
                        "units": ["nm"] * 3, "norm_bounds": [lo, hi], "crop_origin_nm": ORIGIN_NM, "condition": c})
        write_ome_group(out / "raw_8nm", [TARGET_VOXEL_NM] * 3, [0, 0, 0],
                        extra={"condition": c, "crop_native": str(CROP), "norm_bounds": [lo, hi]})
        print(f"prepared {c}: bounds {lo:.0f}-{hi:.0f}, {r8.shape}, {time.time() - t0:.0f} s", flush=True)


def predict(conds, gpus):
    queue, running = list(conds), {}
    while queue or running:
        for g in gpus:
            if g not in running and queue:
                c = queue.pop(0)
                log = open(S / f"{c}_predict.log", "w")
                running[g] = (c, subprocess.Popen([sys.executable, "pipeline/02_predict.py", "--fast", "--container",
                                                   str(S / f"{c}.zarr")], cwd=ROOT, stdout=log, stderr=log,
                                                  env={**os.environ, "CUDA_VISIBLE_DEVICES": str(g)}))
        for g, (c, p) in list(running.items()):
            if p.poll() is not None:
                print(f"predicted {c} on GPU {g}: exit {p.returncode}", flush=True)
                if p.returncode:
                    raise SystemExit(f"prediction failed for {c}, see {rel(S / f'{c}_predict.log')}")
                del running[g]
        time.sleep(5)


SEGMENT = """
import sys; sys.path.insert(0, {root!r})
from pathlib import Path
import zarr
from liconn_seg.postprocess.consensus import run_consensus
seg, meta = run_consensus(Path({affs!r}), Path({out!r}), workers={w})
a = zarr.open_array(str(seg), mode="r+")
a.attrs["offset"] = {origin!r}  # the crop's position in the full volume, for scoring against the GT
print("seconds", meta["seconds"])
"""


def segment(conds, parallel, workers):
    queue, running = list(conds), []
    while queue or running:
        while queue and len(running) < parallel:
            c = queue.pop(0)
            code = SEGMENT.format(root=str(ROOT), affs=str(S / f"{c}.zarr/affs/s0"), out=str(S / f"{c}_seg.zarr"),
                                  w=workers, origin=ORIGIN_NM)
            log = open(S / f"{c}_segment.log", "w")
            running.append((c, subprocess.Popen([sys.executable, "-c", code], cwd=ROOT, stdout=log, stderr=log)))
        for c, p in list(running):
            if p.poll() is not None:
                print(f"segmented {c}: exit {p.returncode}", flush=True)
                if p.returncode:
                    raise SystemExit(f"segmentation failed for {c}, see {rel(S / f'{c}_segment.log')}")
                running.remove((c, p))
        time.sleep(5)


def score(conds):
    import fastremap

    import metrics as M
    from liconn_seg.evaluate import fill, load_gt, region_graph, score, score_graph, seg_on_gt_grid, skeletonise

    gt = load_gt()
    compact, _ = fastremap.renumber(gt, in_place=False)
    sk = skeletonise(compact.astype(np.uint32), 16, ROOT / "outputs/skeletons/gt_skeletons.npz")
    g, v = region_graph(sk, "full"), sk["vertices"]

    def hist(c):
        a = zarr.open_array(str(S / f"{c}.zarr/raw_8nm/s0"), mode="r")
        lo, hi = a.attrs["norm_bounds"]
        u = np.clip((a[::2, ::2, ::2].astype(np.float32) - lo) / (hi - lo), 0, 1)
        h = np.histogram(u, bins=100, range=(0, 1))[0].astype(np.float64)
        return h / h.sum()

    h0 = hist("control")
    I = (slice(64, -64, 2),) * 3  # interior of the crop, every 2nd voxel
    rows = {}
    for c in conds:
        seg = S / f"{c}_seg.zarr/segmentation/s0"
        pred = seg_on_gt_grid(seg)
        sc, fs = score(gt, pred), score(gt, fill(pred))
        k = score_graph(g, dict(enumerate(pred[v[:, 0], v[:, 1], v[:, 2]].astype(np.uint64).tolist())))
        affs = zarr.open_array(str(S / f"{c}.zarr/affs/s0"), mode="r")
        short = affs[0:3][(slice(None),) + I]
        work = S / f"{c}_seg_work"
        la = zarr.open_array(str(work / "grid0.zarr/segmentation/s0"), mode="r")[I].astype(np.int64)
        lb = zarr.open_array(str(work / "grid64.zarr/segmentation/s0"), mode="r")[64:, 64:, 64:][I].astype(np.int64)
        cons = zarr.open_array(str(seg), mode="r")[I]
        both = (la > 0) | (lb > 0)
        voi = M.voi_from_table(M.contingency(la[both], lb[both], ignore_id=None))
        rows[c] = {
            "scores": {"voi": sc["voi_total"], "voi_split": sc["voi_over"], "voi_merge": sc["voi_under"],
                       "arand": sc["arand"], "ari": sc["ari"], "pq": sc["pq"], "filled_voi": fs["voi_total"],
                       "erl_um": k["erl_um"], "merged_pairs": k["merge_pairs"]},
            "flags": {"intensity_drift_tv": float(0.5 * np.abs(hist(c) - h0).sum()),
                      "uncertain_affinity_fraction": float(((short > 76) & (short < 179)).mean()),
                      "mean_short_affinity": float(short.mean() / 255),
                      "layout_disagreement_voi": float(voi["voi_sum"]),
                      "consensus_unlabelled_share": float(((la > 0) & (cons == 0)).sum() / max((la > 0).sum(), 1))},
            "norm_bounds": zarr.open_array(str(S / f"{c}.zarr/raw_8nm/s0"), mode="r").attrs["norm_bounds"],
        }
        print(c, json.dumps(rows[c], default=float), flush=True)
    (OUT / "scan_variation.json").write_text(json.dumps({"protocol": __doc__.split("Outputs")[0].strip(),
                                                         "crop_native": str(CROP), "rows": rows}, indent=1, default=float))
    print(f"\n{'condition':10s} | VOI (split / merge) | ARAND |  PQ   | fVOI | ERL  | merged || drift | "
          f"uncertain | layout VOI | unlabelled")
    for c, r in rows.items():
        s, f = r["scores"], r["flags"]
        print(f"{c:10s} | {s['voi']:.3f} ({s['voi_split']:.2f} / {s['voi_merge']:.2f}) | {s['arand']:.3f} | "
              f"{s['pq']:.3f} | {s['filled_voi']:.3f} | {s['erl_um']:.2f} | {s['merged_pairs']:6d} || "
              f"{f['intensity_drift_tv']:.3f} | {f['uncertain_affinity_fraction']:9.3f} | "
              f"{f['layout_disagreement_voi']:10.3f} | {f['consensus_unlabelled_share']:.3f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["prepare", "predict", "segment", "score", "all", "clean"])
    ap.add_argument("--conditions", nargs="+", default=CONDITIONS)
    ap.add_argument("--gpus", type=int, nargs="+", default=[0, 1, 2, 3])
    ap.add_argument("--parallel-segment", type=int, default=2)
    ap.add_argument("--workers", type=int, default=32)
    a = ap.parse_args()
    if a.cmd in ("prepare", "all"):
        prepare(a.conditions)
    if a.cmd in ("predict", "all"):
        predict(a.conditions, a.gpus)
    if a.cmd in ("segment", "all"):
        segment(a.conditions, a.parallel_segment, a.workers)
    if a.cmd in ("score", "all"):
        score(a.conditions)
    if a.cmd == "clean":
        shutil.rmtree(S, ignore_errors=True)
