"""Step 1: fix the native geometry, then resample the raw volume (and the GT box, for viewing only) to the model's
8 nm isotropic grid.

The source declares 25 x 9.9993125 x 9.9993125 nm voxels, which funlib/Volara would truncate to 25 x 9 x 9. We round
once, here, to 25 x 10 x 10 (see liconn_seg/common.py) and write native copies with that integer voxel size, so
every later step and viewer reads the same geometry.

Writes into <out>.zarr:
  native/raw/s0  uint16, the source raw, unchanged values, voxel size 25 x 10 x 10 nm (funlib-readable)
  native/gt/s0   uint32, the source GT box, unchanged labels, voxel size 25 x 10 x 10 nm, offset = box start
  raw_8nm/s0   uint16, resampled raw values (band-limited Fourier by default; --resample linear for the old way). Normalisation bounds stored in the attrs; the
               prediction step applies them, so no precision is lost here.
  gt_8nm/s0    uint32, GT labels resampled with nearest neighbour, for neuroglancer and quick checks.
               Scores are always computed on the native GT grid (see evaluate step).

Usage: python pipeline/01_preprocess.py [--out outputs/liconn10f.zarr]
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import zarr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from liconn_seg.common import (rel, DATA_ZARR, GT_BOX_NATIVE, NATIVE_VOXEL_NM, NATIVE_VOXEL_NM_DECLARED,  # noqa: E402
                               ROOT, TARGET_VOXEL_NM, git_commit, write_ome_group)
from liconn_seg.preprocess import resample, resample_fourier  # noqa: E402

CHUNK = (128, 128, 128)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "outputs/liconn10f.zarr"))
    ap.add_argument("--percentiles", type=float, nargs=2, default=(0.1, 99.9))
    ap.add_argument("--resample", choices=["linear", "fourier"], default="fourier",
                    help="raw interpolation: linear, or band-limited (Fourier), whose noise level does not depend on "
                         "the output position (linear 10 -> 8 nm varies it 3x with period 5)")
    args = ap.parse_args()
    out = Path(args.out)
    t0 = time.perf_counter()

    # ---- native copies with the rounded, integer voxel size ---------------------------------------------
    raw = zarr.open_array(str(DATA_ZARR / "raw/s0"), mode="r")[:]
    gt = zarr.open_array(str(DATA_ZARR / "labels/gt/s0"), mode="r")[:]
    vs_native = [int(v) for v in NATIVE_VOXEL_NM]
    for name, data, off_vox in (("raw", raw, np.zeros(3, int)), ("gt", gt, GT_BOX_NATIVE[:, 0])):
        a = zarr.create_array(str(out / f"native/{name}/s0"), shape=data.shape, chunks=CHUNK, dtype=data.dtype,
                              overwrite=True)
        a[:] = data
        off_nm = (off_vox * NATIVE_VOXEL_NM).astype(int).tolist()
        a.attrs.update({"voxel_size": vs_native, "offset": off_nm, "axis_names": ["z", "y", "x"],
                        "units": ["nm", "nm", "nm"]})
        write_ome_group(out / f"native/{name}", vs_native, off_nm, extra={
            "source": rel(DATA_ZARR / ("raw/s0" if name == "raw" else "labels/gt/s0")),
            "declared_voxel_size_nm": NATIVE_VOXEL_NM_DECLARED.tolist(), "voxel_size_nm_used": vs_native,
            "note": "values unchanged; voxel size rounded from the declared 9.9993125 nm so that funlib/Volara "
                    "(integer voxel sizes) read it correctly instead of truncating to 9 nm",
            "git_commit": git_commit()})
    print(f"native copies written with voxel size {vs_native} nm (declared {NATIVE_VOXEL_NM_DECLARED.tolist()})")

    # ---- raw -------------------------------------------------------------------------------------------
    lo, hi = (float(v) for v in np.percentile(raw, args.percentiles))
    extent_nm = np.array(raw.shape) * NATIVE_VOXEL_NM
    shape8 = np.floor(extent_nm / TARGET_VOXEL_NM).astype(int)  # whole 8 nm voxels inside the raw
    print(f"raw {raw.shape} {raw.dtype}, extent {extent_nm.round(1)} nm -> 8 nm grid {tuple(shape8)}; "
          f"p{args.percentiles[0]}={lo:.1f}, p{args.percentiles[1]}={hi:.1f}")
    if args.resample == "fourier":
        raw8 = resample_fourier(raw, NATIVE_VOXEL_NM, TARGET_VOXEL_NM, shape8, out_dtype=np.uint16)
    else:
        raw8 = resample(raw, NATIVE_VOXEL_NM, (0, 0, 0), TARGET_VOXEL_NM, (0, 0, 0), shape8, order=1,
                        out_dtype=np.uint16)
    arr = zarr.create_array(str(out / "raw_8nm/s0"), shape=raw8.shape, chunks=CHUNK, dtype=raw8.dtype,
                            overwrite=True)
    arr[:] = raw8
    # funlib/Volara metadata on the array, OME-Zarr 0.5 on the group
    arr.attrs.update({"voxel_size": [TARGET_VOXEL_NM] * 3, "offset": [0, 0, 0], "axis_names": ["z", "y", "x"],
                      "units": ["nm", "nm", "nm"], "norm_bounds": [lo, hi]})
    write_ome_group(out / "raw_8nm", [TARGET_VOXEL_NM] * 3, [0, 0, 0], extra={
        "source": rel(out / "native/raw/s0"), "source_voxel_size_nm": NATIVE_VOXEL_NM.tolist(),
        "declared_source_voxel_size_nm": NATIVE_VOXEL_NM_DECLARED.tolist(),
        "resampling": ("band-limited Fourier, axis by axis, mirror-padded, voxel-centre convention, rounded to uint16"
                       if args.resample == "fourier" else
                       "linear (scipy affine_transform, voxel-centre convention), rounded to uint16"),
        "intensity_normalisation": {"percentiles": list(args.percentiles), "low": lo, "high": hi,
                                    "rule": "clip((v - low) / (high - low), 0, 1), applied at prediction"},
        "git_commit": git_commit()})
    print(f"raw_8nm written {raw8.shape} in {time.perf_counter() - t0:.1f} s")

    # ---- GT (viewing / sanity checks only) -------------------------------------------------------------
    gt_off_nm = GT_BOX_NATIVE[:, 0] * NATIVE_VOXEL_NM
    gt_end_nm = GT_BOX_NATIVE[:, 1] * NATIVE_VOXEL_NM
    off8 = np.ceil(gt_off_nm / TARGET_VOXEL_NM).astype(int) * TARGET_VOXEL_NM
    end8 = np.floor(gt_end_nm / TARGET_VOXEL_NM).astype(int) * TARGET_VOXEL_NM
    gshape = (end8 - off8) // TARGET_VOXEL_NM
    gt8 = resample(gt, NATIVE_VOXEL_NM, gt_off_nm, TARGET_VOXEL_NM, off8, gshape, order=0)
    garr = zarr.create_array(str(out / "gt_8nm/s0"), shape=gt8.shape, chunks=CHUNK, dtype=gt8.dtype,
                             overwrite=True)
    garr[:] = gt8
    garr.attrs.update({"voxel_size": [TARGET_VOXEL_NM] * 3, "offset": off8.tolist(),
                       "axis_names": ["z", "y", "x"], "units": ["nm", "nm", "nm"]})
    write_ome_group(out / "gt_8nm", [TARGET_VOXEL_NM] * 3, off8, extra={
        "source": rel(out / "native/gt/s0"), "resampling": "nearest neighbour",
        "note": "for viewing only; scores use the native GT grid", "git_commit": git_commit()})
    print(f"gt_8nm written {gt8.shape} at offset {off8.tolist()} nm; "
          f"{len(np.unique(gt)) - 1} GT objects; done in {time.perf_counter() - t0:.1f} s")


if __name__ == "__main__":
    main()
