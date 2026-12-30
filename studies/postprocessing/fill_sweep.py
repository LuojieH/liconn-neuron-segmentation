"""Final nearest-label fill for the default: sensitivity to the reach.

The default leaves ~42 % of the GT box at 0 (segments and consensus pieces < 20k voxels are deleted). The fill gives
every unlabelled voxel within `d` voxels (8 nm grid, Euclidean) the label of the nearest segment
(skimage.segmentation.expand_labels, the same call as the blockwise ExpandLabels task in liconn_seg/postprocess/cleanup.py).
The pipeline's reach is fixed a priori at 10 voxels (80 nm), the reach of the model's long-range affinities;
d = 2 / 5 / 20 and no cap are scored only to show how much that choice matters.
The crop is the GT box + 64 voxels (> d + 1 for every capped d), so inside the GT box it equals the whole-volume
blockwise result; "no cap" on the crop can differ from a whole-volume fill near the crop edge only.
Outputs: outputs/consensus10f_fill.zarr/d{d}/s0 (crops with offset), rows fill_d{d} in crop_segs.py.
Usage (env liconn-seg): python studies/postprocessing/fill_sweep.py
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import zarr
from scipy import ndimage as ndi
from skimage.segmentation import expand_labels

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from liconn_seg.common import rel  # noqa: E402
SRC = ROOT / "outputs/consensus10f.zarr/segmentation/s0"
OUT = ROOT / "outputs/consensus10f_fill.zarr"
MARGIN = 64
LO = np.maximum(np.array([54, 364, 364]) - MARGIN, 0)
HI = np.minimum(np.array([54 + 605, 364 + 602, 364 + 602]) + MARGIN, [865, 1330, 1330])
REACHES = [2, 5, 10, 20, 0]  # 0 = no cap


def main():
    seg = np.asarray(zarr.open_array(str(SRC), mode="r")[LO[0]:HI[0], LO[1]:HI[1], LO[2]:HI[2]])
    print("crop", seg.shape, "labelled", round(float((seg > 0).mean()), 4), flush=True)
    g = zarr.open_group(str(OUT), mode="a")
    for d in REACHES:
        t = time.perf_counter()
        if d:
            out = expand_labels(seg, distance=d)
        else:
            idx = ndi.distance_transform_edt(seg == 0, return_distances=False, return_indices=True)
            out = seg[tuple(idx)]
            del idx
        a = g.create_array(name=f"d{d}/s0", shape=out.shape, chunks=(128, 128, 128), dtype=np.uint64, overwrite=True)
        a[:] = out
        a.attrs.update({"offset": (LO * 8).tolist(), "voxel_size": [8, 8, 8], "axis_names": ["z", "y", "x"],
                        "units": ["nm"] * 3, "fill_reach_voxels": d or None, "source": rel(SRC)})
        print(f"d={d or 'no cap'} labelled {float((out > 0).mean()):.4f} {time.perf_counter() - t:.0f} s", flush=True)
        del out


if __name__ == "__main__":
    sys.exit(main())
