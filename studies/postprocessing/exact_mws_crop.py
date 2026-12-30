"""Exact (block-free, fragment-free) mutex watershed on the largest sub-volume this machine can hold: the voxel-level
reference of RESULTS.md section 2 (liconn_seg/postprocess/voxel_mws.py; same as pipeline/03_postprocess.py
--method voxel, here with the output names the other studies read).

The sub-volume z 22-865 (to the volume end), y 300-1000, x 330-1000 (395 M voxels, ~125 GB) holds the whole GT box,
the seam of stitch10f (y = 512) and the corner bands of fast10f (z > 770, x = 665).
Affinities: outputs/liconn10f.zarr (Fourier resampling). Writes outputs/exact_mws_crop.zarr/segmentation/s0.

Usage: python studies/postprocessing/exact_mws_crop.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
OUT = ROOT / "outputs"


def main():
    from liconn_seg.postprocess.voxel_mws import run_voxel_mws

    _, meta = run_voxel_mws(OUT / "liconn10f.zarr/affs/s0", OUT / "exact_mws_crop.zarr")
    (OUT / "exact_mws_crop_final.json").write_text(json.dumps(meta, indent=1, default=str))
    print("done", json.dumps({k: meta[k] for k in ("seconds", "peak_rss_gb")}), json.dumps(meta["stats"]), flush=True)


if __name__ == "__main__":
    main()
