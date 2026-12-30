"""Design 2 -- block-independent distributed agglomeration (Lu, Zlateski & Seung 2021, arXiv:2106.10795) with the
Seung lab's own code: abiss (third_party/abiss, commit f0ba604, built in third_party/abiss/build) driven the way
seuron's segmentation DAG drives it (third_party/seuron, commit ca656c0: dags/segmentation_dags.py, segmentation_op.py,
igneous_and_cloudvolume.create_info), without Airflow:

  setup  1. affinities (outputs/liconn10f.zarr) -> a local precomputed volume in abiss' convention: (x, y, z, 3),
            channels x, y, z, value at p = affinity of the edge (p - e_c, p), uint8 (abiss scales integers to [0, 1]);
         2. the run's `param` JSON with seuron's defaults (dags/param_default.py): WS_HIGH 0.99, WS_LOW 0.01, WS_SIZE
            200, AGG_THRESHOLD 0.25, CHUNK_SIZE [512, 512, 128], CV_CHUNK_SIZE [256, 256, 64]; file:// scratch/outputs;
         3. the ws / seg layer infos exactly as seuron's create_info (compressed_segmentation uint64, per-level
            layer_i, size_map).
  run    (bash, env abiss-repl) for stage in ws, agg: run_batch.sh <op> 3 3_0_0_0 then remap_batch.sh <stage> 3 3_0_0_0,
         inside seuron's cmd_proto work directory. The chunk tree is 3 levels deep, so one batch covers the volume.
  export the agglomerated layer -> outputs/designs/d2_abiss/segmentation.zarr (z, y, x), for scoring.

--decode (outputs/designs/d2_abiss_decoded): the stored affinities are the model card's compressed encoding
round(255 * sigmoid(0.2 * logit)), which spans ~0.07-0.89, so seuron's thresholds (set for probabilities) never act as
intended: WS_LOW 0.01 is never reached (every voxel is labelled), WS_HIGH 0.99 never fires, and AGG_THRESHOLD 0.25
means logit -5.5 instead of -1.1. --decode exports sigmoid(logit) as float32 instead (logit = 5 * ln(a / (1 - a)),
one 256-entry lookup table; abiss reads float32 affinities as they are), so the same defaults mean what they say.
No parameter is changed.

Usage: python studies/comparative/d2_abiss.py setup|export [--decode]   (env abiss-repl)
       bash outputs/designs/d2_abiss[_decoded]/run.sh
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs/designs/d2_abiss"
AFFS = ROOT / "outputs/liconn10f.zarr/affs/s0"
ABISS = ROOT / "third_party/abiss"
NAME = "liconn10f"
OFFSETS_ZYX = [(0, 0, 1), (0, 1, 0), (1, 0, 0), (0, 0, 10), (0, 10, 0), (10, 0, 0)]  # liconn_seg.common


def decode_lut() -> np.ndarray:
    """uint8 compressed affinity -> float32 probability sigmoid(5 * ln(a / (1 - a)))."""
    a = np.clip(np.arange(256) / 255.0, 1e-6, 1 - 1e-6)
    logit = 5.0 * np.log(a / (1.0 - a))
    return (1.0 / (1.0 + np.exp(-logit))).astype(np.float32)


DECODE = False


def setup():
    import zarr
    from cloudvolume import CloudVolume

    OUT.mkdir(parents=True, exist_ok=True)
    A = zarr.open_array(str(AFFS), mode="r")
    Z, Y, X = A.shape[1:]
    bbox = [0, 0, 0, X, Y, Z]
    aff_path = f"file://{OUT}/aff"
    dtype = np.float32 if DECODE else np.uint8
    info = CloudVolume.create_new_info(num_channels=3, layer_type="image", data_type=np.dtype(dtype).name,
                                       encoding="raw",
                                       resolution=[8, 8, 8], voxel_offset=[0, 0, 0], chunk_size=[256, 256, 64],
                                       volume_size=[X, Y, Z])
    vol = CloudVolume(aff_path, info=info, progress=False)
    vol.commit_info()
    # abiss channel c (x, y, z) at p = edge (p - e_c, p); ours: channel at p = edge (p, p + e)
    for z0 in range(0, Z, 64):
        z1 = min(z0 + 64, Z)
        lo = max(z0 - 1, 0)
        a = A[:, lo:z1]  # one extra slice before, for the z shift
        if DECODE:
            a = decode_lut()[a]
        out = np.zeros((X, Y, z1 - z0, 3), dtype)
        for c, off in enumerate([(0, 0, 1), (0, 1, 0), (1, 0, 0)]):  # x, y, z
            ch = OFFSETS_ZYX.index(off)
            src = a[ch]  # (zz, y, x) from lo
            shifted = np.zeros((z1 - z0,) + src.shape[1:], dtype)
            if off == (1, 0, 0):
                start = z0 - 1 - lo
                if z0 == 0:
                    shifted[1:] = src[0:z1 - z0 - 1]
                else:
                    shifted[:] = src[start:start + (z1 - z0)]
            else:
                cur = src[z0 - lo:z0 - lo + (z1 - z0)]
                if off == (0, 1, 0):
                    shifted[:, 1:, :] = cur[:, :-1, :]
                else:
                    shifted[:, :, 1:] = cur[:, :, :-1]
            out[..., c] = np.transpose(shifted, (2, 1, 0))
        vol[0:X, 0:Y, z0:z1] = out
        print(f"aff z {z0}-{z1}", flush=True)

    write_run(aff_path, bbox)


def write_run(aff_path: str, bbox: list, overrides: dict | None = None):
    """The run's param JSONs, layer infos and run.sh in OUT (seuron defaults unless overridden)."""
    from cloudvolume import CloudVolume
    OUT.mkdir(parents=True, exist_ok=True)
    param = {"NAME": NAME, "SCRATCH_PREFIX": f"file://{OUT}/scratch_", "WS_PREFIX": f"file://{OUT}/ws_",
             "SEG_PREFIX": f"file://{OUT}/seg_", "AFF_PATH": aff_path, "AFF_MIP": "0", "AFF_RESOLUTION": [8, 8, 8],
             "WS_HIGH_THRESHOLD": "0.99", "WS_LOW_THRESHOLD": "0.01", "WS_SIZE_THRESHOLD": "200",
             "AGG_THRESHOLD": "0.25", "BBOX": bbox, "CHUNK_SIZE": [512, 512, 128], "CV_CHUNK_SIZE": [256, 256, 64],
             "PARANOID": "0", "UPLOAD_CMD": "cloudfiles cp -r",
             "DOWNLOAD_CMD": "cloudfiles cp -r"}
    param.update(overrides or {})
    for s in ("SCRATCH", "WS", "SEG"):
        param[f"{s}_PATH"] = param[f"{s}_PREFIX"] + NAME
    (OUT / "secrets").mkdir(exist_ok=True)
    (OUT / "secrets/config.sh").unlink(missing_ok=True)
    for stage in ("ws", "agg"):
        p = dict(param, CHUNKMAP_OUTPUT=f"{param['SCRATCH_PATH']}/{stage}/chunkmap")
        (OUT / f"param_{stage}.json").write_text(json.dumps(p, indent=1))
    # layer infos, as seuron's igneous_and_cloudvolume.create_info
    from chunkiterator import ChunkIterator
    top_mip = ChunkIterator(bbox, param["CHUNK_SIZE"]).top_mip_level()
    seg_info = CloudVolume.create_new_info(num_channels=1, layer_type="segmentation", data_type="uint64",
                                           encoding="compressed_segmentation", resolution=[8, 8, 8],
                                           voxel_offset=bbox[0:3], chunk_size=param["CV_CHUNK_SIZE"],
                                           volume_size=[bbox[i + 3] - bbox[i] for i in range(3)])
    CloudVolume(param["WS_PATH"], mip=0, info=seg_info).commit_info()
    CloudVolume(param["SEG_PATH"], mip=0, info=seg_info).commit_info()
    for i in range(top_mip):
        CloudVolume(f"{param['SEG_PATH']}/layer_{i + 1}", mip=0, info=seg_info).commit_info()
    size_info = CloudVolume.create_new_info(num_channels=1, layer_type="image", data_type="uint8", encoding="raw",
                                            resolution=[8, 8, 8], voxel_offset=bbox[0:3],
                                            chunk_size=param["CHUNK_SIZE"],
                                            volume_size=[bbox[i + 3] - bbox[i] for i in range(3)])
    CloudVolume(f"{param['SEG_PATH']}/size_map", mip=0, info=size_info).commit_info()
    (OUT / "run.sh").write_text(f"""#!/bin/bash
# seuron's DAG order without Airflow (see d2_abiss.py). Env: abiss-repl on PATH.
set -euo pipefail
export PATH={Path(sys.executable).parent}:$PATH  # the abiss-repl env that runs this script
export WORKER_HOME={ABISS}
export SECRETS={OUT}/secrets
export AIRFLOW_TMP_DIR={OUT}/tmp
mkdir -p $AIRFLOW_TMP_DIR
run() {{  # seuron cmd_proto: a fresh work directory per task
  rm -rf $AIRFLOW_TMP_DIR/work; mkdir $AIRFLOW_TMP_DIR/work; cd $AIRFLOW_TMP_DIR/work
  "$@"
  cd {OUT}; rm -rf $AIRFLOW_TMP_DIR/work
}}
for stage in ws agg; do
  cp {OUT}/param_$stage.json $SECRETS/param; rm -f $SECRETS/config.sh
  op=$([ $stage = ws ] && echo ws || echo me)
  export STAGE=$stage OVERLAP=0
  date; echo "== $stage: batch"
  run $WORKER_HOME/scripts/run_batch.sh $op {top_mip} {top_mip}_0_0_0
  date; echo "== $stage: remap"
  run $WORKER_HOME/scripts/remap_batch.sh $stage {top_mip} {top_mip}_0_0_0
done
date; echo "== done"
""")
    print("top_mip", top_mip, "| param", json.dumps(param)[:300])


GT_OFF_VOX, GT_SHAPE = (54, 364, 364), (605, 602, 602)  # GT box at 8 nm (z, y, x), as d1_lsd.py


def export_crop(layer: str = "SEG"):
    """The GT region of a layer -> OUT/crop_<layer>.npy (z, y, x), for tuning."""
    from cloudvolume import CloudVolume
    p = json.loads((OUT / "param_agg.json").read_text())
    v = CloudVolume(p[f"{layer}_PATH"], mip=0, progress=False)
    (z0, y0, x0), (Z, Y, X) = GT_OFF_VOX, GT_SHAPE
    a = np.asarray(v[x0:x0 + X, y0:y0 + Y, z0:z0 + Z])[..., 0]
    np.save(OUT / f"crop_{layer.lower()}.npy", np.transpose(a, (2, 1, 0)))


def export_ws():
    """The watershed layer (fragments) of the whole volume -> OUT/ws.zarr fragments/s0 (z, y, x)."""
    export(layer="WS", name="ws.zarr", array="fragments/s0")


def export(layer: str = "SEG", name: str = "segmentation.zarr", array: str = "segmentation/s0"):
    import zarr
    from cloudvolume import CloudVolume
    p = json.loads((OUT / "param_agg.json").read_text())
    v = CloudVolume(p[f"{layer}_PATH"], mip=0, progress=False)
    X, Y, Z = v.shape[:3]
    g = zarr.open_group(str(OUT / name), mode="w")
    s0 = g.create_array(name=array, shape=(Z, Y, X), chunks=(128, 128, 128), dtype=np.uint64)
    for z0 in range(0, Z, 64):
        z1 = min(z0 + 64, Z)
        s0[z0:z1] = np.transpose(np.asarray(v[0:X, 0:Y, z0:z1])[..., 0], (2, 1, 0))
    s0.attrs.update({"offset": [0, 0, 0], "voxel_size": [8, 8, 8], "axis_names": ["z", "y", "x"],
                     "units": ["nm"] * 3})
    print("exported", (Z, Y, X))


def variant():
    """--tag T --high H --low L --agg A: a run on the decoded affinities of d2_abiss_decoded with other thresholds,
    in outputs/designs/abiss_grid/T (tuned baseline / hybrid fragments)."""
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--high", required=True)
    ap.add_argument("--low", required=True)
    ap.add_argument("--agg", required=True)
    ap.add_argument("--chunk", type=int, default=None,
                    help="cubic CHUNK_SIZE in voxels (default seuron's 512 x 512 x 128); 128 = the common block")
    ap.add_argument("--src", choices=["decoded", "raw"], default="decoded",
                    help="decoded = sigmoid(logit) float32 (d2_abiss_decoded); raw = stored uint8 (d2_abiss)")
    a = ap.parse_args()
    from cloudvolume import CloudVolume
    aff = f"file://{ROOT / ('outputs/designs/d2_abiss_decoded/aff' if a.src == 'decoded' else 'outputs/designs/d2_abiss/aff')}"
    X, Y, Z = CloudVolume(aff, progress=False).shape[:3]
    over = {"WS_HIGH_THRESHOLD": a.high, "WS_LOW_THRESHOLD": a.low, "AGG_THRESHOLD": a.agg}
    if a.chunk:
        over.update(CHUNK_SIZE=[a.chunk] * 3, CV_CHUNK_SIZE=[min(256, a.chunk)] * 2 + [min(64, a.chunk)])
    write_run(aff, [0, 0, 0, int(X), int(Y), int(Z)], over)


if __name__ == "__main__":
    if "--decode" in sys.argv[2:]:
        DECODE = True
        OUT = ROOT / "outputs/designs/d2_abiss_decoded"
    if "--tag" in sys.argv:
        OUT = ROOT / "outputs/designs/abiss_grid" / sys.argv[sys.argv.index("--tag") + 1]
    cmd = sys.argv[1]
    if cmd == "variant":
        variant()
    else:
        {"setup": setup, "export": export, "export_crop": export_crop, "export_ws": export_ws}[cmd]()
