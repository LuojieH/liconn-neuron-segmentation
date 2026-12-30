"""Shared constants, geometry helpers, OME-Zarr metadata and model loading.

Geometry convention used everywhere in this repo: voxel i of an array with voxel size s and offset o
covers the physical interval [o + i*s, o + (i+1)*s), so its centre is at o + (i + 0.5)*s.
The same convention is used to go native -> 8 nm (resampling) and 8 nm -> native (scoring), so any
half-voxel ambiguity in the OME translation cancels out.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import zarr

ROOT = Path(__file__).resolve().parents[1]


def _config() -> dict:
    """config.yaml at the repository root: input paths (relative to the root unless absolute)."""
    import yaml

    f = ROOT / "config.yaml"
    return yaml.safe_load(f.read_text()) if f.exists() else {}


_CFG = _config()
DATA_ZARR = ROOT / _CFG.get("data_zarr", "data/mouse_cortex/ExM_Mouse_Cortex.zarr")
MODEL_DIR = ROOT / _CFG.get("model_dir", "models/lmd-vitl-p8-affinity-lvd")
MIA_TRAIN_SRC = ROOT / "third_party/mia-train/src"

# Native geometry (z, y, x) in nm. The OME coordinateTransformations of raw/s0 declare 25 x 9.9993125 x 9.9993125,
# but funlib.persistence (Volara) stores voxel sizes as integer Coordinates and truncates 9.9993 -> 9 (a 10 % error).
# We round ONCE, at step 1, to 25 x 10 x 10: a 0.007 % scale change (<= 0.73 nm over the 1064-voxel width, below
# the uncertainty of the expansion factor; no native GT voxel maps to a different 8 nm voxel). Step 1 writes native
# copies of raw and GT with this integer voxel size, so every later tool (Volara, neuroglancer) reads one geometry.
NATIVE_VOXEL_NM_DECLARED = np.array([25.0, 9.9993125, 9.9993125])  # as stored in the source OME-Zarr
NATIVE_VOXEL_NM = np.array([25.0, 10.0, 10.0])  # used everywhere in the pipeline
TARGET_VOXEL_NM = 8  # model input resolution, isotropic
GT_BOX_NATIVE = np.array([[17, 211], [291, 773], [291, 773]])  # z, y, x voxels of raw/s0

# Model affinity offsets are given in (x, y, z) voxels; Volara works in (z, y, x).
MODEL_OFFSETS_XYZ = [(1, 0, 0), (0, 1, 0), (0, 0, 1), (10, 0, 0), (0, 10, 0), (0, 0, 10)]
OFFSETS_ZYX = [tuple(int(v) for v in o[::-1]) for o in MODEL_OFFSETS_XYZ]


def rel(p) -> str:
    """`p` relative to the repository root when it lies inside it, else as given: for printouts and metadata, so no
    machine-specific absolute path is shown or stored. No symlink resolution, so a path under an outputs/ link to
    another drive stays repository-relative."""
    a = Path(os.path.abspath(p))
    try:
        return a.relative_to(ROOT).as_posix()
    except ValueError:
        return str(p)


def git_commit() -> str:
    try:
        return subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True,
                                       stderr=subprocess.DEVNULL).strip()
    except Exception:
        return "uncommitted"


def write_ome_group(group_path: Path | str, voxel_size_zyx, translation_zyx, channel_axis: bool = False,
                    extra: dict | None = None, dataset_path: str = "s0") -> None:
    """Write OME-Zarr 0.5 multiscales metadata (single scale) on the group that holds `dataset_path`.

    Matches the layout of the input data (`<layer>/s0`). `extra` holds provenance and is stored next
    to the `ome` key, so OME readers ignore it.
    """
    group = zarr.open_group(str(group_path), mode="a")
    axes = [{"name": n, "type": "space", "unit": "nanometer"} for n in ("z", "y", "x")]
    scale = [float(v) for v in voxel_size_zyx]
    trans = [float(v) for v in translation_zyx]
    if channel_axis:
        axes = [{"name": "c", "type": "channel"}] + axes
        scale, trans = [1.0] + scale, [0.0] + trans
    group.attrs["ome"] = {
        "version": "0.5",
        "multiscales": [{
            "axes": axes,
            "datasets": [{"path": dataset_path, "coordinateTransformations": [
                {"type": "scale", "scale": scale}, {"type": "translation", "translation": trans}]}],
        }],
    }
    if extra:
        group.attrs["provenance"] = json.loads(json.dumps(extra, default=str))


def load_model(device: str = "cuda"):
    """Build the pretrained AffinityNet exactly as on the model card. Returns (net, config)."""
    import torch
    from safetensors.torch import load_file

    if str(MIA_TRAIN_SRC) not in sys.path:
        sys.path.insert(0, str(MIA_TRAIN_SRC))
    from layers.common.dense_heads import UNETRHead
    from models.dinov3_vit3d import DinoVisionTransformer3D

    class AffinityNet(torch.nn.Module):
        """(B, 1, X, Y, Z) image in [0, 1] -> (B, 6, X, Y, Z) affinity logits."""

        def __init__(self, config):
            super().__init__()
            self.encoder = DinoVisionTransformer3D(**config["model"]["kwargs"])
            self.decoder_out = UNETRHead(**config["head"]["kwargs"])
            self.skip_layers = config["skip_layers"]

        def forward(self, x):
            maps = self.encoder.get_intermediate_layers(x, n=self.skip_layers, reshape=True)
            return self.decoder_out(list(maps), x)

    config = json.loads((MODEL_DIR / "config.json").read_text())
    assert [tuple(o) for o in config["offsets"]] == MODEL_OFFSETS_XYZ, config["offsets"]
    net = AffinityNet(config)
    net.load_state_dict(load_file(MODEL_DIR / "model.safetensors"), strict=True)
    return net.to(device).eval(), config
