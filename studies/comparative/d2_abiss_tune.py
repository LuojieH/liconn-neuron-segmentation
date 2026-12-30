"""Tuned abiss baseline: a threshold grid on the decoded (probability-scale) affinities of d2_abiss_decoded, picked on
the TUNE half of the GT box by VOI after filling unlabelled voxels (the design comparison's background policy); the
held-out half is only reported.

Grid: WS_HIGH {0.99 (seuron default), 1.01 (= off: no unconditional merges)} x WS_LOW {0.01 (default), 0.1, 0.3}
x AGG_THRESHOLD {0.3, 0.5, 0.7, 0.85}; WS_SIZE 200 and everything else as seuron. Each run: d2_abiss.py variant ->
run.sh (seuron's DAG order) -> GT-region crop -> scratch deleted -> scored. The pick is then exported whole
(outputs/designs/abiss_grid/<tag>/segmentation.zarr, symlinked as outputs/designs/d2_abiss_tuned).

Usage: python studies/comparative/d2_abiss_tune.py   (env liconn-seg; calls env abiss-repl for abiss)
"""
from __future__ import annotations

import itertools
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "studies/shared"))
from score_designs import fill  # noqa: E402
from liconn_seg.evaluate import load_gt, sample_on_gt_grid, score_regions  # noqa: E402

GRID_DIR = ROOT / "outputs/designs/abiss_grid"


def _conda_envs() -> Path:
    """The conda envs folder: $CONDA_ENVS_DIR, else next to the conda executable."""
    if os.environ.get("CONDA_ENVS_DIR"):
        return Path(os.environ["CONDA_ENVS_DIR"])
    exe = os.environ.get("CONDA_EXE") or shutil.which("conda")
    if not exe:
        raise RuntimeError("conda not found: set CONDA_ENVS_DIR to the folder holding the abiss-repl env")
    return Path(exe).resolve().parents[1] / "envs"


ABISS_PY = os.environ.get("ABISS_PY") or str(_conda_envs() / "abiss-repl/bin/python")
SCRIPT = str(Path(__file__).parent / "d2_abiss.py")
GT_OFF_NM = (432, 2912, 2912)
HIGHS, LOWS, AGGS = ["0.99", "1.01"], ["0.01", "0.1", "0.3"], ["0.3", "0.5", "0.7", "0.85"]


def run_one(high, low, agg):
    tag = f"h{high}_l{low}_a{agg}"
    out = GRID_DIR / tag
    if (out / "crop_seg.npy").exists():
        return tag
    t = time.perf_counter()
    subprocess.run([ABISS_PY, SCRIPT, "variant", "--tag", tag, "--high", high, "--low", low, "--agg", agg],
                   check=True, capture_output=True)
    with open(out / "log.txt", "w") as log:
        subprocess.run(["bash", str(out / "run.sh")], check=True, stdout=log, stderr=subprocess.STDOUT, cwd=out)
    subprocess.run([ABISS_PY, SCRIPT, "export_crop", "--tag", tag], check=True, capture_output=True)
    shutil.rmtree(out / "scratch_liconn10f", ignore_errors=True)
    shutil.rmtree(out / "tmp", ignore_errors=True)
    print(f"{tag}: {time.perf_counter() - t:.0f} s", flush=True)
    return tag


def main():
    GRID_DIR.mkdir(parents=True, exist_ok=True)
    gt = load_gt()
    res_path = GRID_DIR / "grid.json"
    res = json.loads(res_path.read_text()) if res_path.exists() else {}
    for high, low, agg in itertools.product(HIGHS, LOWS, AGGS):
        tag = run_one(high, low, agg)
        if tag in res:
            continue
        native = sample_on_gt_grid(np.load(GRID_DIR / tag / "crop_seg.npy"), GT_OFF_NM, (8, 8, 8))
        res[tag] = {"ws_high": high, "ws_low": low, "agg": agg, "as_is": score_regions(gt, native),
                    "filled": score_regions(gt, fill(native))}
        f, a = res[tag]["filled"], res[tag]["as_is"]
        print(f"  filled tune VOI {f['tune']['voi_total']:.3f} PQ {f['tune']['pq']:.3f} | held-out filled VOI "
              f"{f['held_out']['voi_total']:.3f} PQ {f['held_out']['pq']:.3f} | as-is held-out VOI "
              f"{a['held_out']['voi_total']:.3f}", flush=True)
        res_path.write_text(json.dumps(res, indent=1, default=float))
    best = min(res, key=lambda k: res[k]["filled"]["tune"]["voi_total"])
    print("tune pick:", best, flush=True)
    subprocess.run([ABISS_PY, SCRIPT, "export", "--tag", best], check=True)
    link = ROOT / "outputs/designs/d2_abiss_tuned"
    link.unlink(missing_ok=True)
    link.symlink_to(GRID_DIR / best)
    (GRID_DIR / "pick.json").write_text(json.dumps({"pick": best, "criterion": "filled tune VOI"}, indent=1))


if __name__ == "__main__":
    main()
