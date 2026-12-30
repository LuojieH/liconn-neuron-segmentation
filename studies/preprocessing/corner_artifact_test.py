"""Where do the slab-shaped segments at the high-z end of the volume come from (z > 768, x ~ 665, y ~ 300-420)?

Re-runs the fragment-graph mutex watershed, one layout (SeededExtractFrags biases 0 / -1, 128^3 blocks, context 16 -> EdgeTables ->
threshold-free graph MWS; no size rule) on small regions of outputs/liconn10.zarr whose block grid or far z face
differs from the whole-volume run:
  shifted_grid  z 609-865: two full 128-voxel z blocks, the second ending exactly at the volume face
  end_at_800    z 544-800: the region (and its last block) ends at z 800, inside the volume
  as_volume     z 512-865: same block faces as the whole-volume run (512, 640, 768), last block 97 deep
y 200-584, x 537-793 for all. Writes outputs/corner_artifact/<name>.zarr and a figure of the z-y plane at x 665.

Usage: python studies/preprocessing/corner_artifact_test.py            # grid vs volume end
       python studies/preprocessing/corner_artifact_test.py remedies   # Volara anti-streak options
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import zarr

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
OUT = ROOT / "outputs/corner_artifact"
REGIONS = {"as_volume": (512, 865), "shifted_grid": (609, 865), "end_at_800": (544, 800)}
Y, X = (200, 584), (537, 793)


def run(name, z0, z1, sigma=None, noise=0.001):
    from funlib.geometry import Coordinate, Roi
    from volara.datasets import Affs, Labels
    from volara.dbs import SQLite
    from volara.logging import set_log_basedir

    from liconn_seg.common import OFFSETS_ZYX
    from liconn_seg.postprocess.fragments import EdgeTables, graph_mws, load_tables
    from liconn_seg.postprocess.graph import SeededExtractFrags

    out = OUT / f"{name}.zarr"
    db = OUT / f"{name}_graph.db"
    db.unlink(missing_ok=True)
    set_log_basedir(OUT / f"{name}_logs")
    affs = Affs(store=ROOT / "outputs/liconn10.zarr/affs/s0")
    roi = Roi((z0 * 8, Y[0] * 8, X[0] * 8), ((z1 - z0) * 8, (Y[1] - Y[0]) * 8, (X[1] - X[0]) * 8))
    frags = Labels(store=out / "fragments/s0")
    bias = [0.0 if max(o) == 1 else -1.0 for o in OFFSETS_ZYX]
    bs, ctx = Coordinate(128, 128, 128), Coordinate(16, 16, 16)
    ex = SeededExtractFrags(db=SQLite(path=db, edge_attrs={}), affs_data=affs, frags_data=frags, block_size=bs,
                            context=ctx, bias=bias, sigma=Coordinate(sigma) if sigma else None, noise_eps=noise, remove_debris=100, roi=roi,
                            num_workers=8)
    et = EdgeTables(affs_data=affs, frags_data=frags, out_dir=OUT / f"{name}_tables", block_size=bs, context=ctx,
                    roi=roi, num_workers=8)
    (ex + et).run_blockwise(multiprocessing=True)
    lut = graph_mws(load_tables(OUT / f"{name}_tables"))
    f = zarr.open_array(str(out / "fragments/s0"), mode="r")[:]
    m = dict(zip(lut[0].tolist(), lut[1].tolist()))
    import fastremap
    seg = fastremap.remap(f, m, preserve_missing_labels=True)
    np.save(OUT / f"{name}_seg.npy", seg)
    return f, seg


VARIANTS = {"sigma1": dict(sigma=(1, 1, 1)), "sigma2": dict(sigma=(2, 2, 2)), "noise0.01": dict(noise=0.01)}


def remedies():
    """The as_volume region with Volara's anti-streak options: Gaussian-smoothed processing order or more noise."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    z0, z1 = REGIONS["as_volume"]
    res = {"as_volume (noise 0.001)": np.load(OUT / "as_volume_seg.npy")}
    for n, kw in VARIANTS.items():
        res[n] = run(f"as_volume_{n}", z0, z1, **kw)[1]
    rng = np.random.default_rng(0)

    def col(l):
        u, inv = np.unique(l, return_inverse=True)
        p = rng.uniform(.2, .95, (len(u), 3))
        p[u == 0] = 0
        return p[inv].reshape(l.shape + (3,))

    x = 665 - X[0]
    fig, ax = plt.subplots(1, len(res), figsize=(6 * len(res), 6))
    for a, (t, seg) in zip(ax, res.items()):
        a.imshow(np.swapaxes(col(seg[:, :, x]), 0, 1), extent=(z0, z1, Y[1], Y[0]), aspect="auto")
        # planar-cut measure: y-boundaries that stay at the same (z, y) along x for >= 20 voxels
        B = (seg[:, 1:, :] != seg[:, :-1, :])
        pers = (B[:, :, :-20] & B[:, :, 20:]).sum() / max(B[:, :, :-20].sum(), 1)
        a.set_title(f"{t}\nsegments {len(np.unique(seg))}, y-boundaries kept 20 voxels along x {pers:.2f}",
                    fontsize=10, loc="left")
        a.set_xlabel("z")
    fig.tight_layout()
    fig.savefig(ROOT / "outputs/figures/corner_artifact/remedies.png", dpi=85)


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    OUT.mkdir(parents=True, exist_ok=True)
    res = {n: run(n, *r) for n, r in REGIONS.items()}
    whole = zarr.open_array(str(ROOT / "outputs/fast10.zarr/segmentation/s0"), mode="r")
    rng = np.random.default_rng(0)

    def col(l):
        u, inv = np.unique(l, return_inverse=True)
        p = rng.uniform(.2, .95, (len(u), 3))
        p[u == 0] = 0
        return p[inv].reshape(l.shape + (3,))

    x = 665 - X[0]
    fig, ax = plt.subplots(1, 4, figsize=(22, 6))
    panels = [("whole-volume fast10 (after size rule)", whole[512:865, Y[0]:Y[1], 665], 512)]
    panels += [(f"{n}: z {r[0]}-{r[1]} (no size rule)", res[n][1][:, :, x], r[0]) for n, r in REGIONS.items()]
    for a, (t, im, zs) in zip(ax, panels):
        a.imshow(np.swapaxes(col(im), 0, 1), extent=(zs, zs + im.shape[0], Y[1], Y[0]), aspect="auto")
        a.set_xlim(512, 865)
        a.set_title(t, fontsize=10, loc="left")
        a.set_xlabel("z")
        for g in range(512, 866, 128):
            a.axvline(g, color="w", ls=":", lw=.7)
    ax[0].set_ylabel("y")
    fig.suptitle("z-y plane at x = 665; dotted = whole-volume 128-voxel z faces", x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(ROOT / "outputs/figures/corner_artifact/grid_vs_end.png", dpi=85)


if __name__ == "__main__":
    remedies() if sys.argv[1:] == ["remedies"] else main()
