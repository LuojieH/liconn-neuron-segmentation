"""3D neuroglancer view: predicted segments next to the ground truth objects they match, as meshes.

The segmentation and the GT are cropped to the GT box (8 nm grid) and served from memory with
neuroglancer.LocalVolume, which builds meshes on demand (the zarr layers of 04_view.py have no meshes).
The N largest GT objects are selected; each is paired with the predicted segment that overlaps it most, and both
get the same colour. Left panel: prediction, right panel: GT, linked camera.

Usage:
  python pipeline/05_view_3d.py --seg outputs/final.zarr/segmentation --screenshot   # outputs/neuroglancer/3d_*.png
  python pipeline/05_view_3d.py --seg outputs/final.zarr/segmentation                # prints a URL, keeps serving
"""
from __future__ import annotations

import argparse
import sys
import colorsys
import time
from pathlib import Path

import neuroglancer
import numpy as np
import zarr

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
sys.path.insert(0, str(ROOT))
from liconn_seg.common import rel  # noqa: E402
VOXEL = 8


def crop_to_gt(seg_path: Path, gt_path: Path):
    gt_arr = zarr.open_array(str(gt_path), mode="r")
    seg_arr = zarr.open_array(str(seg_path), mode="r")
    start = (np.array(gt_arr.attrs["offset"]) - np.array(seg_arr.attrs["offset"])) // VOXEL
    sl = tuple(slice(int(s), int(s) + n) for s, n in zip(start, gt_arr.shape))
    return np.asarray(seg_arr[sl]), np.asarray(gt_arr[:]), np.array(gt_arr.attrs["offset"]) // VOXEL


def match_largest(seg, gt, n):
    """N largest GT objects and, for each, the predicted segment with the largest overlap (pred 0 excluded)."""
    ids, counts = np.unique(gt[gt > 0], return_counts=True)
    pairs = []
    for g in ids[np.argsort(counts)[::-1][:n]]:
        p_ids, p_counts = np.unique(seg[gt == g], return_counts=True)
        keep = p_ids > 0
        p = int(p_ids[keep][np.argmax(p_counts[keep])])
        pairs.append((int(g), p))
    return pairs


def build_state(seg, gt, offset_vox, pairs):
    dims = neuroglancer.CoordinateSpace(names=["z", "y", "x"], units="nm", scales=[VOXEL] * 3)

    def vol(data):
        return neuroglancer.LocalVolume(data=data, dimensions=dims, voxel_offset=offset_vox,
                                        volume_type="segmentation")

    colours_pred, colours_gt = {}, {}
    for i, (g, p) in enumerate(pairs):
        r, gg, b = colorsys.hsv_to_rgb(i / len(pairs), 0.75, 0.95)
        hexc = "#{:02x}{:02x}{:02x}".format(int(r * 255), int(gg * 255), int(b * 255))
        colours_gt[g] = hexc
        colours_pred.setdefault(p, hexc)  # a merged prediction keeps the colour of its first (largest) GT match
    s = neuroglancer.ViewerState()
    s.dimensions = dims
    s.layers["prediction"] = neuroglancer.SegmentationLayer(
        source=vol(seg.astype(np.uint32)), segments=sorted(colours_pred), segment_colors=colours_pred)
    s.layers["ground truth"] = neuroglancer.SegmentationLayer(
        source=vol(gt.astype(np.uint32)), segments=sorted(colours_gt), segment_colors=colours_gt)
    s.layout = neuroglancer.row_layout([
        neuroglancer.LayerGroupViewer(layers=["prediction"], layout="3d"),
        neuroglancer.LayerGroupViewer(layers=["ground truth"], layout="3d")])
    s.show_slices = False
    s.position = [float(o + n / 2) for o, n in zip(offset_vox, gt.shape)]
    s.projection_scale = 1000  # in 8 nm voxels: the GT box is ~600 voxels wide
    s.show_axis_lines = False
    s.show_default_annotations = False
    s.projection_orientation = [0.30, 0.35, 0.10, 0.88]
    return s


def screenshot(viewer, path: Path, wait_s: float):
    import selenium.webdriver

    opts = selenium.webdriver.ChromeOptions()
    for flag in ("--headless=new", "--enable-unsafe-swiftshader", "--use-angle=swiftshader",
                 "--window-size=1600,900", "--hide-scrollbars"):
        opts.add_argument(flag)
    driver = selenium.webdriver.Chrome(options=opts)
    try:
        driver.get(viewer.get_viewer_url())
        time.sleep(wait_s)  # meshes are generated server-side on first request
        driver.save_screenshot(str(path))
        print("saved", rel(path), flush=True)
    finally:
        driver.quit()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seg", required=True, help="segmentation OME group, e.g. outputs/final.zarr/segmentation")
    ap.add_argument("--gt", default=str(OUT / "liconn10f.zarr/gt_8nm/s0"))
    ap.add_argument("--n", type=int, default=12, help="number of largest GT objects to show")
    ap.add_argument("--screenshot", action="store_true")
    ap.add_argument("--wait", type=float, default=90.0)
    args = ap.parse_args()
    seg, gt, offset_vox = crop_to_gt(Path(args.seg) / "s0", Path(args.gt))
    pairs = match_largest(seg, gt, args.n)
    print("GT -> predicted segment:", pairs, flush=True)
    neuroglancer.set_server_bind_address("127.0.0.1")
    viewer = neuroglancer.Viewer()
    viewer.set_state(build_state(seg, gt, offset_vox, pairs))
    print("viewer:", viewer.get_viewer_url(), flush=True)
    if args.screenshot:
        outdir = OUT / "neuroglancer"
        outdir.mkdir(parents=True, exist_ok=True)
        screenshot(viewer, outdir / f"3d_top{args.n}.png", args.wait)
    else:
        try:
            while True:
                time.sleep(3600)
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
