"""Step 4: neuroglancer view of raw, predicted affinities, segmentation (and GT) from the OME-Zarr outputs.

A local HTTP server (CORS enabled) serves the outputs folder under /data/, and a neuroglancer Python viewer shows
layers that read the zarr v3 arrays directly. The viewer state is saved as outputs/neuroglancer/state.json; it
can be pasted into any neuroglancer client while the data server runs. Screenshots are taken with selenium from
the viewer URL in headless Chrome (software WebGL), one per layer combination.

Usage:
  python pipeline/05_view.py --seg outputs/final.zarr/segmentation_t0.50              # prints a URL, keeps serving
  python pipeline/05_view.py --seg outputs/final.zarr/segmentation_t0.50 --screenshots  # PNGs via headless Chrome
  python pipeline/05_view.py --seg outputs/final.zarr/segmentation --meshes --viewer-port 9124  # + 3D meshes
Remote machine: forward the port (e.g. `ssh -L 9123:127.0.0.1:9123 host`) and open the printed URL locally.
"""
from __future__ import annotations

import argparse
import sys
import http.server
import json
import threading
import time
import urllib.parse
from pathlib import Path

import neuroglancer
import zarr

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
sys.path.insert(0, str(ROOT))
from liconn_seg.common import rel  # noqa: E402

AFF_SHADER = """#uicontrol invlerp normalized(range=[0, 255])
void main() {
  // short-range affinities, RGB = neighbour along (x, y, z); dark = boundary
  emitRGB(vec3(normalized(getDataValue(2)), normalized(getDataValue(1)), normalized(getDataValue(0))));
}"""


class Handler(http.server.SimpleHTTPRequestHandler):
    """/data/... -> outputs/ (with CORS)."""

    def translate_path(self, path):
        path = urllib.parse.urlparse(path).path
        if path.startswith("/data/"):
            return str(OUT / urllib.parse.unquote(path[len("/data/"):]))
        return str(OUT / "__nonexistent__")

    def end_headers(self):
        self.send_header("Access-Control-Allow-Origin", "*")
        super().end_headers()

    def log_message(self, *args):
        pass


def serve(port: int) -> str:
    server = http.server.ThreadingHTTPServer(("127.0.0.1", port), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return f"http://127.0.0.1:{server.server_address[1]}"


GT_BOX_8NM = ((54, 364, 364), (605, 602, 602))  # gt_8nm/s0 on the 8 nm grid: offset, shape (voxels)


def local_segmentation(path: Path, dims: neuroglancer.CoordinateSpace, top: int = 0):
    """Labels served from memory: neuroglancer then builds 3D meshes on demand (zarr sources have none).
    Ids are renumbered to uint32, so they differ from the ids stored in the zarr. Also returns the `top` largest
    ids inside the GT box, to pre-select their meshes."""
    import fastremap
    import numpy as np

    arr = zarr.open_array(str(path), mode="r")
    data, _ = fastremap.renumber(np.asarray(arr[:]), in_place=True)
    data = data.astype(np.uint32)
    offset = [o // s for o, s in zip(arr.attrs["offset"], arr.attrs["voxel_size"])]
    box = tuple(slice(b - o, b - o + n) for b, o, n in zip(GT_BOX_8NM[0], offset, GT_BOX_8NM[1]))
    ids, counts = fastremap.unique(data[box], return_counts=True)
    keep = ids > 0
    largest = [int(i) for i in ids[keep][np.argsort(counts[keep])[::-1][:top]]]
    vol = neuroglancer.LocalVolume(data=data, dimensions=dims, voxel_offset=offset, volume_type="segmentation")
    return vol, largest


def build_state(data: str, container: str, seg_group: str, norm, meshes: bool = False,
                layout: str = "xy", top: int = 0, raw_source: str | None = None,
                affs_name: str = "affs") -> neuroglancer.ViewerState:
    """raw_source: another raw layer source (pipeline/05_publish_view.py reads the native raw from the original
    dataset); affs_name: the affinity array under the container (its channels 0-2 are the short-range ones)."""
    s = neuroglancer.ViewerState()
    s.dimensions = neuroglancer.CoordinateSpace(names=["z", "y", "x"], units="nm", scales=[8, 8, 8])
    if meshes:
        seg_src, seg_top = local_segmentation(OUT / seg_group / "s0", s.dimensions, top)
        gt_src, gt_top = local_segmentation(OUT / container / "gt_8nm/s0", s.dimensions, top)
    else:
        seg_src = f"zarr3://{data}/{seg_group}/"
        gt_src = f"zarr3://{data}/{container}/gt_8nm/"
        seg_top, gt_top = [], []
    s.layers["raw (native, 25 x 10 x 10 nm)" if raw_source else "raw (8 nm)"] = neuroglancer.ImageLayer(
        source=raw_source or f"zarr3://{data}/{container}/raw_8nm/",
        shader=f"#uicontrol invlerp normalized(range=[{norm[0]:.0f}, {norm[1]:.0f}])\n"
               "void main() { emitGrayscale(normalized()); }")
    # The OME channel axis opens as a *local* dimension c' (a slider, one channel at a time). Map it to a real
    # channel dimension c^ so that getDataValue(i) in the shader reads channel i.
    s.layers["affinities (short-range RGB)"] = neuroglancer.ImageLayer(
        source=neuroglancer.LayerDataSource(
            url=f"zarr3://{data}/{container}/{affs_name}/",
            transform=neuroglancer.CoordinateSpaceTransform(output_dimensions=neuroglancer.CoordinateSpace(
                names=["c^", "z", "y", "x"], units=["", "nm", "nm", "nm"], scales=[1, 8, 8, 8]))),
        shader=AFF_SHADER, opacity=1.0)
    s.layers["segmentation"] = neuroglancer.SegmentationLayer(source=seg_src, selected_alpha=0.4, segments=seg_top)
    s.layers["ground truth (8 nm)"] = neuroglancer.SegmentationLayer(source=gt_src, selected_alpha=0.4, segments=gt_top)
    s.layers["affinities (short-range RGB)"].visible = False
    s.layers["ground truth (8 nm)"].visible = False
    s.layout = layout
    s.position = [432 / 8 + 605 / 2, 2912 / 8 + 602 / 2, 2912 / 8 + 602 / 2]  # centre of the GT box (voxels)
    s.cross_section_scale = 1.0
    if meshes:  # 3D panel: meshes only, framed on the GT box
        s.show_slices = False
        s.show_default_annotations = False
        s.projection_scale = 1000
        s.projection_orientation = [0.30, 0.35, 0.10, 0.88]
    return s


VIEWS = {"raw": ["raw (8 nm)"],
         "affinities": ["affinities (short-range RGB)"],
         "segmentation": ["raw (8 nm)", "segmentation"],
         "ground_truth": ["raw (8 nm)", "ground truth (8 nm)"]}


def screenshots(viewer: neuroglancer.Viewer, outdir: Path, wait_s: float = 30.0):
    import selenium.webdriver

    opts = selenium.webdriver.ChromeOptions()
    # headless Chrome on a display-less server has no WebGL unless software rendering is allowed
    for flag in ("--headless=new", "--enable-unsafe-swiftshader", "--use-angle=swiftshader",
                 "--window-size=1400,1000", "--hide-scrollbars"):
        opts.add_argument(flag)
    driver = selenium.webdriver.Chrome(options=opts)
    try:
        driver.get(viewer.get_viewer_url())
        for name, layers in VIEWS.items():
            with viewer.txn() as s:
                for layer in s.layers:
                    layer.visible = layer.name in layers
            time.sleep(wait_s)  # state reaches the page over the websocket, chunks load asynchronously
            driver.save_screenshot(str(outdir / f"{name}.png"))
            print("saved", rel(outdir / f"{name}.png"), flush=True)
    finally:
        driver.quit()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--container", default="liconn10f.zarr", help="relative to outputs/")
    ap.add_argument("--seg", required=True, help="segmentation OME group, e.g. outputs/final.zarr/segmentation_t0.50")
    ap.add_argument("--port", type=int, default=9123)
    ap.add_argument("--viewer-port", type=int, default=0, help="neuroglancer viewer port (0 = random)")
    ap.add_argument("--meshes", action="store_true",
                    help="serve segmentation + GT from memory so 3D meshes work (interactive use, ~20 GB RAM)")
    ap.add_argument("--top", type=int, default=40, help="with --meshes: pre-select the N largest segments in the GT box")
    ap.add_argument("--screenshots", action="store_true")
    ap.add_argument("--outdir", default=None, help="where state.json and screenshots go (default outputs/neuroglancer)")
    args = ap.parse_args()
    seg_group = str(Path(args.seg).resolve().relative_to(OUT))
    norm = zarr.open_array(str(OUT / args.container / "raw_8nm/s0"), mode="r").attrs["norm_bounds"]
    base = serve(args.port)
    neuroglancer.set_server_bind_address("127.0.0.1", bind_port=args.viewer_port)
    viewer = neuroglancer.Viewer(token="liconn" if args.viewer_port else None)  # fixed port -> stable URL
    viewer.set_state(build_state(f"{base}/data", args.container, seg_group, norm, meshes=args.meshes,
                                 layout="xy" if args.screenshots else ("xy-3d" if args.meshes else "4panel"),
                                 top=args.top if args.meshes else 0))
    outdir = Path(args.outdir) if args.outdir else OUT / "neuroglancer"
    outdir.mkdir(parents=True, exist_ok=True)
    if not args.meshes:  # in-memory sources only exist inside this process
        (outdir / "state.json").write_text(json.dumps(viewer.state.to_json(), indent=1))
    print(f"data: {base}/data/  viewer: {viewer.get_viewer_url()}\nstate: {rel(outdir / 'state.json')}", flush=True)
    if args.screenshots:
        screenshots(viewer, outdir)
    else:
        print("serving; Ctrl-C to stop", flush=True)
        try:
            while True:
                time.sleep(3600)
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
