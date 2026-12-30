"""Step 5b: a neuroglancer saved-state link that opens anywhere (the view of step 5, served from a public dataset).

pipeline/05_view.py serves the outputs from this machine, so its link works only here while it runs. This script
  package  copies what the view needs into outputs/view_package/ (OME-Zarr 0.5, zarr v3, chunks of 128^3):
           consensus10f.zarr/segmentation (the default segmentation), liconn10f.zarr/affs_short (the three
           short-range affinity channels of affs/s0; the long-range ones are not shown) and liconn10f.zarr/gt_8nm;
           the raw is not copied: the link reads the native raw from the original dataset (ai-hhmi/mouse_cortex,
           pinned commit), which neuroglancer can fetch from Hugging Face directly;
  meshes   3D surface meshes for the reconstructed neurons (zmesh marching cubes, simplified), in neuroglancer's
           legacy precomputed mesh format next to the volumes: every segment of the whole volume at 16 nm
           (consensus10f.zarr/segmentation_meshes) and every GT object, also at 16 nm (liconn10f.zarr/gt_8nm_meshes); zarr
           segmentations carry no meshes, so without these the 3D panel shows only slice planes;
  upload   uploads the package to a public Hugging Face dataset (default <your user>/liconn-segmentation-view; needs
           a Hugging Face login with write access) and pins the link to the uploaded commit;
  link     builds three saved states and writes each into the URL of the public neuroglancer app:
           2D review (the step-5 layers in four panels; raw and segmentation shown, affinities and GT one click
           away; double-clicking a segment adds its mesh), 3D reconstruction in the GT box (the TOP largest GT
           objects and their best-overlapping predicted segments as meshes, pair by pair in one colour, prediction
           and GT side by side with one camera) and 3D reconstruction of the whole volume (the TOP_WHOLE largest
           predicted neurons as meshes, with the GT box outlined). Writes outputs/neuroglancer/public_state_{kind}.json,
           public_link_{kind}.txt and a headless-Chrome screenshot of each link (public_link_{kind}.png) as a check
           that the data load, for kind in 2d, 3d, 3d_full.
  gif      a turntable GIF of the whole-volume 3D view for the README (docs/teaser.gif), rendered locally from the
           packaged meshes in headless Chrome.
Usage: python pipeline/05_publish_view.py all [--repo user/name]   (or package | meshes | upload | link | gif)
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
import urllib.parse
from pathlib import Path

import numpy as np
import zarr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "pipeline"))
from liconn_seg.common import rel, write_ome_group  # noqa: E402

OUT = ROOT / "outputs"
PKG = OUT / "view_package"
NG = OUT / "neuroglancer"
APP = "https://neuroglancer-demo.appspot.com"
SOURCE_REPO, SOURCE_REV = "ai-hhmi/mouse_cortex", "feb3423904de67b09a991bef54ed1031df07b36b"
RAW = f"zarr3://https://huggingface.co/datasets/{SOURCE_REPO}/resolve/{SOURCE_REV}/ExM_Mouse_Cortex.zarr/raw/"

CARD = """---
license: cc-by-4.0
tags: [connectomics, neuron-segmentation, expansion-microscopy, neuroglancer, ome-zarr]
---
# LICONN mouse cortex: neuron segmentation outputs

Outputs of a neuron-segmentation pipeline on the LICONN expansion-microscopy mouse-cortex volume, per step of the
pipeline, and the data for viewing them in neuroglancer. The layout mirrors the pipeline's `outputs/` folder. OME-Zarr 0.5 (zarr v3), axes z, y, x in nm, 8 nm isotropic grid, chunks of 128^3.

| Path | Contents |
|---|---|
| `consensus10f.zarr/segmentation` | Neuron segmentation (uint64): fragment-graph mutex watershed on two block layouts, combined by FFN's split consensus; segments under 20,000 voxels removed |
| `liconn10f.zarr/affs` | Step 1: predicted affinities, all six channels (uint8, offsets (z, y, x) (0,0,1), (0,1,0), (1,0,0), (0,0,10), (0,10,0), (10,0,0); value = round(255 sigmoid(0.2 logit))), with provenance and throughput in the metadata |
| `liconn10f_predict_throughput.json` | Step 1: inference throughput (compute only, and with I/O) |
| `consensus10f_final.json`, `consensus10f_scores.json` | Step 2: provenance of the segmentation (steps, parameters, timings) and its GT-box scores |
| `evaluation/consensus10f.json` | Step 3: whole-GT-box scores: VOI, ARAND, ARI, PQ (metrics.py), filled VOI, skeleton ERL and merged pairs |
| `liconn10f.zarr/affs_short` | Predicted short-range affinities (uint8, 3 channels: neighbour along x, y, z; value = round(255 sigmoid(0.2 logit))) |
| `liconn10f.zarr/gt_8nm` | The dataset's ground-truth labels, resampled to 8 nm for viewing |
| `consensus10f.zarr/segmentation_meshes`, `segmentation_meshes_gtbox`, `liconn10f.zarr/gt_8nm_meshes` | 3D surface meshes (neuroglancer legacy precomputed format, 16 nm) of every segment (whole, and cut to the GT box) and every GT object |
| `state_2d.json`, `state_3d.json` | Neuroglancer states (2D review; 3D reconstruction, prediction next to GT); the raw is read from the source dataset |

Open in neuroglancer: {link_md}

Source data: [{source_repo}](https://huggingface.co/datasets/{source_repo}) (CC-BY-4.0), LICONN, Tavakoli et al.,
Nature 2025. Affinities predicted with [ai-hhmi/lmd-vitl-p8-affinity-lvd](https://huggingface.co/ai-hhmi/lmd-vitl-p8-affinity-lvd),
a derivative of Meta's DINOv3 (DINOv3 License).
"""


def relative_metadata(top: Path) -> int:
    """Rewrite absolute repository paths in metadata (zarr.json attributes, *.json results) under `top` as paths
    relative to the repository root; files are replaced, not edited in place, so hard links elsewhere are untouched."""
    import os
    prefix, n = str(ROOT) + "/", 0

    def fix(v):
        if isinstance(v, str):
            return v.replace(prefix, "")
        if isinstance(v, list):
            return [fix(x) for x in v]
        if isinstance(v, dict):
            return {k: fix(x) for k, x in v.items()}
        return v

    for f in list(top.rglob("zarr.json")) + list(top.rglob("*.json")):
        if not f.is_file() or prefix not in f.read_text(errors="ignore"):
            continue
        d = fix(json.loads(f.read_text()))
        tmp = f.with_name(f.name + ".tmp")
        tmp.write_text(json.dumps(d, indent=1))
        os.replace(tmp, f)
        n += 1
    return n


DELIVERABLES = ["liconn10f_predict_throughput.json", "consensus10f_final.json", "consensus10f_scores.json",
                "evaluation/consensus10f.json"]  # step 1 throughput, step 2 provenance + scores, step 3 scores


def package():
    print(f"metadata made repository-relative in {relative_metadata(OUT)} files under {rel(OUT)}", flush=True)
    for part in ("consensus10f.zarr/segmentation", "liconn10f.zarr/gt_8nm", "liconn10f.zarr/affs",
                 "liconn10f.zarr/affs_short", *DELIVERABLES):  # rebuilt below; meshes (step `meshes`) are kept
        q = PKG / part
        shutil.rmtree(q, ignore_errors=True) if q.is_dir() else q.unlink(missing_ok=True)
    shutil.copytree(OUT / "consensus10f.zarr/segmentation", PKG / "consensus10f.zarr/segmentation")
    shutil.copytree(OUT / "liconn10f.zarr/gt_8nm", PKG / "liconn10f.zarr/gt_8nm")
    for g in ("consensus10f.zarr", "liconn10f.zarr"):
        zarr.open_group(str(PKG / g), mode="a")  # group metadata at the container root
    src = zarr.open_array(str(OUT / "liconn10f.zarr/affs/s0"), mode="r")
    dst = zarr.create_array(str(PKG / "liconn10f.zarr/affs_short/s0"), shape=(3, *src.shape[1:]),
                            chunks=(3, 128, 128, 128), dtype=np.uint8)
    for z in range(0, src.shape[1], 128):
        dst[:, z:z + 128] = src[0:3, z:z + 128]
    attrs = dict(src.attrs)
    dst.attrs.update({k: attrs[k] for k in ("offset", "voxel_size") if k in attrs})
    vs, off = attrs.get("voxel_size", [8, 8, 8]), attrs.get("offset", [0, 0, 0])
    write_ome_group(PKG / "liconn10f.zarr/affs_short", vs, off, channel_axis=True,
                    extra={"source": "liconn10f.zarr/affs/s0, channels 0-2 (short-range, offsets x, y, z by 1 voxel)"})
    # the per-step deliverables of task.md: full affinities (all six channels) with their metadata, throughput,
    # provenance and scores; chunks hard-linked (same disk), so the package costs no extra space
    import os
    shutil.copytree(OUT / "liconn10f.zarr/affs", PKG / "liconn10f.zarr/affs", copy_function=os.link)
    for f in DELIVERABLES:
        (PKG / f).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(OUT / f, PKG / f)
    relative_metadata(PKG)
    n = sum(1 for _ in PKG.rglob("*") if _.is_file())
    b = sum(f.stat().st_size for f in PKG.rglob("*") if f.is_file())
    print(f"package {rel(PKG)}: {n} files, {b / 1e9:.2f} GB", flush=True)


TOP = 40  # GT objects (and their matched predicted neurons) the 3D link opens with: the largest in the GT box
TOP_WHOLE = 300  # predicted neurons the whole-volume 3D link opens with: the largest in the volume
GT_BOX_8NM = (slice(54, 659), slice(364, 966), slice(364, 966))  # gt_8nm/s0 on the 8 nm grid


def write_meshes(labels_zyx: np.ndarray, voxel_nm, offset_nm_zyx, out_dir: Path, max_error: float) -> int:
    """One simplified surface mesh per label, neuroglancer legacy precomputed format (info, '<id>:0' manifest,
    '<id>:0:0' fragment), vertices in nm in x, y, z order, ids as in the volume."""
    import fastremap
    import zmesh

    shutil.rmtree(out_dir, ignore_errors=True)
    out_dir.mkdir(parents=True)
    (out_dir / "info").write_text(json.dumps({"@type": "neuroglancer_legacy_mesh"}))
    lab, remap = fastremap.renumber(labels_zyx, in_place=False)
    back = {int(v): int(k) for k, v in remap.items()}
    mesher = zmesh.Mesher(tuple(float(v) for v in voxel_nm[::-1]))
    mesher.mesh(np.asfortranarray(lab.astype(np.uint32).T), close=True)  # zmesh axes: x, y, z
    off = np.asarray(offset_nm_zyx[::-1], dtype=np.float32)
    n = 0
    for i in mesher.ids():
        if i == 0:
            continue
        m = mesher.get(i, normals=False, reduction_factor=10, max_error=max_error)
        mesher.erase(i)
        m.vertices = (m.vertices + off).astype(np.float32)
        sid = back[int(i)]
        (out_dir / f"{sid}:0:0").write_bytes(m.to_precomputed())
        (out_dir / f"{sid}:0").write_text(json.dumps({"fragments": [f"{sid}:0:0"]}))
        n += 1
    return n


def meshes(parts=("segmentation", "gt")):
    """Both at 16 nm (every 2nd voxel of the 8 nm labels), simplified to <= 40 nm deviation."""
    t0 = time.time()
    if "segmentation" in parts:
        seg = np.asarray(zarr.open_array(str(OUT / "consensus10f.zarr/segmentation/s0"), mode="r")[::2, ::2, ::2])
        n = write_meshes(seg, (16, 16, 16), (0, 0, 0), PKG / "consensus10f.zarr/segmentation_meshes", max_error=40)
        print(f"segmentation meshes: {n} segments, {time.time() - t0:.0f} s", flush=True)
        del seg
    if "segmentation" in parts or "segmentation_box" in parts:  # the same segments cut to the GT box, for the 3D
        gt = zarr.open_array(str(OUT / "liconn10f.zarr/gt_8nm/s0"), mode="r")  # comparison with the GT, which
        box = np.asarray(zarr.open_array(str(OUT / "consensus10f.zarr/segmentation/s0"), mode="r")[GT_BOX_8NM])
        n = write_meshes(box[::2, ::2, ::2], (16, 16, 16), gt.attrs["offset"],  # exists only in the box
                         PKG / "consensus10f.zarr/segmentation_meshes_gtbox", max_error=40)
        print(f"segmentation meshes in the GT box: {n} segments, {time.time() - t0:.0f} s", flush=True)
    if "gt" in parts:
        gt = zarr.open_array(str(OUT / "liconn10f.zarr/gt_8nm/s0"), mode="r")
        n = write_meshes(np.asarray(gt[::2, ::2, ::2]), (16, 16, 16), gt.attrs["offset"],
                         PKG / "liconn10f.zarr/gt_8nm_meshes", max_error=40)
        print(f"GT meshes: {n} objects, {time.time() - t0:.0f} s", flush=True)


def state_2d(base: str) -> dict:
    """2D review: the step-5 layers (raw, affinities, segmentation, GT) in four panels; every segment shown, and a
    double-click on one adds its 3D mesh."""
    from importlib import import_module
    view = import_module("05_view")
    norm = zarr.open_array(str(OUT / "liconn10f.zarr/raw_8nm/s0"), mode="r").attrs["norm_bounds"]
    st = view.build_state(base, "liconn10f.zarr", "consensus10f.zarr/segmentation", norm, layout="4panel",
                          raw_source=RAW, affs_name="affs_short").to_json()
    meshes = {"segmentation": "consensus10f.zarr/segmentation_meshes", "ground truth (8 nm)": "liconn10f.zarr/gt_8nm_meshes"}
    for layer in st["layers"]:
        if layer["name"] in meshes and (PKG / meshes[layer["name"]]).exists():
            src = layer["source"] if isinstance(layer["source"], list) else [layer["source"]]
            layer["source"] = src + [f"precomputed://{base}/{meshes[layer['name']]}"]
    return st


def state_3d(base: str) -> dict:
    """3D reconstruction: the TOP largest GT objects (right) and, for each, the predicted segment overlapping it
    most (left), as meshes, each pair in one colour, two 3D panels with one camera (as pipeline/05_view_3d.py). A
    predicted segment shared by two GT objects keeps its first colour, so merges show as one colour on the left and
    two on the right; splits show as a GT object only partly covered on the left."""
    import colorsys
    from importlib import import_module

    import neuroglancer
    v3 = import_module("05_view_3d")
    seg, gt, _ = v3.crop_to_gt(OUT / "consensus10f.zarr/segmentation/s0", OUT / "liconn10f.zarr/gt_8nm/s0")
    pairs = v3.match_largest(seg, gt, TOP)
    col_gt, col_pred = {}, {}
    for i, (g, pr) in enumerate(pairs):
        r, gg, b = colorsys.hsv_to_rgb(i / len(pairs), 0.75, 0.95)
        c = "#{:02x}{:02x}{:02x}".format(int(r * 255), int(gg * 255), int(b * 255))
        col_gt[g] = c
        col_pred.setdefault(pr, c)
    s = neuroglancer.ViewerState()
    s.dimensions = neuroglancer.CoordinateSpace(names=["z", "y", "x"], units="nm", scales=[8, 8, 8])
    s.layers["prediction"] = neuroglancer.SegmentationLayer(
        source=[f"zarr3://{base}/consensus10f.zarr/segmentation/",
                f"precomputed://{base}/consensus10f.zarr/segmentation_meshes_gtbox"],  # cut to the GT box, like the GT
        segments=sorted(col_pred), segment_colors=col_pred)
    s.layers["ground truth"] = neuroglancer.SegmentationLayer(
        source=[f"zarr3://{base}/liconn10f.zarr/gt_8nm/", f"precomputed://{base}/liconn10f.zarr/gt_8nm_meshes"],
        segments=sorted(col_gt), segment_colors=col_gt)
    s.layout = neuroglancer.row_layout([neuroglancer.LayerGroupViewer(layers=["prediction"], layout="3d"),
                                        neuroglancer.LayerGroupViewer(layers=["ground truth"], layout="3d")])
    s.show_slices = False
    s.show_default_annotations = False
    s.position = [432 / 8 + 605 / 2, 2912 / 8 + 602 / 2, 2912 / 8 + 602 / 2]  # centre of the GT box (voxels)
    s.projection_scale = 1000
    s.projection_orientation = [0.30, 0.35, 0.10, 0.88]
    return s.to_json()


def largest_segments(store: Path, n: int) -> list[int]:
    """The n largest nonzero labels of a segmentation, by voxel count over the whole array."""
    import fastremap
    a = zarr.open_array(str(store), mode="r")
    counts: dict[int, int] = {}
    for z0 in range(0, a.shape[0], 64):
        u, c = fastremap.unique(np.asarray(a[z0:z0 + 64]), return_counts=True)
        for k, m in zip(u.tolist(), c.tolist()):
            if k:
                counts[k] = counts.get(k, 0) + m
    return sorted(sorted(counts, key=counts.get, reverse=True)[:n])


def state_3d_full(base: str) -> dict:
    """3D reconstruction of the whole volume: the TOP_WHOLE largest predicted neurons as meshes (neuroglancer's own
    colour per segment), one 3D panel, with the GT box drawn as an outline. No GT comparison: GT exists only in the
    box (the 3d link shows that)."""
    import neuroglancer
    seg = OUT / "consensus10f.zarr/segmentation/s0"
    shape = zarr.open_array(str(seg), mode="r").shape
    s = neuroglancer.ViewerState()
    s.dimensions = neuroglancer.CoordinateSpace(names=["z", "y", "x"], units="nm", scales=[8, 8, 8])
    s.layers["prediction (whole volume)"] = neuroglancer.SegmentationLayer(
        source=[f"zarr3://{base}/consensus10f.zarr/segmentation/",
                f"precomputed://{base}/consensus10f.zarr/segmentation_meshes"],
        segments=largest_segments(seg, TOP_WHOLE))
    box = neuroglancer.LocalAnnotationLayer(dimensions=s.dimensions, annotation_color="#ffffff")
    box.annotations.append(neuroglancer.AxisAlignedBoundingBoxAnnotation(
        id="gt_box", point_a=[sl.start for sl in GT_BOX_8NM], point_b=[sl.stop for sl in GT_BOX_8NM]))
    s.layers["GT box"] = box
    s.layout = "3d"
    s.show_slices = False
    s.show_default_annotations = False
    s.position = [n / 2 for n in shape]  # centre of the volume (voxels)
    s.projection_scale = 2100
    s.projection_orientation = [0.30, 0.35, 0.10, 0.88]
    return s.to_json()


def upload(repo: str) -> str:
    """Upload the package as one commit of a public dataset; the links pin that commit."""
    from huggingface_hub import HfApi
    api = HfApi()
    api.create_repo(repo, repo_type="dataset", private=False, exist_ok=True)
    (PKG / "README.md").write_text(CARD.format(link_md="see `state_2d.json`, `state_3d.json` and `state_3d_full.json`",
                                               source_repo=SOURCE_REPO))
    api.upload_folder(folder_path=str(PKG), repo_id=repo, repo_type="dataset",
                      commit_message="Pipeline outputs (affinities, segmentation, scores) and viewing data")
    # one commit: no earlier metadata stays in the history; the links are rebuilt on this commit
    api.super_squash_history(repo_id=repo, repo_type="dataset", commit_message="LICONN segmentation outputs")
    sha = api.repo_info(repo, repo_type="dataset").sha
    NG.mkdir(parents=True, exist_ok=True)
    (NG / "public_repo.json").write_text(json.dumps({"repo": repo, "revision": sha}, indent=1))
    print(f"uploaded to https://huggingface.co/datasets/{repo} at {sha}", flush=True)
    return sha


def link(repo: str):
    from huggingface_hub import HfApi
    meta = json.loads((NG / "public_repo.json").read_text())
    base = f"https://huggingface.co/datasets/{meta['repo']}/resolve/{meta['revision']}"
    NG.mkdir(parents=True, exist_ok=True)
    api, urls = HfApi(), {}
    for kind, st in (("2d", state_2d(base)), ("3d", state_3d(base)), ("3d_full", state_3d_full(base))):
        url = f"{APP}/#!" + urllib.parse.quote(json.dumps(st, separators=(",", ":")), safe="")
        urls[kind] = url
        (NG / f"public_state_{kind}.json").write_text(json.dumps(st, indent=1))
        (NG / f"public_link_{kind}.txt").write_text(url + "\n")
        print(f"{kind} link: {len(url)} characters, in {rel(NG / f'public_link_{kind}.txt')}", flush=True)
        # the state next to the data (the data commit stays the one the link pins)
        api.upload_file(path_or_fileobj=json.dumps(st, indent=1).encode(), path_in_repo=f"state_{kind}.json",
                        repo_id=meta["repo"], repo_type="dataset", commit_message=f"Neuroglancer state ({kind})")
    links = (f"[2D review]({urls['2d']}), [3D reconstruction in the GT box]({urls['3d']}), "
             f"[3D reconstruction of the whole volume]({urls['3d_full']})")
    api.upload_file(path_or_fileobj=CARD.format(link_md=links, source_repo=SOURCE_REPO).encode(), path_in_repo="README.md",
                    repo_id=meta["repo"], repo_type="dataset", commit_message="Dataset card with the neuroglancer links")
    for kind, url in urls.items():
        screenshot(url, NG / f"public_link_{kind}.png")


def screenshot(url: str, path: Path, wait_s: float = 120.0):
    import selenium.webdriver
    opts = selenium.webdriver.ChromeOptions()
    for flag in ("--headless=new", "--enable-unsafe-swiftshader", "--use-angle=swiftshader",
                 "--window-size=1600,1000", "--hide-scrollbars"):
        opts.add_argument(flag)
    driver = selenium.webdriver.Chrome(options=opts)
    try:
        driver.get(url)
        time.sleep(wait_s)  # chunks stream from Hugging Face
        driver.save_screenshot(str(path))
        print("saved", rel(path), flush=True)
    finally:
        driver.quit()


def teaser_gif(out: Path = ROOT / "docs/teaser.gif", frames: int = 36, size=(900, 640), load_s: float = 90.0):
    """A turntable GIF of the whole-volume 3D view (state_3d_full) for the README. The packaged meshes are served
    from this machine, a neuroglancer viewer controlled from Python rotates the camera, headless Chrome renders each
    frame, and the frames become one looping GIF."""
    import functools
    import http.server
    import io
    import math
    import threading

    import neuroglancer
    import selenium.webdriver
    from PIL import Image

    class Handler(http.server.SimpleHTTPRequestHandler):
        def end_headers(self):
            self.send_header("Access-Control-Allow-Origin", "*")
            super().end_headers()

        def log_message(self, *args):
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0),
                                             functools.partial(Handler, directory=str(PKG)))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_address[1]}"
    st = neuroglancer.ViewerState(state_3d_full(base))
    st.projection_scale = 2600  # a little wider than the link, so the volume never touches the frame
    st.show_axis_lines = False
    q0 = np.array(st.projection_orientation, float)  # x, y, z, w

    def qmul(a, b):  # Hamilton product, quaternions as (x, y, z, w)
        ax, ay, az, aw = a
        bx, by, bz, bw = b
        return np.array([aw * bx + ax * bw + ay * bz - az * by, aw * by - ax * bz + ay * bw + az * bx,
                         aw * bz + ax * by - ay * bx + az * bw, aw * bw - ax * bx - ay * by - az * bz])

    neuroglancer.set_server_bind_address("127.0.0.1")
    viewer = neuroglancer.Viewer()
    viewer.set_state(st)
    with viewer.config_state.txn() as c:
        c.show_ui_controls = False
        c.show_panel_borders = False
    opts = selenium.webdriver.ChromeOptions()
    for flag in ("--headless=new", "--enable-unsafe-swiftshader", "--use-angle=swiftshader",
                 f"--window-size={size[0]},{size[1]}", "--hide-scrollbars"):
        opts.add_argument(flag)
    driver = selenium.webdriver.Chrome(options=opts)
    images = []
    try:
        driver.get(viewer.get_viewer_url())
        time.sleep(load_s)  # meshes load
        for i in range(frames):
            a = 2 * math.pi * i / frames  # turntable: rotate about the view's vertical axis
            q = qmul(np.array([0.0, math.sin(a / 2), 0.0, math.cos(a / 2)]), q0)
            with viewer.txn() as s:
                s.projection_orientation = list(q / np.linalg.norm(q))
            time.sleep(2.0)
            images.append(Image.open(io.BytesIO(driver.get_screenshot_as_png())).convert("RGB"))
            print(f"frame {i + 1}/{frames}", flush=True)
    finally:
        driver.quit()
        server.shutdown()
    out.parent.mkdir(parents=True, exist_ok=True)
    arrs = [np.asarray(im).copy() for im in images]
    for a in arrs:  # blank the panel's corner widgets (axis legend, maximize button)
        a[:80, :40] = 0
        a[:50, -50:] = 0
    lit = np.any(np.stack([a.max(axis=2) > 20 for a in arrs]), axis=0)  # union of the volume over all frames
    ys, xs = np.nonzero(lit)
    pad = 12
    box = (max(xs.min() - pad, 0), max(ys.min() - pad, 0), min(xs.max() + pad, size[0]), min(ys.max() + pad, size[1]))
    crops = [Image.fromarray(a).crop(box) for a in arrs]
    scale = 480 / crops[0].height
    small = [c.resize((round(c.width * scale), 480), Image.LANCZOS).quantize(colors=128) for c in crops]
    small[0].save(out, save_all=True, append_images=small[1:], duration=120, loop=0, optimize=True)
    print(f"saved {rel(out)}: {len(small)} frames, {out.stat().st_size / 1e6:.1f} MB", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["package", "meshes", "upload", "link", "all", "gif"])
    ap.add_argument("--parts", nargs="+", default=["segmentation", "gt"],
                    help="meshes: segmentation (whole volume + GT box), segmentation_box, gt")
    ap.add_argument("--repo", default=None, help="Hugging Face dataset id (default: <logged-in user>/liconn-segmentation-view)")
    a = ap.parse_args()
    if a.repo is None and a.cmd in ("upload", "all"):
        from huggingface_hub import HfApi
        a.repo = f"{HfApi().whoami()['name']}/liconn-segmentation-view"
    if a.cmd in ("package", "all"):
        package()
    if a.cmd in ("meshes", "all"):
        meshes(a.parts)
    if a.cmd in ("upload", "all"):
        upload(a.repo)
    if a.cmd in ("link", "all"):
        link(a.repo)
    if a.cmd == "gif":
        teaser_gif()
