"""Fault injection: do the blockwise steps survive killed workers and killed jobs, and is the result unchanged?
(RESULTS.md section 5, "Scaling", failure handling.)

inference  pipeline/02_predict.py --fast (the default, one process) on a 512^3-voxel sub-volume in the GT box (8
           blocks of 256^3): a reference run, a second uninterrupted run (is inference deterministic?), and a run
           whose whole process group is killed (SIGKILL) once 3 blocks are marked done, then started again with
           the same command. Checks that the restart processes only the unfinished blocks and that the
           affinities are bit-identical to the reference.
fragments  the default's fragment step (Volara ExtractFrags with per-block seeded noise + EdgeTables, 8 workers)
           on the same sub-volume (64 blocks of 128^3), then the graph mutex watershed: a reference run; a run in
           which ONE worker process is killed mid-run (does daisy reassign its block and finish, or hang? a hang is
           what cost 30 hours in this project); and a run whose whole job is killed and restarted. Checks the
           fragments and the segment partition (fragment -> segment table up to segment ids) against the reference.
Outputs: outputs/scaling/fault_injection.json (working data under outputs/scaling/fault/ deleted at the end).
Usage (after the pipeline): python studies/scaling/fault_injection.py inference|fragments
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import zarr

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
OUT = ROOT / "outputs/scaling"
F = OUT / "fault"
ROI = [432, 2912, 2912, 4096, 4096, 4096]  # nm: a 512^3-voxel cube inside the GT box
AFFS = ROOT / "outputs/liconn10f.zarr/affs/s0"
TIMEOUT = 600  # s; a run that has not finished by then counts as hung (an undisturbed run takes a few minutes)


def done_blocks(logdir: Path) -> int:
    """Blocks Volara has marked done: one chunk file per block in <task>-meta/blocks_done.zarr/c."""
    return sum(1 for m in logdir.glob("*-meta") for f in (m / "blocks_done.zarr/c").rglob("*") if f.is_file())


def children(pid: int) -> list[int]:
    out = subprocess.run(["ps", "-o", "pid=", "--ppid", str(pid)], capture_output=True, text=True).stdout.split()
    kids = [int(x) for x in out]
    return kids + [g for k in kids for g in children(k)]


def run_until(cmd, logdir: Path, kill_at: int | None, mode: str, env=None) -> dict:
    """Run cmd; with kill_at, kill the job ('job') or one worker ('worker') once kill_at blocks are done."""
    t0 = time.time()
    p = subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                         start_new_session=True, env={**os.environ, **(env or {})})
    info = {"killed": None}
    while p.poll() is None:
        if kill_at is not None and info["killed"] is None and done_blocks(logdir) >= kill_at:
            n = done_blocks(logdir)
            if mode == "job":
                os.killpg(p.pid, signal.SIGKILL)
                p.wait()
                info.update(killed="job", done_at_kill=n)
                break
            ps = subprocess.run(["ps", "-o", "pid=,pcpu=", "--ppid", str(p.pid)], capture_output=True,
                                text=True).stdout.split()
            workers = [(float(c), int(q)) for q, c in zip(ps[::2], ps[1::2])]
            if workers:
                victim = max(workers)[1]  # the busiest direct child: a daisy worker in the middle of a block
                os.kill(victim, signal.SIGKILL)
                info.update(killed="worker", done_at_kill=n, victim_pid=victim, processes_before=len(workers))
        if time.time() - t0 > TIMEOUT:
            os.killpg(p.pid, signal.SIGKILL)
            p.wait()
            info["hung"] = True
            break
        time.sleep(0.5)
    info.update(exit=p.returncode, seconds=time.time() - t0, done_after=done_blocks(logdir))
    return info


def inference():
    F.mkdir(parents=True, exist_ok=True)

    def cmd(out):
        return [sys.executable, "pipeline/02_predict.py", "--fast", "--roi", *map(str, ROI), "--out", str(out)]

    def paths(name):
        out = F / f"{name}.zarr"
        return out, F / f"{name}_volara_logs", F / f"{name}_predict_timing.jsonl"

    for n in ("ref", "rep", "kill"):
        for p in paths(n):
            shutil.rmtree(p, ignore_errors=True) if p.is_dir() else p.unlink(missing_ok=True)
    env = {"CUDA_VISIBLE_DEVICES": "0"}
    res = {}
    for n in ("ref", "rep"):
        out, logs, _ = paths(n)
        res[n] = run_until(cmd(out), logs, None, "job", env)
    out, logs, timing = paths("kill")
    res["kill"] = run_until(cmd(out), logs, 3, "job", env)
    res["kill"]["timing_rows_after_kill"] = sum(1 for _ in open(timing)) if timing.exists() else 0
    res["restart"] = run_until(cmd(out), logs, None, "job", env)
    res["restart"]["blocks_processed"] = sum(1 for _ in open(timing)) - res["kill"]["timing_rows_after_kill"]
    a = {n: zarr.open_array(str(paths(n)[0] / "affs/s0"), mode="r")[:] for n in ("ref", "rep", "kill")}
    res["blocks_total"] = 8
    res["rep_identical_to_ref"] = bool(np.array_equal(a["rep"], a["ref"]))
    res["killed_and_restarted_identical_to_ref"] = bool(np.array_equal(a["kill"], a["ref"]))
    res["fraction_differing_rep"] = float((a["rep"] != a["ref"]).mean())
    res["fraction_differing_restart"] = float((a["kill"] != a["ref"]).mean())
    save("inference", res)


def frag_run(out: Path, workers: int):
    """One fragment-step run (resumable): ExtractFrags + EdgeTables on ROI, then the graph mutex watershed."""
    from funlib.geometry import Coordinate, Roi
    from volara.datasets import Affs, Labels
    from volara.dbs import SQLite
    from volara.logging import set_log_basedir

    from liconn_seg.common import OFFSETS_ZYX
    from liconn_seg.postprocess.fragments import EdgeTables, graph_mws, load_tables
    from liconn_seg.postprocess.graph import SeededExtractFrags

    out.mkdir(parents=True, exist_ok=True)
    set_log_basedir(out / "logs")
    roi = Roi(ROI[:3], ROI[3:])
    bias = [0.0 if max(o) == 1 else -1.0 for o in OFFSETS_ZYX]
    bs, ctx = Coordinate(128, 128, 128), Coordinate(16, 16, 16)
    affs = Affs(store=AFFS)
    frags = Labels(store=out / "frags.zarr/fragments/s0")
    db = SQLite(path=out / "graph.db", edge_attrs={})
    extract = SeededExtractFrags(db=db, affs_data=affs, frags_data=frags, block_size=bs, context=ctx, bias=bias,
                                 noise_eps=0.001, remove_debris=100, roi=roi, num_workers=workers)
    tables = EdgeTables(affs_data=affs, frags_data=frags, out_dir=out / "edge_tables", block_size=bs, context=ctx,
                        roi=roi, num_workers=workers)
    (extract + tables).run_blockwise(multiprocessing=True)
    lut = graph_mws(load_tables(out / "edge_tables"))
    np.save(out / "lut.npy", lut[:, np.argsort(lut[0])])


def same_partition(a: np.ndarray, b: np.ndarray) -> bool:
    """Two fragment -> segment tables (2 x N, sorted by fragment) define the same partition, whatever the segment
    ids: graph_mws names a segment by a union-find representative, which depends on the order edge tables are read."""
    if a.shape != b.shape or not np.array_equal(a[0], b[0]):
        return False
    k = np.unique(np.stack([a[1], b[1]]), axis=1).shape[1]
    return k == len(np.unique(a[1])) == len(np.unique(b[1]))


def compare_fragments(res: dict):
    ref_f = zarr.open_array(str(F / "frag_ref/frags.zarr/fragments/s0"), mode="r")[:]
    ref_l = np.load(F / "frag_ref/lut.npy")
    for n, key in (("frag_worker", "worker_kill"), ("frag_job", "job_restart")):
        ok = (F / n / "lut.npy").exists()
        res[key]["finished"] = ok
        if ok:
            f = zarr.open_array(str(F / n / "frags.zarr/fragments/s0"), mode="r")[:]
            lut = np.load(F / n / "lut.npy")
            res[key]["fragments_identical"] = bool(np.array_equal(f, ref_f))
            res[key]["segment_ids_identical"] = bool(lut.shape == ref_l.shape and np.array_equal(lut, ref_l))
            res[key]["partition_identical"] = same_partition(ref_l, lut)
            res[key].pop("lut_identical", None)
    res["segments"] = int(len(np.unique(ref_l[1])))


def fragments():
    F.mkdir(parents=True, exist_ok=True)

    def cmd(out):
        return [sys.executable, __file__, "_frag_run", "--out", str(out)]

    res = {}
    for n in ("frag_ref", "frag_worker", "frag_job"):
        shutil.rmtree(F / n, ignore_errors=True)
    res["ref"] = run_until(cmd(F / "frag_ref"), F / "frag_ref/logs", None, "job")
    res["worker_kill"] = run_until(cmd(F / "frag_worker"), F / "frag_worker/logs", 16, "worker")
    res["job_kill"] = run_until(cmd(F / "frag_job"), F / "frag_job/logs", 24, "job")
    res["job_restart"] = run_until(cmd(F / "frag_job"), F / "frag_job/logs", None, "job")
    res["blocks_total"] = "64 ExtractFrags + 64 EdgeTables"
    compare_fragments(res)
    save("fragments", res)


def save(part: str, res: dict):
    path = OUT / "fault_injection.json"
    allres = json.loads(path.read_text()) if path.exists() else {"protocol": __doc__.split("Outputs")[0].strip()}
    allres[part] = res
    path.write_text(json.dumps(allres, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["inference", "fragments", "recheck", "_frag_run", "clean"])
    ap.add_argument("--out", default=None)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    if a.cmd == "_frag_run":
        frag_run(Path(a.out), a.workers)
    elif a.cmd == "recheck":  # redo the fragment comparisons from the saved runs
        r = json.loads((OUT / "fault_injection.json").read_text())["fragments"]
        compare_fragments(r)
        save("fragments", r)
    elif a.cmd == "clean":
        shutil.rmtree(F, ignore_errors=True)
    else:
        {"inference": inference, "fragments": fragments}[a.cmd]()
