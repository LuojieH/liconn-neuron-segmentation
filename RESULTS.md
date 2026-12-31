**Author:** Luojie Huang

## Summary

Connectome segmentation of the LICONN [1] mouse-cortex volume (`ai-hhmi/mouse_cortex`) with the pretrained `ai-hhmi/lmd-vitl-p8-affinity-lvd` model (a 3D DINOv3 vision transformer encoder with a UNETR decoder). As requested, Volara runs the blockwise inference and post-processing. 

**Hardware**: one NVIDIA RTX A5500 (24 GB), a 32-core CPU, and 251 GB of RAM.

All scores are on the whole annotated region (~295 objects) on its native grid, with segmentations sampled onto it by nearest neighbor. The first four columns in each table are the metrics provided by `metrics.py`. The last three are supplementary: *filled VOI* (the same VOI after every unlabeled voxel takes its nearest label, one background policy for every method, section 2), *ERL* [2] and *merged GT pairs* (both from GT skeletons [3]).

**Pipeline** (`pipeline/`, ~65 min for the whole volume)

1. **`01_preprocess.py`: pre-processing** (~1 min)
   - The voxel size is rounded once from 25 × 9.9993 × 9.9993 nm to 25 × 10 × 10 nm.
   - The raw volume (277 × 1064 × 1064 voxels) is Fourier-resampled to the model's 8 nm isotropic grid
     (865 × 1330 × 1330 voxels).
   - The intensity window (0.1st / 99.9th percentiles) is stored for the prediction step.
   - *Output*: `outputs/liconn10f.zarr` (`native/`, `raw_8nm`, and `gt_8nm` for viewing).
2. **`02_predict.py --fast`: blockwise inference with Volara** (26 min)
   - The volume is processed as 847 windows of 256³, grouped into 144 Volara blocks of up to 8 windows.
   - Each window keeps its central 128³, so neighboring windows overlap by 128 voxels per axis (64 voxels of context
     per side), while the kept outputs tile the volume without overlap.
   - Inference runs in bf16 at 1.01 Mvox/s including I/O.
   - *Output*: 6 affinity channels (+1 and +10 voxels along z, y and x) in `outputs/liconn10f.zarr/affs`, with metadata.
3. **`03_postprocess.py`: post-processing with Volara** (39 min)
   - Per block layout: fragments (Volara `ExtractFrags`, mutex watershed [4] in 128³ blocks) → edge tables →
     cross-block graph mutex watershed → segments under 20,000 voxels removed (Volara `Relabel`).
   - Run on **two block layouts** (the second shifted by 64 voxels) and combine with **FFN's split consensus** [2].
   - *Output*: `outputs/consensus10f.zarr/segmentation`, with metadata.
4. **`04_evaluate.py --skeletons`: scoring** on the whole GT region (under 1 min)
   - `metrics.py` (VOI, ARAND, ARI, PQ), filled VOI, ERL and merged GT pairs.
   - *Output*: `outputs/evaluation/consensus10f.json`.
5. **`05_view.py`, `05_view_3d.py`, `05_publish_view.py`: neuroglancer views**
   - A local view of raw, affinities, and segmentation, and a local 3D view of prediction vs GT.

**Evaluation**

- Task metrics: **VOI 2.104** (split 1.12, merge 0.99), **ARAND 0.206**, **ARI 0.764**, **PQ 0.428**.
- Skeleton metrics: ERL 2.05 µm, 327 merged GT pairs.

**Key findings**

1. **The input resampling matters before any post-processing.**
   - Linear 10 → 8 nm interpolation makes the noise level vary periodically with position (period 5 voxels), and the watershed cuts along that pattern.
   - Band-limited (Fourier) resampling removes the pattern and reduces merged pairs in every setting tested (−6 to −11%). In the final pipeline, it also gives VOI −0.22 and ERL +23%, almost all from the merge part of VOI. In two other settings, the VOI change is small.
2. **Most false merges are already in the affinities.**
   - Even the exact, block-free mutex watershed leaves 332 merged pairs, so post-processing can trade merges for splits but not remove them.
3. **Blockwise processing costs accuracy where blocks are joined. A two-layout consensus recovers most of it.**
   - A single layout makes merges that depend on where the block faces fall. The consensus cuts a segment wherever either layout cut it, so a merge survives only if both layouts make it: merged pairs fall from 574 to 327.
   - It has the best filled VOI and ERL of all methods tested, including LSD [5], abiss [6], and multicut [7].
4. **The provided task metrics reward labeling every voxel.**
   - Methods that leave no gaps score best on `metrics.py` (abiss: VOI 1.447 vs our 2.104), although they make about twice as many merges. `metrics.py` ignores GT-background voxels, so labeling the space between cells is free, and it scores every gap inside a neuron as one giant merge.
   - Section 3 explains this and proposes background-aware metrics alongside skeleton metrics.

**View**

- Public links to a 2D review and to 3D reconstructions of the GT box and of the whole volume, served from the Hugging Face dataset [LHuang924/liconn-segmentation-view](https://huggingface.co/datasets/LHuang924/liconn-segmentation-view).
- Details in section 4.

## 1. Inference

**Pre-processing decisions**

1. **Voxel size rounded once.** The declared 25 × 9.9993 × 9.9993 nm is rounded to 25 × 10 × 10 nm, which funlib (Volara's array layer) would otherwise truncate to 25 × 9 × 9, a 10% error. The rounding moves positions by ≤ 0.73 nm and changes no GT voxel (`pipeline/01_preprocess.py`).
2. **One intensity window.** Intensities are clipped to the volume's 0.1st / 99.9th percentiles (190, 605), the model card's rule, with one window for the whole volume.
3. **Band-limited resampling to 8 nm.** Resampling is Fourier-based, not linear. Linear 10 → 8 nm interpolation makes the noise level vary 2.75× with position (period 5 voxels in y and x). The model copies it into its affinities, and the watershed cuts along it. 30% of straight cuts inside neurons fall on one of the five positions in the period, against 20% for Fourier. With everything else equal, Fourier resampling gave VOI 2.394 → 2.174 (merge part 1.32 → 1.10, split part unchanged), PQ 0.414 → 0.424, ERL 1.56 → 1.92 µm and merged pairs 608 → 574. With a Gaussian-smoothed processing order, VOI changed only 2.43 → 2.41 and ERL 1.51 → 1.47, while merged pairs still fell 810 → 723.

**Blockwise inference** (`pipeline/02_predict.py`, `liconn_seg/inference.py`): 256³ windows with the central 128³ kept (64 voxels of context), mirror padding at the volume faces, bf16.

| | Plain | Fast (`--fast`, default) |
|---|---|---|
| Configuration | one Volara block per 128³ window | 256³ blocks (8 windows) read once, normalized on the GPU, 2 windows per pass, `torch.compile`, one write per block |
| Whole volume (1.53 Gvox at 8 nm) | 45 min | **26 min** |
| Throughput, compute only | 0.74 Mvox/s | **1.05 Mvox/s** |
| Throughput, with I/O | 0.57 Mvox/s | **1.01 Mvox/s** |

The model is compute-bound (~125 TFLOPs per window at ~60 TFLOP/s, near the A5500's bf16 peak). Output: uint8 affinities in six channels (offsets +1 and +10 per axis), encoded as `round(255 · sigmoid(0.2 · logit))` (the model card's encoding). The OME-Zarr metadata records the model, offsets, encoding, normalization, tiling, throughput, and git commit. Keeping 64 voxels of context matters (32 voxels cost +0.30 VOI). Shifting the tiles does not change measurable error at the tile faces (section 6).

## 2. Affinity-to-segmentation post-processing

**The final pipeline** (`pipeline/03_postprocess.py`, `liconn_seg/postprocess/consensus.py`, Volara):

1. **Fragments** — Volara `ExtractFrags`: mutex watershed in 128³ blocks with 16 voxels of context. Short-range edges
   attract with the affinity a; long-range edges repel with 1 − a (the priorities of [mia-evals](https://github.com/AI-HHMI/mia-evals)). Tie-breaking noise is seeded per block, and specks under 100 voxels are dropped.
2. **Edge tables** — per fragment pair, sums and counts of short- and long-range affinities. This is a Volara `BlockwiseTask` and gives the same graph as Volara `AffAgglom`.
3. **Graph mutex watershed** — one global pass: attraction = mean short-range affinity, repulsion = mean long-range affinity − 1, strongest first.
4. **Size rule** — segments under 20k voxels deleted (the model card's rule), Volara `Relabel`.
5. **Second layout and consensus** — steps 1–4 on a grid shifted by half a block (64 voxels), then FFN's `split_segmentation_by_intersection`: voxels with the same (layout 1, layout 2) label pair form one object, so a merge made by only one layout is canceled. Pieces under 20k voxels are removed.

**39 min on 32 CPU workers.** The segmentation is written as OME-Zarr with the steps, parameters, inputs, and its metadata. Parameters: none fitted to the GT. The priorities and the 20k rule come from the model card and `mia-evals`. The block size and context come from the Volara / `mia-evals` defaults, and the shift is half a block by design. The GT was used only to choose between methods. One earlier run with a merge threshold and biases tuned on half the annotations performed worse (**filled VOI 1.445, ERL 1.64 µm**).

The post-processing was built in three steps, each a scalable version of the one before:

| Step | VOI (split / merge) ↓ | ARAND ↓ | ARI ↑ | PQ ↑ | *Filled VOI* ↓ | *ERL µm* ↑ | *Merged pairs* ↓ |
|---|---|---|---|---|---|---|---|
| **Voxel level**: exact mutex watershed, no blocks (sub-volume) | 2.128 (1.14 / 0.99) | 0.206 | 0.765 | 0.416 | 1.379 | 1.90 | 332 |
| **Blockwise**, nothing joined, 128³ | 5.059 (3.89 / 1.17) | 0.939 | 0.005 | 0.052 | 4.491 | 0.73 | 185 |
| **Blockwise**, voxel stitching at faces (mia-evals), 512³ | 2.275 (1.26 / 1.02) | 0.232 | 0.736 | 0.357 | 1.526 | 1.55 | 342 |
| **Blockwise**, fragments + graph mutex watershed, one layout | 2.174 (1.07 / 1.10) | 0.209 | 0.760 | 0.424 | 1.389 | 1.92 | 574 |
| **Final: two layouts + FFN split consensus** | **2.104 (1.12 / 0.99)** | **0.206** | **0.764** | **0.428** | **1.301** | **2.05** | **327** |

The exact watershed is treated as the reference performance but does not scale (~365 bytes/voxel, ~10 TB per 27 Gvox volume). Blockwise processing is essential for scaling and costs accuracy in two ways: voxel stitching splits segmentation at faces (~40 GB per worker), the fragment graph keeps long runs but adds merges that depend on where the blocks fall (242 more than exact). A second layout shifted by half a block repeats only 31% of those, so keeping only the merges that both layouts make removes most of them: as few merged pairs as exact, with the best ERL. The tradeoff is that cuts from either layout survive. Deleting the small leftover pieces is why the split part is higher (section 6 tests the alternatives).

**Filled VOI** (`liconn_seg/evaluate.py`, a supplementary VOI metric). `metrics.py` counts predicted label 0 as one object, so methods that leave gaps (ours leaves 14% of the voxels inside neurons unlabeled after the size rule, as well as most of the extracellular space) and methods that label every voxel are not scored the same way. For filled VOI, every unlabeled voxel takes the label of its nearest labeled voxel (nm distances on the native grid) before VOI is computed, so every method is scored under one background policy. The fill is applied at scoring time only and does not change the delivered segmentation. It can hide a gap that is a real split, and filling the segmentation itself improves VOI but triples merges (section 6).

**Against published comparative methods** (run with their own code and settings, `studies/comparative/`, with the 20k rule added):

| Method | VOI (split / merge) ↓ | ARAND ↓ | ARI ↑ | PQ ↑ | *Filled VOI* ↓ | *ERL µm* ↑ | *Merged pairs* ↓ |
|---|---|---|---|---|---|---|---|
| **Consensus (ours)** | 2.104 (1.12 / 0.99) | 0.206 | 0.764 | 0.428 | **1.301** | **2.05** | 327 |
| MALA/LSD [5] (funkelab/lsd + waterz) | 1.735 (1.27 / 0.47) | 0.114 | 0.870 | 0.281 | 1.675 | 1.20 | 666 |
| ↳ fragment filter and threshold tuned† | 1.676 (1.11 / 0.57) | 0.121 | 0.862 | 0.336 | 1.479 | 1.20 | 462 |
| Seung-lab abiss [6] (seuron defaults) | **1.447 (1.03 / 0.41)** | **0.073** | **0.917** | 0.277 | 1.408 | 1.01 | 683 |
| ↳ on decoded affinities, thresholds tuned† | 1.843 (1.11 / 0.73) | 0.126 | 0.856 | **0.365** | 1.437 | 1.43 | 363 |
| elf multicut, domain decomposition [7] | 2.347 (1.94 / 0.41) | 0.199 | 0.777 | 0.102 | 2.277 | 0.61 | **287** |

† marks rows whose thresholds were set on one half of the GT box (x < 241), so their whole-box scores are partly in-sample.

On the task's metrics as produced, LSD and abiss score better because they label every voxel, including the space between cells, which `metrics.py` does not penalize (section 3). 
With one background policy and on skeletons, the consensus leads: best filled VOI and ERL.
The multicut under-merges, as it learns edge costs from GT in its own pipelines.
The consensus keeps the best ERL at 128³, 256³, and 512³ blocks (`Section 6`). Differences below ~0.1 VOI or ~0.2 µm ERL are within the run-to-run variation from block placement.

## 3. Evaluation

**Final scores** (`pipeline/04_evaluate.py`, whole GT box): VOI 2.104 (split 1.119, merge 0.986), ARAND 0.206, ARI 0.764, PQ 0.428 (SQ 0.80, RQ 0.54), filled VOI 1.301, ERL 2.05 µm and 327 merged GT pairs (a fresh reproduction rebuilds the GT skeletons with 5 more nodes, which gives 2.06 µm and 326 pairs, the values in `outputs/evaluation/consensus10f.json`).

| Metr,ic | What it measures | Limitations here |
|---|---|---|
| **VOI** (split + merge, bits) | information distance between the partitions: split = over-segmentation, merge = merges | Voxel-weighted, so large objects dominate (one soma-sized object is ~40% of the box). Predicted 0 inside a GT object counts as one big object, so filling the gaps alone lowers VOI by ~0.8 with no real gain. |
| **ARAND** | 1 − F-score of voxel pairs placed together | quadratic in object size, so it is dominated by the largest objects even more, with the same background sensitivity |
| **ARI** | pair agreement corrected for chance | same weighting, and hard to read alone |
| **PQ** (= SQ × RQ) | objects matched at IoU > 0.5, times their mean IoU | object-weighted: a tiny false positive counts as much as a neuron, and a neurite cut in the middle loses its match entirely. It disagreed with VOI on most comparisons |

**Therefore, I would suggest additional metrics.** `metrics.py` drops every GT-background voxel and keeps predicted 0 as an ordinary label: labeling the extracellular space is free, and every gap inside a neuron is scored as a giant merge. Both reward segmentations that label everything.

**Background-aware VOI / ARAND / ARI** (`studies/metrics/background_aware_metrics.py`): GT background inside the box is scored as one class. Voxels within 30 nm of a GT boundary are ignored (20 / 50 nm). Foreground against background is also scored as a binary task over the whole box: *recall* is the share of GT-object voxels that are labeled, and *precision* is the share of labeled voxels that lie on a GT object. Low precision means the extracellular space is labeled.
† = thresholds set on half of the box, as in section 2:

| Method | `metrics.py` VOI | Precision ↑ | Recall ↑ | **VOI, 30 nm** ↓ | VOI, 20 / 50 nm |
|---|---|---|---|---|---|
| **Consensus (final)** | 2.104 | **0.92** | 0.86 | **1.083** | **1.28** / 0.95 |
| Exact mutex watershed | 2.128 | 0.90 | 0.87 | 1.174 | 1.39 / 1.00 |
| MALA/LSD | 1.735 | 0.62 | 0.98 | 2.983 | 3.59 / 1.94 |
| abiss | **1.447** | 0.64 | **0.99** | 3.224 | 3.79 / 2.02 |
| ↳ tuned† | 1.843 | 0.87 | 0.92 | 1.000 | **1.28** / **0.81** |
| elf multicut | 2.347 | 0.65 | 0.96 | 3.991 | 4.57 / 2.77 |

The label-everything designs reach a recall of 0.96–0.99 but a precision of only 0.62–0.65: about a third of their labels sit on extracellular space, which `metrics.py` cannot see, and they drop to last on background-aware VOI. The background-aware score assumes GT label 0 inside the box is extracellular space, and it depends on the tolerance (close pairs swap at 50 nm).

**Skeleton metrics** (`studies/shared/skeleton_scores.py`, following the XPRESS evaluation [3]). They measure what a connectome needs: how far a neurite can be followed, and how many false connections are made. 
Every GT object is skeletonized, and the segmentation is read at each skeleton node. *ERL* (expected run length) is the expected length of an error-free neurite from a random point on a skeleton, where a segment that touches two GT neurons counts as zero, and an unlabeled node breaks the run as a split. 
*Merged GT pairs* counts the pairs of GT neurons that share a predicted segment. Both ignore where boundaries are drawn and how background is labeled. Their limit here is the box size: neurites leave the box after a few µm, so even a perfect segmentation reaches only 17.4 µm ERL, and differences below ~0.2 µm are within run-to-run noise.

## 4. View

Three neuroglancer saved-state links (`pipeline/05_publish_view.py`, links in the README), all served from a public Hugging Face dataset with every step's output and metadata:

- **2D review of the whole volume**: raw, short-range affinities as RGB, segmentation and GT, where double-clicking a segment shows its 3D mesh.
- **3D reconstruction in the GT box**: the 40 largest GT objects in the annotated region and the predicted neurons that overlap them most, side by side with one camera and one color per pair, so merges and splits show as color mismatches.
- **3D reconstruction of the whole volume**: the 300 largest predicted neurons as meshes, with the GT box outlined.

## 5. Answers to the questions

### Limitations

- **Remaining errors of the final segmentation** (`studies/metrics/error_breakdown.py`): ERL is 2.05 µm, only 12% of the 17.4 µm of a perfect segmentation.
  - *Splits dominate, and most are gaps.* The GT skeletons are interrupted 838 times by unlabeled stretches (6,098 of 75k nodes) and only 125 times by a cut between two segments. A third of these cuts (42) cross a block face, against 5% of all skeleton edges, so blocks still cause some of them.
  - *The voxel metrics mostly count the gaps.* In `metrics.py`, 78% of the merge part of VOI (0.77 of 0.99) comes from unlabeled voxels, scored as one giant segment, and 67% of the split part comes from the 10 largest-error GT objects out of 295.
- **Merges in the affinities**: the exact, block-free watershed makes 332 merged pairs, and 74% of the final segmentation's distinct merged pairs (214 of 289) are among them. Post-processing can trade them for splits, not remove them. Better affinity prediction would help to improve the final segmentation (test-time augmentation). The merges are concentrated: the worst 10 of the 93 merged segments hold 46% of the merged pairs, so a proofreader would find most merge errors in a few objects.
- **Inference context is a large computational burden**: each 256³ window keeps only its central 128³, so the model computes 8× more voxels than it writes and discards 87.5% of its work. Less context isn't free: 32 voxels instead of 64 costs +0.30 VOI.
- **Blocks cost accuracy**: every scalable variant deviates from exactness, as face splits (stitching) or placement-dependent merges (fragment graph). The consensus keeps cuts from either layout, which can show as straight edges at block faces.
- **The consensus trades efficiency for quality**: every volume is post-processed twice for consensus. On this volume, one layout takes 13 min and the full consensus 39 min on 32 CPU workers (the second layout also needs a shifted copy of the affinities, and the consensus pass itself takes 9.5 min). In return, merged pairs fall from 574 to 327, filled VOI from 1.389 to 1.301, and ERL rises from 1.92 to 2.05 µm. 
- **Splits from the size rule**: segments under 20k voxels are deleted (the model card's rule) to remove debris, but real pieces of neurites could be wrongly removed with them. The final segmentation labels 86% of the voxels inside GT neurons (recall, section 3), so about 14% are left as gaps, and most skeleton splits run into these gaps. Keeping the pieces instead—by merging them into a neighbor or filling the gaps—triples the merged pairs (section 6).
- **Anisotropy**: the native z spacing is 25 nm, 2.5× coarser than y and x, and resampling to the model's 8 nm grid upsamples z 3.125× without adding detail.
- **Small evaluation region and metric sensitivity**: one GT box of ~300 objects with a run-to-run spread of ~0.1 VOI. 

### Scaling to 1000 volumes of ~27 Gvox on H100 / H200 / B300

Each volume is ~27 Gvox, about 18× this one. Numbers are measured on this machine and scaled linearly, so they are estimates.

**Design: parallel at three levels**

1. **Across volumes.**
   - One workflow per volume: preprocess → inference → layout A ∥ layout B → consensus → QC → publish.
   - Multiple volumes are in flight at once, so the GPU stages of some volumes overlap the CPU stages of others.
   - A failed volume is re-queued alone.
2. **Across blocks.**
   - This is the pipeline as built: every Volara task passes independent, resumable blocks to daisy workers, which at scale run as cluster jobs on many nodes.
   - Pre-processing must become blockwise too. The Fourier resampling here holds the whole volume in memory (45 s for our 1.53 Gvox, but over 100 GB of RAM at 27 Gvox). It can run per block, with context in place of the mirror padding, and use an intensity window taken from a sampled histogram.
   - The only global steps are the graph mutex watershed (~14M fragments per volume, estimated) and the consensus, which becomes a map-reduce: per-block label-pair counts → one table → blockwise relabel.
3. **Within a node.**
   - One inference worker per GPU (`02_predict.py --gpus`), with the next block prefetched and the batch size and
     precision set per GPU type.
   - The CPUs post-process an earlier volume while the GPUs run inference.

**1. Throughput.**

| | Cost | Estimation |
|---|---|---|
| Inference per volume | ~1 H100-hour | estimated from the measured 1.05 Mvox/s at ~60 TFLOP/s on an A5500 (≈1.6 EFLOP per volume, with the H100 at 40–50% of bf16 peak, 7–9 Mvox/s). |
| Inference, whole volume on 1 / 2 / 4 GPUs of one node | 25.6 / 13.0 / 7.7 min (1.00 / 1.96 / 3.31 Mvox/s, a 3.3× speed-up on 4 GPUs) | calculated from the time per window and GPU measured on a 768³ crop, applied to the whole volume's 847 windows in 144 blocks, plus start-up. The 1-GPU figure matches the measured whole-volume run (25.4 min). With 4 GPUs, each GPU is ~15% slower (shared CPU and I/O). |
| Post-processing, whole volume | 39 min on 32 CPU workers | measured on two layouts and the consensus. |
| Post-processing per 27 Gvox volume | ~210–370 CPU core-hours | 39 min × 32 workers per 1.53 Gvox, scaled to 27 Gvox, gives ~370. Narrow jobs use cores better (7.7 core-s per Mvox at 8 workers vs 13.3 at 32, on 32 physical cores), which gives ~210 with 8 workers per job. |
| Post-processing time breakdown | fragment extraction ~54% | measured, share of the 39 min: fragment extraction ~54%, consensus ~24% (9.5 min, serial), relabeling and size rule ~10%, edge tables ~7%, graph watershed and affinity shift ~4%. |
| Whole set | ~1,000 H100-hours + ~210k–370k core-hours | e.g. 128 H100s: ~8 h of inference against ~120–205 h of post-processing on the same nodes' CPUs (~1,800 cores). |

**Post-processing, not inference, sets the pace.** For all 1000 volumes, inference takes about 8 h on 128 H100s, while post-processing takes about 120–205 h on the same nodes' CPUs. On this volume, the 39 min of post-processing split into fragment extraction (~54%), consensus (~24%), relabeling and the size rule (~10%), edge tables (~7%), and the graph watershed and affinity shift (~4%). I would speed up the pipeline in three steps, plus inference-side options:
1. **Move the post-processing steps to the GPU.** The consensus, relabeling, and edge tables (~40% of the time) are per-voxel operations followed by grouping or lookup. Edge tables become a scatter-add over (fragment u, fragment v) keys, relabeling becomes a lookup table plus a voxel count per label, and the consensus becomes unique (layout 1, layout 2) pairs per block, merged into one table and applied blockwise. These run in milliseconds per 128³ block on a GPU and give identical output.
2. **Make fragment extraction cheaper.** Skip empty blocks, and sample long-range edges with a stride (up to ~2× fewer edges, to be scored on a GT box first).
3. **Run the rest on cheap CPU capacity.** Size a CPU partition, or use the GPU nodes' CPUs while their GPUs run inference on other volumes. A GPU fragmenter could replace this step, but the mutex watershed is sequential, so a GPU version would likely be approximate and must first be validated on GT boxes.
4. **Inference-side options**, once post-processing keeps up: FP8, TensorRT, distillation into a small 3D U-Net, less window overlap.

**2. Failure handling.** Every stage is blockwise and resumable, so a rerun skips finished blocks.
- Safeguards: a memory limit per worker, a watchdog that restarts stalled stages, a check before a block is marked done, and quarantine for blocks that keep failing.
- **Tested** (`fault_injection.py`): an inference job killed after 3 of 8 blocks redid only the other 5, with bit-identical affinities. A killed post-processing worker did not hang the run, and a killed job resumed with identical fragments and the same segmentation.

**3. Storage** (`storage_accounting.py`, measured here and scaled to 27 Gvox).
- Per volume: affinities 131 GB, raw at 8 nm 31 GB, final segmentation 1.9 GB (131 TB, 31 TB, and 1.9 TB for 1000 volumes).
- Most of it is temporary: peak disk use is ~380 GB per volume, but only the segmentation has to be kept.
- Keep intermediates on node-local NVMe, delete the affinities once a volume passes QC, and use sharded zarr instead of ~320,000 files per volume.

**4. Segmentation quality at scale.**
- Keep the input fixed per volume (Fourier resampling, one intensity window) and the post-processing free of GT-tuned parameters.
- Check every speed-up on GT boxes, and judge quality with skeleton metrics rather than voxel VOI alone (a fill improved VOI 2.10 → 1.32 while tripling merges).
- **Tested** (`scan_variation.py`): a crop treated as a new scan with changed contrast, gamma, noise, or blur, run through the unchanged pipeline.

| Scan condition | *Filled VOI* | *ERL µm* | *Merged pairs* | Drift | Layout VOI |
|---|---|---|---|---|---|
| Control | 1.358 | 2.22 | 348 | 0.00 | 0.91 |
| Contrast 0.6 v + 120 | 1.377 | 2.24 | 330 | 0.10 | 0.89 |
| Gamma 0.6 / 1.6 | 1.362 / 1.289 | 1.96 / 2.39 | 483 / 195 | 0.56 / 0.53 | 0.96 / 0.65 |
| Noise / blur | 1.421 / 1.439 | 1.96 / 1.83 | 283 / 454 | 0.31 / 0.21 | 0.91 / 1.06 |

- **A contrast change does no harm**, because each scan is normalized to its own intensity window.
- **Gamma, noise and blur matter more than VOI suggests.** VOI barely moves, but ERL changes by −18 to +8% and the merged pairs range from 195 to 483.
- **Two signals catch this without GT.** *Intensity drift* (how different the scan's brightness histogram is from the reference) flags every changed scan, but not whether the result got better or worse. The *disagreement between the two block layouts* rises when ERL falls (blur: highest disagreement, lowest ERL).

### Evaluations without ground truth

I tested several candidate signals on the GT region (407 objects, 60 merges and 241 split pieces). For each, the AUROC is the chance that a randomly chosen erroneous object scores higher than a correct one (0.5 is chance, 1.0 is perfect), shown with a 95% bootstrap interval (`qc_bootstrap.py`). Object size, which needs no GT either, is the baseline a useful signal must beat:

| Unsupervised Signal | Finds | Result (AUROC) |
|---|---|---|
| **Dangling ends**: skeleton endpoints inside the volume, per µm | splits | **0.78** [0.74, 0.82], object size alone 0.50. |
| **Layout disagreement**: how much an object differs between the consensus and its two block layouts, free in this pipeline | merges and splits | **0.78** [0.73, 0.83], size alone 0.69. |
| **Affinity violations**: long-range affinities saying "different" inside one segment | merges | **0.89** [0.85, 0.93], size alone 0.85. Their density per 400 nm cube also locates merges (Spearman 0.64). |
| **Tree shape**: skeleton crossings and loops, since a neuron is a tree | merges | merged objects have 7× more crossings and 2.8× more loops, but with only 60 merges there is no measurable gain in size. |
| **Per-volume drift**: how different the whole scan looks from accepted ones (brightness histogram), and how unsure the model is (share of affinities between 0.3 and 0.7) | whole-scan problems such as staining, focus or noise | not an AUROC (one value per volume): flagged all 5 altered scans, and the uncertain share rose when ERL fell. |

**Structural priors (not tested)**: caliber jumps (a sudden change in neurite thickness) [8], one soma per neuron [8, 9], and synapse polarity (outgoing synapses on axons, incoming on dendrites) [9]. NEURD [8], for example, fixes merges with rules on axon/dendrite compartments, branching, and width changes.

**Proposed: an agentic audit.** A vision-language agent works through the flagged objects, largest impact first. For each, it renders what a proofreader would look at (3D views and slices with raw, segmentation, and affinities) and decides to join, keep, split, or defer, joining only when confident, since a wrong join creates a merge. A 2026 preprint, EM-Agent [10], reports such an agent beating trained detectors (merge-error AUROC 88.1).

## 6. Additional studies

**Design choices of the default, tested one by one.** None beat the default. The size-rule and center rows were rebuilt on a crop around the GT box, and the fill row was scored on the delivered segmentation.

| Variant | VOI (split / merge) ↓ | PQ ↑ | *Filled VOI* ↓ | *ERL µm* ↑ | *Merged pairs* ↓ |
|---|---|---|---|---|---|
| **Default (crop control)** | 2.105 (1.12 / 0.99) | 0.453 | **1.296** | **2.05** | **327** |
| Merge small segments into the strongest neighbor (`size_rule_merge.py`) | 1.685 (1.26 / 0.43) | 0.228 | 1.679 | 1.15 | 1047 |
| Final nearest-label fill, 10 voxels (`fill_sweep.py`) | **1.322 (0.95 / 0.38)** | **0.492** | **1.296** | 1.04 | 970 |
| Follow the layout nearer its block center (`centre_consensus.py`) | 3.121 (0.78 / 2.34) | 0.464 | 2.399 | 1.71 | 3279 |

**Merging or filling the gaps** improves the voxel metrics but triples merged pairs and halves ERL. A missing branch is a split a proofreader can extend, while a neurite attached to the wrong neuron must be found and cut.

**Block effects** (`merge_location.py`, `tiling_test.py`).
- The extra merges of a single block layout are not concentrated at block faces, but they depend on where the blocks are: a grid shifted by half a block repeats only 31% of them. This motivates the consensus design for the final pipeline.
- Shifting the inference tiles changed no measurable affinity error at tile faces and gave the same scores (VOI 2.114 vs 2.104).

**Block size study for all methods** (`fair_blocks*.sh`). Each method was rerun at three block sizes:

| Method | *Filled VOI* 128³ ↓ | 256³ | 512³ | *ERL µm* 128³ ↑ | 256³ | 512³ |
|---|---|---|---|---|---|---|
| **Consensus (ours)** | **1.301** | 1.360 | **1.378** | **2.05** | **1.92** | **1.95** |
| Fragment graph, one layout | 1.389 | 1.454 | 1.478 | 1.92 | 1.73 | 1.83 |
| MALA/LSD + 20k | 1.669 | 1.643 | 1.571 | 1.07 | 1.10 | 1.26 |
| abiss + 20k | 1.353 | **1.348** | 1.409 | 1.02 | 1.02 | 1.01 |
| elf multicut + 20k | 2.491 | 2.277 | 2.173 | 0.58 | 0.61 | 0.75 |

The consensus has the best ERL at every block size, and the best filled VOI except at 256³.

Every number here comes from `pipeline/` or from a study script. The README's Studies section lists each script and
the section it supports, and each script's docstring states its question.

## References

1. Tavakoli, M. R., Lyudchik, J., Januszewski, M., et al. Light-microscopy-based connectomic reconstruction of mammalian brain tissue. *Nature*, 642(8067):398–410, 2025. doi:10.1038/s41586-025-08985-1
2. Januszewski, M., Kornfeld, J., Li, P. H., et al. High-precision automated reconstruction of neurons with flood-filling networks. *Nature Methods*, 15(8):605–610, 2018. doi:10.1038/s41592-018-0049-4
3. Nguyen, T., Narwani, M., Larson, M., et al. The XPRESS Challenge: Xray projectomic reconstruction – extracting segmentation with skeletons. arXiv:2302.03819, 2023. https://xpress.grand-challenge.org/
4. Wolf, S., Bailoni, A., Pape, C., et al. The Mutex Watershed and its objective: Efficient, parameter-free graph partitioning. *IEEE TPAMI*, 43(10):3724–3738, 2021. doi:10.1109/TPAMI.2020.2980827
5. Sheridan, A., Nguyen, T. M., Deb, D., et al. Local shape descriptors for neuron segmentation. *Nature Methods*, 20(2):295–303, 2023. doi:10.1038/s41592-022-01711-z
6. Lu, R., Zlateski, A., and Seung, H. S. Large-scale image segmentation based on distributed clustering algorithms. arXiv:2106.10795, 2021. https://github.com/seung-lab/abiss
7. Pape, C., Beier, T., Li, P., et al. Solving large multicut problems for connectomics via domain decomposition. In *Proc. IEEE ICCV Workshops*, pp. 1–10, 2017. doi:10.1109/ICCVW.2017.7
8. Celii, B., Papadopoulos, S., Ding, Z., et al. NEURD offers automated proofreading and feature extraction for connectomics. *Nature*, 640(8058):487–496, 2025. doi:10.1038/s41586-025-08660-5
9. Schneider-Mizell, C. M., Gerhard, S., Longair, M., et al. Quantitative neuroanatomy for connectomics in Drosophila. *eLife*, 5:e12059, 2016. doi:10.7554/eLife.12059
10. Guo, W., Dai, J., Zhang, H., et al. Rethinking connectome proofreading: An evidence-gathering vision-language agent surpasses trained detectors. arXiv:2612.10489, 2026. https://github.com/fdu-farm/EM-Agent
