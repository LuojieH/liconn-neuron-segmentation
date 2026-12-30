# Take-home assignment: neuron segmentation of a LICONN volume

After you complete this assignment, please provide:

1. A GitHub repository with the codebase and instructions to ensure reproducibility.
2. A short summary of the results and key findings. Include the decisions you made during this assignment and justify them.
3. A short log of how you spent your time and what you would improve if you had more time.
4. Prepare a 20 min presentation of your results, you will present during the first part of the interview.

### Context

We aim to segment all the neurons in a mouse Cortex volume imaged with expansion microscopy (ExM LICONN).

A segmentation pipeline typically has three stages: 

(1) a neural network predicts voxel affinities,

(2) a postprocessing step (watershed, agglomeration and relabeling) turns the affinities into a segmentation, and 

(3) the result is scored against manually annotated ground truth labels.

**Your task** is to build a complete segmentation pipeline and run it on a real LICONN mouse Cortex volume.
You will use a pre-trained model to predict the affinities, run the postprocessing, and report the final scores (VOI, ARAND, ARI and PQ) on the annotated region:

**Data:** `ExM_Mouse_Cortex.zarr` [HF link](https://huggingface.co/datasets/ai-hhmi/mouse_cortex/tree/main) is an OME-Zarr 0.5 group (zarr v3), axes z, y, x, units nm. 
   * `raw/s0`: the raw volume at its native (anisotropic) voxel size, see the OME `coordinateTransformations`.
   * `labels/gt/s0`: manually annotated instance labels. They only exist inside this bounding box (z, y, x, voxels of `raw/s0`): `[[17, 211], [291, 773], [291, 773]]`. The OME `translation` places the box inside the raw. Label 0 inside the box is background; everything outside the box is unlabelled, not background.

**Model:** Download the pretrained model from Hugging Face: https://huggingface.co/ai-hhmi/lmd-vitl-p8-affinity-lvd (DINOv3 ViT-L encoder + UNETR decoder). Follow the model card instructions.

**Environment:** `environment.yml` in this package has everything else (torch, zarr, volara, miao, neuroglancer). `metrics.py` has the evaluation metrics. Review the torch version and modify it if you don't have a GPU available. 

**Tools:** Use [Volara](https://e11bio.github.io/volara/index.html) for the blockwise inference and the postprocessing. For reading and resampling the OME-Zarr data you may find [miao](https://github.com/AI-HHMI/miao) useful (it is included in the environment), but plain zarr is fine too.

**No multiprocessing or distributed inference is expected. A GPU is strongly recommended; without one: run this task on a sub-crop that includes the labelled GT box and state that clearly.**

### Your task:

1. **Inference:** 

   * Write a blockwise inference script that runs the pretrained model over the entire raw volume. Use [Volara](https://e11bio.github.io/volara/index.html) for this task.
   * Write the predicted affinities to zarr and include metadata
   * Report throughput (voxels/s, separately include I/O)

2. **Postprocessing:** 
   * Write a postprocessing pipeline that turns the predicted affinities into a segmentation
   * Write the generated segmentation to zarr and include metadata
   * Describe each step of the postprocessing pipeline
   * How did you choose the postprocessing parameters to generate the final segmentation?

3. **Evaluation:** 
   * Score your segmentation against the ground truth with the evaluation metrics in `metrics.py`: Variation of Information (VOI), Adapted Rand Error (ARAND), Adjusted Rand Index (ARI) and Panoptic Quality (PQ) 
   * Describe each metric and its limitations. Would you suggest using different ones?

4. **View:**
   * Provide a neuroglancer view with the RAW, the predicted affinities, and the final segmentation. We accept a neuroglancer saved state link or screenshots + the script that generates the view.

5. **Questions:** 

   * Discuss the limitations of your pipeline
   * How would you scale the pipeline you built to a thousand volumes of ~27GVx each on a GPU cluster (e.g., with H100s, H200s, and B300s)? Provide details on:
      1. throughput
      2. efficient failure handling
      3. storage 
      4. ensure good segmentation quality
   * During production, the volumes have no ground truth available. How would you assess segmentation quality?