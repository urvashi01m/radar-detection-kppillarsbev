# KPPillarsBEV: Multi-Scale Grid Rendering for Automotive Radar Object Detection

> **Disclaimer:** Source code is kept private due to university research group restrictions (TU Dortmund, Institute of Control Theory and Systems Engineering — *Project Group: Radar for Automated Driving Perception*, Winter Term 2024/2025). This repository documents the architecture, implementation design, engineering trade-offs, and benchmark results of my from-scratch implementation.

<p align="center">
  <img src="assets/kppillarsbev_pipeline.gif" alt="KPPillarsBEV Pipeline Visualization" width="100%" />
</p>

## Overview

From-scratch PyTorch & OpenPCDet implementation of **KPBEV** and **KPPillarsBEV**, based on:
> D. Köhler et al., *"Improved Multi-Scale Grid Rendering of Point Clouds for Radar Object Detection Networks"*, FUSION 2023 ([arXiv:2305.15836](https://arxiv.org/abs/2305.15836)).

While the original paper evaluated on nuScenes (2+1D radar), this project adapted and benchmarked the architecture from scratch on the **View-of-Delft (VoD)** **3+1D (4D) automotive radar** dataset (`x, y, z`, Doppler velocity, RCS) within the **OpenPCDet** framework.

## My Role & Contributions
* Implemented the **KPBEV** grid-rendering module from scratch and integrated it into OpenPCDet's `batch_dict` pipeline.
* Built the **multi-scale KPPillarsBEV** architecture (`s0`–`s3`) with scale-aware feature concatenation into ResNet backbone stages, FPN decoder, and scale-specific detection heads (`VRU`, `car-like`, `vehicle`).
* Engineered a **hybrid radius + KNN neighborhood search** with distance-prioritized subsampling to handle extreme radar point cloud sparsity.
* Benchmarked **KPBEV** and **KPPillarsBEV** against a **PointPillars** baseline on View-of-Delft (Car, Pedestrian, Cyclist).

---

## Architecture

### 1. KPBEV Grid-Rendering Module
```mermaid
flowchart LR
    V["Voxelized Radar Points<br/>(OpenPCDet batch_dict)"] --> AUG["+7 Geometric Augmentation<br/>(anchor/centroid offsets,<br/>centroid XY, point count)"]
    AUG --> L1["Linear + BN + ReLU<br/>[N_valid, F_in + 7] → [N_valid, F_out]"]
    V --> ANC["Anchor Generation<br/>(Occupied Cell Centers N_a)"]
    ANC --> NB["Hybrid Radius + KNN<br/>Neighborhood Search"]
    L1 --> KPC["2D KPConv (p_dim=2)<br/>[N_a, F_out]"]
    NB --> KPC
    KPC --> L2["BN + ReLU + Linear + BN + ReLU<br/>[N_a, F_out]"]
    L2 --> GT["Grid-Transfer<br/>[W, H, F_out]"]
```

### 2. Multi-Scale KPPillarsBEV Pipeline
```mermaid
flowchart TD
    PC["3+1D Radar Point Cloud (VoD)"] --> S0["KPBEV (Scale s0)"]
    PC --> S1["KPBEV (Scale s1)"]
    PC --> S2["KPBEV (Scale s2)"]
    PC --> S3["KPBEV (Scale s3)"]

    S0 --> STEM["Stem + ResNet Block 2 (3x)"]
    S1 --> R3["Concat → ResNet Block 3 (6x)"]
    S2 --> R4["Concat → ResNet Block 4 (6x)"]
    S3 --> R5["Concat → ResNet Block 5 (3x)"]

    STEM --> R3 --> R4 --> R5
    R5 --> FPN4["FPN 4"] --> FPN3["FPN 3"] --> FPN2["FPN 2"]

    FPN2 --> VRU["VRU Head (Ped / Cyc)"]
    FPN3 --> CAR["Car-like & Vehicle Heads"]
    VRU --> NMS["NMS → 3D OBBs"]
    CAR --> NMS
    NMS --> TRK["Downstream Multi-Object Tracking<br/>(Car / Cyclist / Pedestrian IDs & Trajectories)"]
```

---

## Key Implementation Details

* **Padding-Safe Geometric Augmentation (`+7` features):**
  OpenPCDet zero-pads pillars to a fixed `max_points`. Centroids are computed by summing valid coordinates and dividing by `voxel_num_points` (avoiding zero-padding bias). Each valid point is augmented with:
  * Relative XY offset to the voxel anchor center `(Δx_a, Δy_a)`
  * Relative XY offset to the voxel centroid `(Δx_c, Δy_c)`
  * Voxel centroid coordinates `(c_x, c_y)`
  * Valid point count per voxel `(N_pts)`
  Zero-padded entries are masked out before flattening to `[N_valid, F_in + 7]` for the initial `Linear → BN → ReLU` projection.

* **Sparsity-Aware Neighborhood Search (Open3D `KDTreeFlann`):**
  * Search radius and `KP_extent` scale proportionally with each grid level's voxel size (`NEIGH_RADIUS * voxel_size[0]`).
  * **KNN Fallback:** If an anchor has fewer than `min_neighbors` points within the search radius (common in sparse radar regions), the query falls back to KNN so no anchor is starved of local context.
  * **Distance-Prioritized Capping:** When neighborhoods exceed `max_neighbors`, points are sorted by Euclidean distance and the closest `max_neighbors` are kept (replacing uniform random sampling for more consistent local geometry), while smaller neighborhoods are padded with sentinel indices.

* **2D BEV Kernel Point Convolution:**
  Runs `KPConv` (`p_dim=2`, linear kernel influence, fixed center kernel point) from support points onto occupied grid-cell anchors, followed by `BN → ReLU → Linear → BN → ReLU` before scattering to the BEV feature map `[W, H, F_out]`.

---

## Experimental Results (View-of-Delft Dataset)

Evaluated on Car, Pedestrian, and Cyclist classes (3D and BEV AP):

| Model | mAP (3D) | mAP (BEV) | Car (3D / BEV) | Pedestrian (3D / BEV) | Cyclist (3D / BEV) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| PointPillars *(Baseline)* | 26.30 | 39.82 | 32.65 / 42.32 | 13.65 / 23.35 | 32.60 / 53.78 |
| KPBEV *(Single-Scale)* | 20.25 | 32.03 | 26.21 / 36.47 | 10.67 / 19.33 | 23.89 / 40.31 |
| **KPPillarsBEV *(Multi-Scale)*** | **22.55** | **38.98** | **30.96 / 42.42** | **12.08 / 21.27** | **24.62 / 53.27** |

### Key Takeaways
* **Strong multi-scale gain:** Extending single-scale `KPBEV` to multi-scale `KPPillarsBEV` boosted `mAP_bev` by **+6.95** (`32.03 → 38.98`) and `mAP_3d` by **+2.30** (`20.25 → 22.55`), with Cyclist BEV jumping from `40.31` to `53.27`.
* **Competitive BEV localization:** `KPPillarsBEV` slightly outperformed PointPillars on Car BEV (`42.42` vs `42.32`) and achieved the highest `mAP_bev` (`38.98`) among all custom SOTA architectures implemented in the project group.

---

## Engineering Bottlenecks & Future Improvements
* **CPU–GPU Synchronization Overhead:** Performing per-anchor `KDTreeFlann` queries on CPU requires host–device transfers inside the forward pass, which constrained training speed and hyperparameter exploration.
* **Next Steps:**
  * Replace CPU Open3D KDTree queries with GPU-native ball-query / spatial hashing (e.g., custom CUDA kernel or `torch_cluster.radius`).
  * Run neighborhood calibration (`calibrate_neighbors`) on VoD density statistics to tighten `max_neighbors` and reduce wasted compute on padded slots.
  * Leverage elevation (`z`) explicitly in 3D KPConv (`p_dim=3`) to close the gap between BEV AP and 3D AP.

---

## Tech Stack
`Python` · `PyTorch` · `OpenPCDet` · `Open3D` · `3+1D Automotive Radar` · `View-of-Delft (VoD)`

## References
1. D. Köhler et al., *Improved Multi-Scale Grid Rendering of Point Clouds for Radar Object Detection Networks*, FUSION 2023.
2. H. Thomas et al., *KPConv: Flexible and Deformable Convolution for Point Clouds*, ICCV 2019.
3. A. Lang et al., *PointPillars: Fast Encoders for Object Detection from Point Clouds*, CVPR 2019.
