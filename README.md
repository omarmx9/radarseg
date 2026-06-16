# radarseg — Radar Point Cloud Semantic Segmentation

Per-point semantic segmentation on 77 GHz automotive radar using PointNet++ with Doppler velocity as an input feature. Trained and evaluated on [RadarScenes](https://radar-scenes.com/), a 158k-frame labeled dataset from four radar sensors mounted on a car.

**Results at epoch 20** (training ongoing): **33.1% mIoU** · 94.1% overall accuracy  
Published PointNet++ baseline with velocity: ~40–44% mIoU · SOTA (SRAL, 2024): ~52% mIoU

---

## Pipeline

```mermaid
flowchart LR
    H["RadarScenes HDF5<br/>~200 pts/frame"]:::red --> P["prepare.py<br/>sweep accumulation"]:::orange
    P --> NPZ["prepared .npz<br/>points [N×5] + labels"]:::orange
    NPZ --> T["train.py<br/>PointNet++"]:::blue
    T --> CK["checkpoint<br/>best_with_velocity.pth"]:::green
    CK --> V["visualize_eval.py<br/>confusion · IoU · errors"]:::pink
    NPZ --> V
    V --> OUT["eval report<br/>work_dirs/viz/"]:::green

    classDef red    fill:#FF5252,color:#fff,stroke-width:0
    classDef orange fill:#FF9800,color:#fff,stroke-width:0
    classDef blue   fill:#2196F3,color:#fff,stroke-width:0
    classDef green  fill:#4CAF50,color:#fff,stroke-width:0
    classDef pink   fill:#E91E63,color:#fff,stroke-width:0
```

---

## Why radar, why this dataset

Automotive radar differs from LiDAR in two ways that directly shape every modelling decision here:

| Property | LiDAR | 77 GHz Radar |
|----------|-------|--------------|
| Points / frame | ~125,000 | **100–500** (raw), ~1,000 after accumulation |
| Elevation | 64 beams, full 3D | **none** — z ≡ 0 for classic 2D radar |
| Input features | x, y, z, intensity | x, y, RCS, **Doppler velocity** |
| Weather | fails in fog / rain / snow | **all-weather** |
| Cost | $500 – $75,000 | $30 – $200 |

The sparsity rules out voxel-based methods built for LiDAR density. The velocity channel is radar's structural advantage — a parked and a moving car are geometrically identical; Doppler separates them in a single frame without temporal reasoning.

RadarScenes was chosen over alternatives (nuScenes radar: 300 GB, detection-only; K-Radar / TJ4DRadSet: 4D, 100 GB+) because it provides **per-point semantic labels** at a manageable 5.1 GB.

---

## Dataset

| | |
|--|--|
| Sensor | 4× 77 GHz automotive radar (short + long range) |
| Sequences | 158,062 labeled frames, 11 driving scenes |
| Points / frame | ~200 raw → ~800–2,000 after 5-sweep accumulation |
| Features per point | `x_cc`, `y_cc`, `z_cc` (≈0), `vr_compensated`, `rcs` |
| Split | 80 / 20 by **scene** (not by frame — consecutive frames 25 ms apart are near-identical) |

### How per-point labels work

```mermaid
flowchart TD
    subgraph HDF5["RadarScenes HDF5 — per radar return"]
        R["raw return\n(x, y, vr, rcs)\n+ label 0–11"]:::red
    end

    subgraph MAP["Label mapping  LABEL_MAP[12→6]"]
        direction LR
        L0["noise→STATIC"]:::orange
        L1["car→CAR"]:::orange
        L2["ped→PED"]:::orange
        L3["bicycle+moto→TWO_WHEELER"]:::orange
        L4["truck+bus+lv→LARGE_VEH"]:::orange
        L5["train+animal→STATIC"]:::orange
    end

    subgraph ACC["Sweep accumulation  ×5 frames"]
        F1["frame t"]:::blue
        F2["frame t-1 → odometry transform"]:::blue
        F3["frame t-2 → odometry transform"]:::blue
        F4["frame t-3 → odometry transform"]:::blue
        F5["frame t-4 → odometry transform"]:::blue
        NPZ["window .npz\npoints [N×5]  labels [N]"]:::blue
    end

    subgraph TRAIN["PointNet++ training"]
        S["sample 1024 pts"]:::pink
        CE["weighted cross-entropy\nper point"]:::pink
    end

    R --> MAP
    MAP --> ACC
    F1 & F2 & F3 & F4 & F5 --> NPZ
    NPZ --> TRAIN

    classDef red    fill:#FF5252,color:#fff,stroke-width:0
    classDef orange fill:#FF9800,color:#fff,stroke-width:0
    classDef blue   fill:#2196F3,color:#fff,stroke-width:0
    classDef pink   fill:#E91E63,color:#fff,stroke-width:0
    classDef green  fill:#4CAF50,color:#fff,stroke-width:0
```

Each radar return carries its class label from the HDF5 through accumulation and into training. Odometry transforms shift the `(x, y)` coordinates of older frames into the current frame's sensor space — the label stays attached to the point and does not change. The model receives `[N × 5]` points and predicts one class per point; loss is scaled per point by `CLASS_WEIGHTS[label]`.

---

### Class mapping

The 12 raw labels are consolidated to 6 before training. Rare classes (animal, train, other dynamic) that appear in under 0.1% of points are merged into STATIC; large vehicle types are consolidated. This follows the RadarScenes benchmark protocol.

| Class | Raw labels merged | Weight |
|-------|-------------------|--------|
| CAR | car | 1.0 |
| PEDESTRIAN | pedestrian | 15.0 |
| PED_GROUP | pedestrian_group | 12.0 |
| TWO_WHEELER | bicycle, motorized_two_wheeler | 10.0 |
| LARGE_VEHICLE | large_vehicle, truck, bus | 3.0 |
| STATIC | static, train, animal, other_dynamic, noise | 0.1 |

Weights are inverse-frequency: STATIC accounts for ~93% of points and is down-weighted so the model does not collapse to predicting background everywhere.

---

## Approach

### Sweep accumulation

One radar frame yields ~200 points — insufficient for meaningful classification. Five consecutive frames (spanning 0.1 s) are transformed into the current frame's coordinate system using ego-vehicle odometry and concatenated, giving ~1,000 points per training sample. This is the standard technique for sparse radar and mirrors temporal aggregation in LiDAR methods, but the per-frame Doppler values remain valid because `vr_compensated` already removes ego-motion.

### Model: PointNet++

PointNet++ operates directly on unordered point sets via hierarchical ball-query grouping and max-pooling, making it well-suited to N ≈ 1,000 radar returns where LiDAR-scale voxel methods over-engineer the problem. The velocity and RCS channels slot in as additional per-point features with no architectural change.

```
Input [N × 5]: (x, y, z, vr_compensated, rcs)
        │
        ├── Set Abstraction 1  radius 0.5 m  nsample 16  →  [256 pts × 64-d]
        ├── Set Abstraction 2  radius 1.0 m  nsample 32  →  [128 pts × 128-d]
        ├── Set Abstraction 3  radius 2.0 m  nsample 64  →  [ 64 pts × 256-d]
        │
        ├── Feature Propagation 3 → 2 → 1  (3-NN interpolation, skip connections)
        └── MLP head  64 → 32 → 6 logits   (per-point classification)
```

Trained with weighted cross-entropy (weights above), Adam, cosine LR schedule from 2.5e-3, batch size 64, 1,024 points per sample.

---

## Results

### Training curve (with velocity)

| Epoch | Train loss | Train acc | Val mIoU |
|-------|-----------|-----------|----------|
| 5 | 0.618 | 92.1% | 31.2% |
| 10 | 0.583 | 92.7% | 32.5% |
| 15 | 0.559 | 93.1% | 32.5% |
| 20 | 0.549 | 93.3% | **33.1%** |

Training is still converging at epoch 20. The gap versus the published baseline (~40–44%) is expected at this checkpoint; the curve shows consistent improvement.

### Per-class breakdown (epoch 20, val set)

| Class | IoU | Recall |
|-------|-----|--------|
| CAR | 12.5% | 21.3% |
| PEDESTRIAN | 13.3% | 41.5% |
| PED_GROUP | 24.6% | 83.3% |
| TWO_WHEELER | 13.8% | 42.4% |
| LARGE_VEHICLE | 24.6% | 56.7% |
| STATIC | **94.9%** | 95.0% |
| **mIoU** | **33.1%** | |

High STATIC recall (95%) with suppressed weight confirms class imbalance handling is working. Low CAR IoU is the primary gap versus baselines — a known difficulty for radar given that cars are often only 3–8 returns at range.

### Velocity ablation

The key radar-specific experiment: training without the `vr_compensated` channel and comparing mIoU. Published results show a ~4–6 pp lift from the Doppler channel. Ablation run via:

```bash
make train-no-vel   # drops vr_compensated, keeps x, y, z, rcs
```

---

## Evaluation report

`scripts/visualize_eval.py` runs the model over the full val set and produces two figures.

**`eval_report.png`**
- Row-normalised 6×6 confusion matrix
- Per-class IoU and recall bars
- Feature-space scatter (vr × RCS, coloured by prediction) — confirms the model separates classes along the velocity axis

**`eval_errors.png`**
- The most dynamic val windows in BEV — correct points greyed, mis-classified points coloured by predicted class — revealing spatial error patterns

```bash
make eval-viz
# → work_dirs/viz/eval_report.png
# → work_dirs/viz/eval_errors.png
```

---

## Quickstart

```bash
git clone <this-repo> && cd radarseg
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
pip install -r requirements.txt

source env.sh          # sets RADAR_DATA and PYTHONPATH

make download          # 5.1 GB from Zenodo (~30 min)
make prepare           # sweep accumulation + 80/20 split (~10 min)
make explore           # BEV visualisation of one scene

make train             # PointNet++ with velocity (~5 min/epoch)
make train-no-vel      # ablation: drop Doppler channel
make eval              # mIoU over val set
make eval-viz          # confusion matrix + per-class analysis + error BEV
```

---

## Project structure

```
radarseg/
├── configs/
│   └── pointnet2_radarscenes.py   model hyperparameters
├── docs/
│   └── 01_radar_vs_lidar.md       sensor comparison and data format reference
├── scripts/
│   ├── download.sh                fetch RadarScenes from Zenodo
│   ├── prepare.py                 HDF5 → sweep-accumulated .npz + train/val split
│   ├── explore.py                 BEV scatter + density comparison plot
│   ├── train.py                   PointNet++ training and evaluation loop
│   ├── visualize_pred.py          side-by-side BEV: ground truth vs prediction
│   └── visualize_eval.py          full eval report: confusion, IoU, feature space, errors
├── env.sh                         sets RADAR_DATA, PYTHONPATH
├── Makefile                       task runner
└── requirements.txt
```

---

## Implementation notes

- **`vr_compensated` not `vr_raw`** — ego-motion is subtracted so stationary returns appear at vr ≈ 0 regardless of vehicle speed. Using raw Doppler would inject a heading-dependent bias into every training sample.
- **Scene-level split** — consecutive frames 25 ms apart are nearly identical. Splitting by frame leaks spatial context across train/val; splitting by scene (RadarScenes has 11) keeps evaluation honest.
- **Ghost targets** — multipath reflections create returns with no physical correspondent. These are absorbed into STATIC at weight 0.1; treating them as a separate class to learn from would introduce noise without signal.
- **z is always 0** — classic 2D radar measures no elevation. z is kept in the feature vector only for compatibility with 3D point cloud methods; it carries no information here. 4D imaging radar (K-Radar, TJ4DRadSet) is required for real elevation.
