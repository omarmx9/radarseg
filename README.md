# radarseg — Radar Semantic Segmentation on RadarScenes

Outdoor semantic segmentation using a **77 GHz automotive radar**.  
Dataset: **RadarScenes** — 5.1 GB, 158k labeled frames, 11 classes.  
Framework: **standalone PyTorch** + radarscenes devkit.  
Model: **PointNet++** with velocity as an extra input feature.

> New to radar? Read the sections below in order.
> The three-sensor comparison is in `docs/01_radar_vs_lidar.md`.

---

## Pipeline at a glance

```mermaid
flowchart LR
    H["RadarScenes HDF5<br/>~200 pts/frame"]:::red --> P["prepare.py<br/>sweep accumulation"]:::orange
    P --> NPZ["prepared .npz<br/>points [N×5] + labels"]:::orange
    NPZ --> T["train.py<br/>PointNet++"]:::blue
    T --> CK["checkpoint<br/>best_with_velocity.pth"]:::green
    CK --> V["visualize_eval.py<br/>confusion · IoU · errors"]:::pink
    NPZ --> V
    V --> OUT["eval PNGs<br/>model-output report"]:::green

    classDef red    fill:#FF5252,color:#fff,stroke-width:0
    classDef orange fill:#FF9800,color:#fff,stroke-width:0
    classDef blue   fill:#2196F3,color:#fff,stroke-width:0
    classDef green  fill:#4CAF50,color:#fff,stroke-width:0
    classDef pink   fill:#E91E63,color:#fff,stroke-width:0
```

---

## The sensor: how radar differs from LiDAR

From the three-sensor comparison:

| Property | LiDAR (your current work) | Radar (this project) |
|----------|--------------------------|----------------------|
| Wave | laser (905 nm light) | radio (77 GHz) |
| Points/frame | ~125,000 | **100–500** (classic 2D radar) |
| Features/pt | x, y, z, intensity | x, y, RCS, **velocity** |
| Range | 1–80 m | 1–150 m |
| Elevation | yes (64 beams, 31.8° FOV) | **no** (mostly z = 0) |
| Weather | fails in fog/rain/snow | **works in all weather** |
| Velocity | infer from consecutive frames | **measured directly (Doppler)** |
| Cost | $500–$75,000 | **$30–$200** |

**The two key differences from LiDAR:**

1. **Radically sparser.** 100–500 points vs 125,000. A car that gives 1,000 LiDAR points
   might give only 8 radar returns. Your model must classify objects from almost nothing.
   This is why sweep accumulation (stacking N consecutive frames) is always needed.

2. **Velocity is a first-class feature.** Radar measures the Doppler shift of the returning
   wave — this gives you the radial velocity of each reflection *in a single frame*.
   A parked car and a moving car look identical to a camera; radar knows immediately.
   Include `vr_compensated` as an input feature alongside x, y.

### RCS (Radar Cross Section)

The intensity equivalent for radar. RCS (in dBsm) measures how strongly a target reflects
the radar wave. It depends on: **size**, **shape**, and **material**.

```
Large metal truck  →  high RCS (+20 to +30 dBsm)
Car                →  medium RCS (+5 to +15 dBsm)
Pedestrian         →  low RCS  (−10 to +5 dBsm)
Bicycle            →  very low RCS (−15 to 0 dBsm)
```

RCS is a partial substitute for LiDAR's geometry density — it gives a crude material/size
signal. However it's much noisier and view-dependent than LiDAR intensity.

---

## Dataset: RadarScenes

| Property | Value |
|----------|-------|
| Sensor | 4× 77 GHz automotive radar (short + long range) mounted on a car |
| Frames | 158,062 labeled radar frames across 11 sequences |
| Points/frame | ~200 (raw) — ~800–2000 after accumulating 3–5 sweeps |
| Features | x_cc, y_cc, z_cc (≈0), vr_compensated, RCS, label_id |
| Classes | **11** semantic classes (see below) |
| Download size | **5.1 GB** (HDF5) |
| Environments | Urban driving, highways, mixed — outdoor, all weather |

Why RadarScenes over alternatives:
```
nuScenes radar   : 300 GB total, detection labels only (no per-point seg)  ✗ too big + wrong task
TJ4DRadSet       : 4D radar, needs 4D hardware understanding first           ✗ complex
K-Radar          : 100 GB, 4D                                               ✗ too big
RadarScenes      : 5.1 GB, per-point semantic labels, flat format          ✓ chosen
```

### The 11 semantic classes

```python
CLASS_NAMES = {
    0:  'STATIC',             # parked cars, walls, buildings, clutter
    1:  'CAR',                # moving cars
    2:  'LARGE_VEHICLE',      # trucks, buses, vans
    3:  'TWO_WHEELER',        # bicycles, motorcycles (moving)
    4:  'PEDESTRIAN',         # single person
    5:  'PEDESTRIAN_GROUP',   # cluster of pedestrians
    6:  'ANIMAL',             # rare — mostly zero
    7:  'OTHER_VEHICLE',      # trams, construction
    8:  'BICYCLE',            # stationary bicycle
    9:  'MOPED',              # scooters
    10: 'NOISE',              # ghost targets, multipath
}
# 0 (STATIC) and 10 (NOISE) together = majority of points — same imbalance problem as LiDAR
```

### File format: HDF5

The data is structured as:

```
RadarScenes/
└── data/
    ├── scene_1/
    │   ├── radar_data.h5        ← all radar points in this scene
    │   └── odometry.h5          ← ego-vehicle pose per timestamp
    ├── scene_2/
    ...
    └── label_mapping.json       ← class ID → name
```

Each `radar_data.h5` contains a structured numpy array with fields:

```python
import h5py, numpy as np

with h5py.File('scene_1/radar_data.h5', 'r') as f:
    data = np.array(f['radar_data'])

# data is a structured array — access fields by name:
x     = data['x_cc']              # float32, metres, forward
y     = data['y_cc']              # float32, metres, left
z     = data['z_cc']              # float32, metres, up — almost always 0.0
vr    = data['vr_compensated']    # float32, m/s, radial velocity (ego-corrected)
rcs   = data['rcs']               # float32, dBsm, radar cross section
label = data['label_id']          # uint8,   0–10, semantic class
ts    = data['timestamp']         # uint64,  microseconds
```

Compare to LiDAR `.bin`: `float32 [N×4]` with `(x, y, z, intensity)`.
RadarScenes: same idea but structured (named fields), and adds `velocity`.

---

## Data preparation pipeline

```
radar_data.h5  (all points, all timestamps)
        │
        ├── group by timestamp → individual "frames"
        ├── accumulate 5 consecutive frames (sweep stacking for density)
        ├── build feature tensor [N × 5]: (x, y, z, vr, rcs)
        ├── build label tensor  [N]:      label_id  0–10
        ├── 80/20 split by scene (not by frame — same principle as seq-00 split)
        └── write numpy .npz files or keep in memory (small enough)
```

### Why sweep accumulation matters

One radar frame ≈ 200 points. That's not enough to train anything meaningful.
Stack 5 consecutive frames (0.05 s apart) → ~1000 points. Still sparse but workable.

```python
# transform older frames into current frame's coordinate system using odometry
# then concatenate — this is the standard approach
pts_accumulated = [transform(pts_t, pose_t, pose_now) for pts_t, pose_t in window]
pts = np.concatenate(pts_accumulated, axis=0)  # shape [~1000, 5]
```

`scripts/prepare.py` handles this. The result is a dataset of `.npz` files, one per frame,
each containing `{'pts': [N×5], 'labels': [N]}` — the exact same structure as the SemanticKITTI
loader, just with different feature dimensions.

---

## Model: PointNet++

Why PointNet++:
- Works directly on unordered sparse point clouds (same paradigm as LiDAR)
- Handles the N=1000 point scale well (LiDAR methods over-engineer for 125k pts)
- Minimal dependencies — pure PyTorch
- The **velocity feature** slots in as a 5th channel with no architectural change

From the model comparison:

```
PointNet++ (adapted)   ← chosen: minimal, parallels LiDAR work
CenterPoint (radar)    : heavier, built for detection not seg
RPFA-Net               : radar-specific attention, complex
SRAL                   : radar semantic seg SOTA, ~2024, harder to set up
```

### Architecture (3 scales)

```
Input [N × 5]: (x, y, z, vr, rcs)
        │
        ├── Set Abstraction 1: radius 1.0 m, 32 pts → [512 pts × 64 features]
        ├── Set Abstraction 2: radius 2.0 m, 64 pts → [128 pts × 128 features]
        ├── Set Abstraction 3: global → [1 × 256 features]
        │
        ├── Feature Propagation 3 → 2 → 1 (upsample back to N pts)
        └── Fully connected 256 → 128 → 11 logits → class per point
```

This is `pointnet2_msg_sem.py` in the official PointNet++ repo (slight mod for 5 input channels).

### Config

```python
# configs/pointnet2_radarscenes.py
num_classes   = 11
in_channels   = 5        # x, y, z, vr, rcs
npoints       = [512, 128, 32]
radii         = [[0.5, 1.0], [1.0, 2.0], [2.0, 4.0]]
num_samples   = [[16, 32], [16, 32], [16, 32]]
class_weights = [0.1, 3.0, 3.0, 5.0, 5.0, 5.0, 1.0, 2.0, 2.0, 2.0, 0.5]
#                STATIC  CAR   LRG   2WHL  PED   PED-G ...           NOISE
# same imbalance philosophy as lidarseg/docs/03_class_weighting.md
```

---

## Inspecting model output

Radar segmentation is **2D by construction** — classic automotive radar measures no
elevation, so `z ≡ 0` and every return lives on the ground plane. The honest ways to
read what the model is doing are therefore all 2D / aggregate views, not a fake 3D
scene. `scripts/visualize_eval.py` produces a one-page report over the val set:

- **Normalised confusion matrix** (6×6) — where classes get confused (e.g. PED ↔ PED_GROUP).
- **Per-class IoU + accuracy bars** — which classes the model actually recovers vs misses.
- **Feature-space scatter** `vr` × `RCS`, coloured by predicted class — shows how the
  model leans on Doppler velocity (the feature that justifies the 5th input channel).
- **Error-localised BEV** — the most-dynamic windows with correct points greyed and
  **mistakes highlighted in red**, so spatial error patterns are visible.

```bash
make eval-viz                                 # full report → work_dirs/viz/eval_*.png
# or:
python3 scripts/visualize_eval.py --checkpoint work_dirs/best_with_velocity.pth
```

The simple side-by-side BEV scatter (GT vs prediction) is still available via
`scripts/visualize_pred.py`.

---

## Project layout

```
radarseg/
├── README.md                  ← you are here
├── env.sh                     source first: sets DATA, PYTHONPATH
├── Makefile                   make download | prepare | explore | train | eval | eval-viz
├── configs/
│   └── pointnet2_radarscenes.py
├── docs/
│   └── 01_radar_vs_lidar.md   sensor comparison + data format deep-dive
└── scripts/
    ├── download.sh            fetch RadarScenes dataset (5.1 GB from Zenodo)
    ├── explore.py             visualise radar cloud vs LiDAR density comparison
    ├── prepare.py             HDF5 → sweep-accumulated .npz files + split
    ├── train.py               PyTorch training loop with PointNet++
    ├── visualize_pred.py      static BEV scatter: ground truth vs prediction (PNG)
    └── visualize_eval.py      model-output report: confusion · IoU · feature-space · errors
```

---

## Quickstart

```bash
cd ~/Autonomy/radarseg
source env.sh

make download    # 5.1 GB — ~30 min; fetches from Zenodo
make prepare     # accumulate sweeps + 80/20 split, ~10 min
make explore     # visualise one scene: radar pts (colour=class) + density comparison

make train       # PointNet++ on 11 classes, ~3 h to epoch 30 on single GPU
make eval        # mIoU over val scenes
make eval-viz    # model-output report (confusion / IoU / feature-space / errors) → work_dirs/viz/
```

---

## Metric: mIoU (same as LiDAR and depth)

```
IoU_c = TP_c / (TP_c + FP_c + FN_c)     per class
mIoU  = mean(IoU_c)  over 11 classes
```

Reported RadarScenes baselines:
- PointNet++ (no velocity): ~35–38% mIoU
- PointNet++ (+ velocity): ~40–44% mIoU  ← that gap is why vr matters
- SRAL (SOTA ~2024): ~52% mIoU

Your first training run should target ~38–42% mIoU. If velocity channel pushes it +4 pts,
that's a clean experiment showing what radar uniquely contributes.

---

## Key differences from your LiDAR work (summary)

| | lidarseg (Cylinder3D) | radarseg (PointNet++) |
|--|----------------------|----------------------|
| Points/frame | 125,000 | ~1,000 (accumulated) |
| Voxelization | cylindrical 3D voxels | none — raw points |
| Input features | x, y, z, intensity | x, y, z, **velocity**, RCS |
| Architecture | sparse 3D U-Net | set abstraction (PointNet++) |
| Key metric | mIoU / 19 classes | mIoU / 11 classes |
| Main challenge | far/small classes sparse | **everything** is sparse |
| Training time | ~30 min/epoch fp32 | ~5 min/epoch (tiny data) |
| Class imbalance | STATIC/road dominant | STATIC/NOISE dominant |

---

## Stack gotchas

- **z is almost always 0.** Classic 2D radar has no elevation measurement — all returns land
  on the ground plane. Don't try to use z as a height feature; use it only for back-compatibility
  with 3D methods. 4D radar (TJ4DRadSet, K-Radar) is needed for real elevation.
- **Ghost targets / multipath.** Radar reflections bounce off walls and create "ghost" points
  that don't correspond to real objects. NOISE class (label 10) captures this — down-weight it
  (class_weight ~0.5) so it doesn't dominate.
- **vr_compensated not vr_raw.** Always use `vr_compensated` — it removes the ego-vehicle
  motion so a stationary wall appears at vr≈0 instead of −25 m/s (your car speed).
- **Per-scene split, not per-frame.** Consecutive frames in one scene are nearly identical
  (25 ms apart). Split by scene (RadarScenes has 11 scenes), not by frame — same principle
  as our contiguous seq-00 split in SemanticKITTI.
- **radarscenes package** (`pip install radarscenes`) provides the official data loader and
  coordinate transforms. Use it for sweep accumulation rather than rolling your own.
- **No CUDA issues.** PointNet++ has clean CUDA extensions (pointnet2_ops). Install via
  `pip install pointnet2_ops` or build from source — no spconv complications.
