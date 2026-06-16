# Radar vs LiDAR — the full comparison

Reference doc for the radarseg project. All numbers grounded in real data.

---

## Sensor comparison

| Property | LiDAR (lidarseg) | Radar (radarseg) |
|----------|-----------------|-----------------|
| Technology | pulsed laser ToF (905 nm) | 77 GHz FMCW millimeter-wave radio |
| Points per frame | ~125,000 | **100–500** (1 sweep), ~1000 (5 sweeps acc.) |
| Features per point | x, y, z, intensity | x, y, z, **velocity**, RCS |
| Elevation | ✓ 64 beams, 31.8° FOV | ✗ **z ≈ 0** (classic 2D radar) |
| Range | 1 – 80 m | 1 – 150 m |
| Angular resolution | 0.08° horizontal | ~1–2° (much lower) |
| Weather resistance | ✗ fails in fog/rain/snow | ✓ **all weather** |
| Velocity measurement | infer from N frames | ✓ **direct Doppler, single frame** |
| Cost | $500 – $75,000 | **$30 – $200** |
| Framework | mmdet3d, sparse conv | standalone PyTorch |
| Architecture | cylindrical 3D U-Net | PointNet++ |

---

## The Doppler velocity advantage

For every radar return, the sensor measures `vr` = radial velocity (m/s, positive = moving away).
After ego-motion correction (`vr_compensated`):

```
stationary wall         →  vr ≈  0.0 m/s
car moving toward you   →  vr ≈ −12.0 m/s
car moving away         →  vr ≈ +12.0 m/s
pedestrian crossing     →  vr ≈ ±1.5 m/s
```

A camera or LiDAR needs 2+ frames to compute velocity via optical flow / ICP.
Radar knows velocity in 1 frame. This is the single most unique thing radar brings.

---

## The sparsity problem

```
LiDAR  frame:  125,000 pts   →   confident geometry, easy to segment
Radar  frame:      200 pts   →   a car might be 6–8 points
Radar  ×5 acc:   ~1,000 pts  →   still 125× sparser than LiDAR
```

Visual comparison of BEV density (from `scripts/explore.py --density-compare`):

What 200 radar points look like vs 125,000 LiDAR points — same scene, same range.
The radar barely sketches the scene; LiDAR maps it in detail.

This sparsity means:
- PointNet++ (designed for sparse clouds) beats cylindrical voxel methods here
- Sweep accumulation (stack 5 frames) is always needed before training
- Small/thin objects (poles, bikes) are extremely hard — often 1–2 pts
- Class imbalance is even worse: STATIC background = ~80% of all returns

---

## Data format comparison

### LiDAR (SemanticKITTI)
```python
pts = np.fromfile('000000.bin', dtype=np.float32).reshape(-1, 4)
# cols: x, y, z, intensity   (125k rows)
lbl = np.fromfile('000000.label', dtype=np.uint32) & 0xFFFF
```

### Radar (RadarScenes HDF5)
```python
with h5py.File('scene_1/radar_data.h5', 'r') as f:
    data = np.array(f['radar_data'])   # structured array

# named fields:
x   = data['x_cc']              # float32  forward (m)
y   = data['y_cc']              # float32  left    (m)
z   = data['z_cc']              # float32  up      (m) — always ≈ 0
vr  = data['vr_compensated']    # float32  radial velocity (m/s)
rcs = data['rcs']               # float32  radar cross section (dBsm)
lbl = data['label_id']          # uint8    semantic class 0–10
ts  = data['timestamp']         # uint64   microseconds (group by this for frames)
```

---

## Class comparison

### SemanticKITTI 19 classes (outdoor, LiDAR)
road, sidewalk, parking, other-ground, building, fence, vegetation, trunk,
terrain, pole, traffic-sign, bicycle, motorcycle, car, truck, person, bicyclist,
motorcyclist, other-vehicle

### RadarScenes 11 classes (outdoor, radar)
STATIC (dominant), CAR, LARGE_VEHICLE, TWO_WHEELER, PEDESTRIAN,
PEDESTRIAN_GROUP, ANIMAL, OTHER_VEHICLE, BICYCLE, MOPED, NOISE

Key: far fewer classes (11 vs 19) because radar can't resolve many fine-grained
categories (can't tell trunk from pole from traffic sign at this resolution).
But it can detect moving objects — that's why PEDESTRIAN vs PEDESTRIAN_GROUP is
distinguishable (different velocity signatures).

---

## Dataset scale comparison

| Dataset | Sensor | Frames | Size | Classes |
|---------|--------|--------|------|---------|
| SemanticKITTI seq 00 | LiDAR | 4,541 | 8.8 GB | 19 |
| **RadarScenes** | Radar | 158,062 | **5.1 GB** | 11 |
| nuScenes (full, radar) | Radar+cam+LiDAR | 1000 scenes | 300 GB | 10 |
| TJ4DRadSet | 4D Radar | 7,757 | ~15 GB | 7 |
| K-Radar | 4D Radar | 35,000 | ~100 GB | 5 |

RadarScenes is the **only major dataset with per-point semantic segmentation labels
for radar** — hence the choice here. All others have 3D box labels only.

---

## Model comparison

| Model | mIoU (RadarScenes) | Notes |
|-------|-------------------|-------|
| PointNet (baseline) | ~30% | simplest possible |
| **PointNet++ (no vr)** | ~35–38% | ← good first result |
| **PointNet++ (+ vr)** | ~40–44% | ← +4 pts just from velocity |
| RPFA-Net | ~45% | radar-specific pillar attention |
| SRAL | ~52% | SOTA ~2024 |

The PointNet++ +velocity experiment is the most instructive first run:
train once with (x,y,z,rcs) and once with (x,y,z,vr,rcs), compare mIoU.
The gap proves empirically what the Doppler channel adds.

---

## What transfers from your LiDAR work

| Concept | LiDAR | Radar | Transfers? |
|---------|-------|-------|------------|
| mIoU metric | ✓ | ✓ | yes |
| Class imbalance | ✓ (road dominant) | ✓ (STATIC dominant) | yes |
| Class weighting | ✓ | ✓ | yes — same philosophy |
| 80/20 split principle | ✓ (by frame) | ✓ (by scene!) | yes, but scene-level |
| Point cloud paradigm | ✓ | ✓ | yes |
| Cylindrical voxels | ✓ | ✗ too sparse | no |
| Sparse U-Net | ✓ | ✗ | no |
| PointNet++ | side option | ✓ primary | yes |
| Sweep accumulation | not needed | ✓ mandatory | new concept |
| Velocity feature | ✗ | ✓ new channel | new concept |
