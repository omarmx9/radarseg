# PointNet++ config for RadarScenes semantic segmentation.
#
# The 12 raw RadarScenes labels are mapped to 6 classes before training
# (see LABEL_MAP in scripts/train.py). Rare classes (animal, train, other)
# are folded into STATIC; large_vehicle/truck/bus are merged.
#
#   class 0  CAR
#   class 1  PEDESTRIAN
#   class 2  PED_GROUP
#   class 3  TWO_WHEELER
#   class 4  LARGE_VEHICLE
#   class 5  STATIC          (~93% of points — down-weighted hard)

num_classes = 6

# input features per point: x, y, z, vr_compensated, rcs
# z is always 0 for classic 2D radar; kept for architectural compatibility
in_channels = 5

# Set Abstraction stages: (npoint, radius_m, nsample)
set_abstraction = [
    (256, 0.5, 16),
    (128, 1.0, 32),
    ( 64, 2.0, 64),
]

# MLP widths per SA stage
mlp_channels = [
    [32,  32,  64],
    [64,  64,  128],
    [128, 128, 256],
]

# Feature Propagation MLP widths (bottom-up)
fp_channels = [
    [256, 256],   # fp3
    [128, 128],   # fp2
    [128, 128, 64],  # fp1
]

# Points sampled per window during training
n_points = 1024

# Inverse-frequency class weights (STATIC dominates ~93% of points)
class_weights = [
    1.0,   # CAR
    15.0,  # PEDESTRIAN
    12.0,  # PED_GROUP
    10.0,  # TWO_WHEELER
    3.0,   # LARGE_VEHICLE
    0.1,   # STATIC
]

lr          = 2.5e-3
epochs      = 50
batch_size  = 64
