"""
PointNet++ semantic segmentation for RadarScenes.

Architecture: 3 SetAbstraction + 3 FeaturePropagation + head → 11 classes
Input per point: [x, y, z, vr_compensated, rcs]  (5-dim, or 4-dim with --no-velocity)

Usage:
    python3 scripts/train.py                     # full 5-feature training
    python3 scripts/train.py --no-velocity       # ablation: drop Doppler channel
    python3 scripts/train.py --eval-only --checkpoint work_dirs/best_with_velocity.pth
"""

import argparse, os, sys, csv, time, random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# Official RadarScenes 6-class mapping (radar_scenes devkit ClassificationLabel).
# The raw 12 labels are too imbalanced (TRAIN/ANIMAL/LARGE_VEHICLE each <0.1% of
# points) — the benchmark merges rare classes and maps non-objects to STATIC.
#
#   raw label_id (0-11)              -> reduced class
#   0  car            -> 0 CAR
#   1  large_vehicle  -> 4 LARGE_VEHICLE
#   2  truck          -> 4 LARGE_VEHICLE
#   3  bus            -> 4 LARGE_VEHICLE
#   4  train          -> 5 STATIC
#   5  bicycle        -> 3 TWO_WHEELER
#   6  moto two-wheel -> 3 TWO_WHEELER
#   7  pedestrian     -> 1 PEDESTRIAN
#   8  ped_group      -> 2 PED_GROUP
#   9  animal         -> 5 STATIC
#   10 other_dynamic  -> 5 STATIC
#   11 static         -> 5 STATIC
LABEL_MAP = np.array([0, 4, 4, 4, 5, 3, 3, 1, 2, 5, 5, 5], dtype=np.int64)

CLASS_NAMES = [
    'CAR',            # 0
    'PEDESTRIAN',     # 1
    'PED_GROUP',      # 2
    'TWO_WHEELER',    # 3
    'LARGE_VEHICLE',  # 4  (car/truck/bus/large merged)
    'STATIC',         # 5  (+ train/animal/other — background, ~85% of points)
]
N_CLASSES = len(CLASS_NAMES)   # 6

# Inverse-frequency weights: STATIC dominates (~93% of points) → down-weight hard,
# and push much harder on the rare dynamic classes (each <0.1% of points).
CLASS_WEIGHTS = torch.tensor([
    1.0,    # CAR            (~4%   of points)
    15.0,   # PEDESTRIAN     (~0.05%)
    12.0,   # PED_GROUP      (~0.04%)
    10.0,   # TWO_WHEELER    (~0.09%)
    3.0,    # LARGE_VEHICLE  (~2.7%)
    0.1,    # STATIC         (~93%)
], dtype=torch.float32)

PREPARED  = os.path.expanduser('~/Autonomy/radarseg/data/prepared')
WORK_DIR  = os.path.expanduser('~/Autonomy/radarseg/work_dirs')

# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

class RadarDataset(Dataset):
    """
    Loads .npz sweep files produced by scripts/prepare.py.
    Each file contains:
        points  : float32 [N, 5]  (x, y, z, vr_compensated, rcs)
        labels  : int64   [N]
    """

    def __init__(self, split_file, n_points=1024, use_velocity=True):
        base = os.path.dirname(split_file)   # paths in txt are relative to prepared/
        with open(split_file) as f:
            self.files = [os.path.join(base, l.strip()) for l in f if l.strip()]
        self.n_points    = n_points
        self.use_velocity = use_velocity

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        data   = np.load(self.files[idx])
        pts    = data['points'].astype(np.float32)   # [N, 5]
        labels = data['labels'].astype(np.int64)      # [N]  raw 0-11
        labels = LABEL_MAP[labels]                    # → reduced 0-5

        # subsample / pad to fixed size
        N = len(pts)
        if N >= self.n_points:
            chosen = np.random.choice(N, self.n_points, replace=False)
        else:
            chosen = np.random.choice(N, self.n_points, replace=True)
        pts    = pts[chosen]
        labels = labels[chosen]

        if not self.use_velocity:
            # drop vr_compensated (col 3), keep x,y,z,rcs
            pts = np.concatenate([pts[:, :3], pts[:, 4:5]], axis=1)  # [N, 4]

        return torch.from_numpy(pts), torch.from_numpy(labels)


# ---------------------------------------------------------------------------
# Geometry helpers
# ---------------------------------------------------------------------------

def farthest_point_sample(xyz, npoint):
    """
    xyz    : [B, N, 3]
    npoint : int
    returns: [B, npoint]  indices of sampled points
    """
    B, N, _ = xyz.shape
    device   = xyz.device
    idx      = torch.zeros(B, npoint, dtype=torch.long, device=device)
    dist     = torch.full((B, N), 1e10, device=device)
    farthest = torch.randint(0, N, (B,), dtype=torch.long, device=device)

    for i in range(npoint):
        idx[:, i] = farthest
        centroid   = xyz[torch.arange(B), farthest].unsqueeze(1)  # [B,1,3]
        d          = ((xyz - centroid) ** 2).sum(-1)               # [B,N]
        dist       = torch.min(dist, d)
        farthest   = dist.max(dim=1)[1]
    return idx


def index_points(pts, idx):
    """
    pts : [B, N, C]
    idx : [B, S]  or  [B, S, K]
    """
    B    = pts.shape[0]
    device = pts.device
    shape = idx.shape
    flat  = idx.reshape(B, -1)
    out   = pts[torch.arange(B, device=device).unsqueeze(1), flat]
    return out.reshape(*shape, pts.shape[-1])


def ball_query(xyz, new_xyz, radius, nsample):
    """
    xyz     : [B, N, 3]   all points
    new_xyz : [B, M, 3]   query centroids
    returns : [B, M, nsample]  indices (padded with 0 for empty balls)
    """
    B, N, _ = xyz.shape
    M        = new_xyz.shape[1]
    device   = xyz.device

    # pairwise distances [B, M, N]
    dists = torch.cdist(new_xyz, xyz)   # [B, M, N]

    # mask points outside radius
    idx   = torch.arange(N, device=device).unsqueeze(0).unsqueeze(0).expand(B, M, N)
    mask  = dists > radius
    dists[mask] = 1e10

    # take nsample closest
    _, sorted_idx = dists.sort(dim=-1)          # [B, M, N]
    group_idx     = sorted_idx[:, :, :nsample]  # [B, M, nsample]

    # pad with centroid index if ball has < nsample points
    pad_idx = group_idx[:, :, 0:1].expand_as(group_idx)
    empty   = (dists.sort(dim=-1)[0][:, :, :nsample] > radius)
    group_idx[empty] = pad_idx[empty]

    return group_idx


def three_nn_interpolate(xyz1, xyz2, feat2):
    """
    Interpolate features from xyz2 to xyz1 using inverse-distance 3-NN.
    xyz1  : [B, N1, 3]
    xyz2  : [B, N2, 3]
    feat2 : [B, N2, C]
    returns: [B, N1, C]
    """
    dists = torch.cdist(xyz1, xyz2)                    # [B, N1, N2]
    dists, idx = dists.topk(3, dim=-1, largest=False)  # [B, N1, 3]

    dists = dists.clamp(min=1e-10)
    w     = 1.0 / dists                                # [B, N1, 3]
    w     = w / w.sum(dim=-1, keepdim=True)            # normalise

    # gather features: [B, N1, 3, C]
    B, N1, _ = xyz1.shape
    N2, C    = feat2.shape[1], feat2.shape[2]
    device   = xyz1.device

    flat_idx  = idx.reshape(B, -1)                                   # [B, N1*3]
    gathered  = feat2[torch.arange(B, device=device).unsqueeze(1), flat_idx]
    gathered  = gathered.reshape(B, N1, 3, C)                        # [B, N1, 3, C]

    out = (w.unsqueeze(-1) * gathered).sum(dim=2)                    # [B, N1, C]
    return out


# ---------------------------------------------------------------------------
# PointNet++ modules
# ---------------------------------------------------------------------------

class SharedMLP(nn.Sequential):
    def __init__(self, dims):
        layers = []
        for i in range(len(dims) - 1):
            layers += [
                nn.Linear(dims[i], dims[i+1], bias=False),
                nn.BatchNorm1d(dims[i+1]),
                nn.ReLU(inplace=True),
            ]
        super().__init__(*layers)

    def forward(self, x):
        # x: [B, M, K, C]  → apply MLP point-wise
        B, M, K, C = x.shape
        x = x.reshape(B * M * K, C)
        for layer in self:
            if isinstance(layer, nn.BatchNorm1d) and x.shape[0] == 1:
                x = x  # skip BN for single-sample edge case
            else:
                x = layer(x)
        return x.reshape(B, M, K, -1)


class SetAbstraction(nn.Module):
    def __init__(self, npoint, radius, nsample, in_dim, mlp_dims):
        super().__init__()
        self.npoint  = npoint
        self.radius  = radius
        self.nsample = nsample
        self.mlp     = SharedMLP([in_dim] + mlp_dims)

    def forward(self, xyz, feat):
        """
        xyz  : [B, N, 3]
        feat : [B, N, C] or None (first SA layer)
        returns new_xyz [B, M, 3], new_feat [B, M, mlp_dims[-1]]
        """
        B, N, _ = xyz.shape
        M        = self.npoint

        fps_idx  = farthest_point_sample(xyz, M)          # [B, M]
        new_xyz  = index_points(xyz, fps_idx)             # [B, M, 3]

        group_idx = ball_query(xyz, new_xyz, self.radius, self.nsample)  # [B, M, K]
        grouped_xyz = index_points(xyz, group_idx)        # [B, M, K, 3]
        grouped_xyz -= new_xyz.unsqueeze(2)               # local coords

        if feat is not None:
            grouped_feat = index_points(feat, group_idx)  # [B, M, K, C]
            grouped = torch.cat([grouped_xyz, grouped_feat], dim=-1)
        else:
            grouped = grouped_xyz                         # [B, M, K, 3]

        new_feat = self.mlp(grouped).max(dim=2)[0]       # [B, M, C']
        return new_xyz, new_feat


class FeaturePropagation(nn.Module):
    def __init__(self, in_dim, mlp_dims):
        super().__init__()
        layers = []
        dims   = [in_dim] + mlp_dims
        for i in range(len(dims) - 1):
            layers += [
                nn.Linear(dims[i], dims[i+1], bias=False),
                nn.BatchNorm1d(dims[i+1]),
                nn.ReLU(inplace=True),
            ]
        self.mlp = nn.Sequential(*layers)

    def forward(self, xyz1, xyz2, feat1, feat2):
        """
        xyz1  : [B, N1, 3]   (denser layer — target)
        xyz2  : [B, N2, 3]   (coarser layer — source)
        feat1 : [B, N1, C1]  skip connection (may be None for first layer)
        feat2 : [B, N2, C2]  features to interpolate
        """
        interp = three_nn_interpolate(xyz1, xyz2, feat2)  # [B, N1, C2]

        if feat1 is not None:
            x = torch.cat([feat1, interp], dim=-1)        # [B, N1, C1+C2]
        else:
            x = interp

        B, N1, C = x.shape
        x = x.reshape(B * N1, C)
        x = self.mlp(x)
        return x.reshape(B, N1, -1)


# ---------------------------------------------------------------------------
# Full segmentation model
# ---------------------------------------------------------------------------

class PointNet2Seg(nn.Module):
    def __init__(self, n_classes=11, in_dim=5):
        super().__init__()
        feat_dim = in_dim - 3   # xyz is always 3; features = remaining dims

        # Set Abstraction
        self.sa1 = SetAbstraction(npoint=256, radius=0.5,  nsample=16,
                                   in_dim=3 + feat_dim,  mlp_dims=[32,  32,  64])
        self.sa2 = SetAbstraction(npoint=128, radius=1.0,  nsample=32,
                                   in_dim=3 + 64,         mlp_dims=[64,  64,  128])
        self.sa3 = SetAbstraction(npoint=64,  radius=2.0,  nsample=64,
                                   in_dim=3 + 128,        mlp_dims=[128, 128, 256])

        # Feature Propagation (bottom-up)
        self.fp3 = FeaturePropagation(in_dim=256 + 128, mlp_dims=[256, 256])
        self.fp2 = FeaturePropagation(in_dim=256 + 64,  mlp_dims=[128, 128])
        self.fp1 = FeaturePropagation(in_dim=128 + feat_dim, mlp_dims=[128, 128, 64])

        self.head = nn.Sequential(
            nn.Linear(64, 32),
            nn.BatchNorm1d(32),
            nn.ReLU(inplace=True),
            nn.Dropout(0.4),
            nn.Linear(32, n_classes),
        )

    def forward(self, x):
        """
        x : [B, N, in_dim]  (xyz + features)
        returns: [B, N, n_classes] logits
        """
        B, N, _ = x.shape
        xyz0    = x[:, :, :3]
        feat0   = x[:, :, 3:] if x.shape[-1] > 3 else None  # [B, N, feat_dim]

        xyz1, feat1 = self.sa1(xyz0, feat0)
        xyz2, feat2 = self.sa2(xyz1, feat1)
        xyz3, feat3 = self.sa3(xyz2, feat2)

        feat2_up = self.fp3(xyz2, xyz3, feat2, feat3)   # [B, 128, 256]
        feat1_up = self.fp2(xyz1, xyz2, feat1, feat2_up)
        feat0_up = self.fp1(xyz0, xyz1, feat0, feat1_up)  # [B, N, 64]

        B2, N2, C2 = feat0_up.shape
        logits = self.head(feat0_up.reshape(B2 * N2, C2))
        return logits.reshape(B2, N2, -1)


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def compute_miou(preds, labels, n_classes):
    """preds, labels: 1-D int tensors"""
    ious = []
    for c in range(n_classes):
        pred_c  = preds  == c
        label_c = labels == c
        inter   = (pred_c & label_c).sum().item()
        union   = (pred_c | label_c).sum().item()
        if union == 0:
            continue
        ious.append(inter / union)
    return float(np.mean(ious)) if ious else 0.0


# ---------------------------------------------------------------------------
# Training / evaluation loops
# ---------------------------------------------------------------------------

def run_epoch(model, loader, optimizer, criterion, device, train=True):
    model.train() if train else model.eval()
    total_loss = 0.0
    correct    = 0
    total      = 0
    all_preds  = []
    all_labels = []

    ctx = torch.enable_grad() if train else torch.no_grad()
    with ctx:
        for pts, labels in loader:
            pts    = pts.to(device)       # [B, N, in_dim]
            labels = labels.to(device)    # [B, N]

            logits = model(pts)           # [B, N, C]
            B, N, C = logits.shape
            loss   = criterion(logits.reshape(B * N, C), labels.reshape(B * N))

            if train:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            preds = logits.argmax(dim=-1)  # [B, N]
            total_loss += loss.item() * B
            correct    += (preds == labels).sum().item()
            total      += B * N
            all_preds.append(preds.reshape(-1).cpu())
            all_labels.append(labels.reshape(-1).cpu())

    all_preds  = torch.cat(all_preds)
    all_labels = torch.cat(all_labels)
    miou = compute_miou(all_preds, all_labels, N_CLASSES)
    return total_loss / max(len(loader.dataset), 1), correct / max(total, 1), miou


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--epochs',      type=int,   default=50)
    parser.add_argument('--batch-size',  type=int,   default=64)
    parser.add_argument('--lr',          type=float, default=2.5e-3)
    parser.add_argument('--n-points',    type=int,   default=1024)
    parser.add_argument('--no-velocity', action='store_true',
                        help='drop vr_compensated channel (Doppler ablation)')
    parser.add_argument('--val-interval', type=int, default=1,
                        help='run validation every N epochs (also always on last epoch)')
    parser.add_argument('--eval-only',   action='store_true')
    parser.add_argument('--checkpoint',  default=None)
    parser.add_argument('--prepared',    default=PREPARED,
                        help='dir containing train.txt / val.txt')
    parser.add_argument('--work-dir',    default=WORK_DIR)
    args = parser.parse_args()

    use_velocity = not args.no_velocity
    tag          = 'with_velocity' if use_velocity else 'no_velocity'
    in_dim       = 5 if use_velocity else 4

    os.makedirs(args.work_dir, exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Device: {device}  |  tag: {tag}  |  in_dim: {in_dim}')

    # ---- data ----
    train_file = os.path.join(args.prepared, 'train.txt')
    val_file   = os.path.join(args.prepared, 'val.txt')

    if not os.path.isfile(train_file):
        sys.exit(f'Split file not found: {train_file}\nRun: make prepare')

    train_ds = RadarDataset(train_file, n_points=args.n_points, use_velocity=use_velocity)
    val_ds   = RadarDataset(val_file,   n_points=args.n_points, use_velocity=use_velocity)
    train_dl = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                          num_workers=4, pin_memory=True, drop_last=True)
    val_dl   = DataLoader(val_ds,   batch_size=args.batch_size, shuffle=False,
                          num_workers=4, pin_memory=True)

    print(f'Train: {len(train_ds)} sweeps   Val: {len(val_ds)} sweeps')

    # ---- model ----
    model = PointNet2Seg(n_classes=N_CLASSES, in_dim=in_dim).to(device)  # 12 classes
    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f'Parameters: {total_params:,}')

    weights   = CLASS_WEIGHTS.to(device)
    criterion = nn.CrossEntropyLoss(weight=weights, ignore_index=-1)

    if args.checkpoint:
        ckpt = torch.load(args.checkpoint, map_location=device)
        model.load_state_dict(ckpt)
        print(f'Loaded checkpoint: {args.checkpoint}')

    if args.eval_only:
        _, acc, miou = run_epoch(model, val_dl, None, criterion, device, train=False)
        print(f'Val acc={acc*100:.2f}%  mIoU={miou*100:.2f}%')
        return

    # ---- training ----
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    csv_path   = os.path.join(args.work_dir, f'log_{tag}.csv')
    best_miou  = 0.0
    best_path  = os.path.join(args.work_dir, f'best_{tag}.pth')
    latest_path = os.path.join(args.work_dir, f'latest_{tag}.pth')

    with open(csv_path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['epoch', 'train_loss', 'train_acc', 'val_loss', 'val_miou'])

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        tr_loss, tr_acc, _ = run_epoch(model, train_dl, optimizer, criterion, device, train=True)
        scheduler.step()

        # validation is expensive on a big val set — only run it periodically + on last epoch
        do_val = (epoch % args.val_interval == 0) or (epoch == args.epochs)
        if do_val:
            va_loss, va_acc, va_iou = run_epoch(model, val_dl, None, criterion, device, train=False)
        else:
            va_loss, va_iou = float('nan'), float('nan')

        elapsed = time.time() - t0
        val_str = f'val_mIoU={va_iou*100:.2f}%' if do_val else 'val_mIoU=  --  '
        print(f'Epoch {epoch:3d}/{args.epochs}  '
              f'tr_loss={tr_loss:.4f}  tr_acc={tr_acc*100:.1f}%  '
              f'{val_str}  ({elapsed:.0f}s)')

        torch.save(model.state_dict(), latest_path)
        if do_val and va_iou > best_miou:
            best_miou = va_iou
            torch.save(model.state_dict(), best_path)
            print(f'  ** New best mIoU: {best_miou*100:.2f}%  saved to {best_path}')

        with open(csv_path, 'a', newline='') as f:
            writer = csv.writer(f)
            writer.writerow([epoch, f'{tr_loss:.4f}', f'{tr_acc:.4f}',
                             f'{va_loss:.4f}', f'{va_iou:.4f}'])

    print(f'\nTraining done. Best val mIoU ({tag}): {best_miou*100:.2f}%')
    print(f'Checkpoints in: {args.work_dir}')
    print(f'Log: {csv_path}')


if __name__ == '__main__':
    main()
