"""
Fused visualization: synchronized camera image + radar BEV GT/prediction.

For each selected val window, shows 3 panels:
  [Camera image]  [Ground-truth BEV]  [Prediction BEV]

The camera frame is matched to the radar sweep window's median timestamp
by reopening the source H5 file (sequence name + window index are encoded
in the .npz filename, e.g. sequence_5_000045.npz → seq 5, window 45).

Usage:
    python3 scripts/visualize_cam.py
    python3 scripts/visualize_cam.py --n 8
    python3 scripts/visualize_cam.py --checkpoint work_dirs/best_with_velocity.pth
"""
import argparse, os, importlib.util
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location('tr', os.path.join(HERE, 'train.py'))
tr = importlib.util.module_from_spec(spec); spec.loader.exec_module(tr)

RADAR_DATA = os.path.expanduser(
    '~/Autonomy/radarseg/data/radarscenes/RadarScenes/data')

PALETTE = np.array([
    [ 31, 119, 180],   # 0 CAR            blue
    [214,  39,  40],   # 1 PEDESTRIAN     red
    [148, 103, 189],   # 2 PED_GROUP      purple
    [ 44, 160,  44],   # 3 TWO_WHEELER    green
    [255, 127,  14],   # 4 LARGE_VEHICLE  orange
    [200, 200, 200],   # 5 STATIC         light grey
], dtype=np.float32) / 255.0


def parse_npz_name(npz_path):
    """'…/sequence_5_000045.npz' → ('sequence_5', 45)"""
    base = os.path.basename(npz_path).replace('.npz', '')
    # last segment after second underscore is window index
    parts = base.rsplit('_', 1)
    seq_name = parts[0]          # e.g. sequence_5
    win_idx  = int(parts[1])     # e.g. 45
    return seq_name, win_idx


def find_camera_frame(seq_name, win_idx, n_sweeps=5):
    """Return (PIL.Image, sync_error_ms) for the camera frame closest to this window."""
    try:
        import h5py
    except ImportError:
        return None, None

    h5_path = os.path.join(RADAR_DATA, seq_name, 'radar_data.h5')
    cam_dir  = os.path.join(RADAR_DATA, seq_name, 'camera')

    if not os.path.isfile(h5_path) or not os.path.isdir(cam_dir):
        return None, None

    with h5py.File(h5_path, 'r') as f:
        all_ts = np.unique(f['radar_data']['timestamp'][:])

    start = win_idx * n_sweeps
    end   = start + n_sweeps
    if end > len(all_ts):
        return None, None

    med_ts = int(np.median(all_ts[start:end]))

    cam_files = sorted([
        f for f in os.listdir(cam_dir) if f.endswith('.jpg')
    ])
    if not cam_files:
        return None, None

    cam_ts = np.array([int(f.split('.')[0]) for f in cam_files])
    nearest_idx = int(np.argmin(np.abs(cam_ts - med_ts)))
    sync_err_ms = abs(cam_ts[nearest_idx] - med_ts) / 1e3

    img_path = os.path.join(cam_dir, cam_files[nearest_idx])
    return Image.open(img_path), sync_err_ms


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--checkpoint', default=os.path.join(tr.WORK_DIR, 'best_with_velocity.pth'))
    ap.add_argument('--prepared',   default=tr.PREPARED)
    ap.add_argument('--n',          type=int, default=6, help='number of example windows')
    ap.add_argument('--n-points',   type=int, default=1024)
    ap.add_argument('--n-sweeps',   type=int, default=5)
    ap.add_argument('--out',        default=os.path.join(tr.WORK_DIR, 'viz'))
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    model = tr.PointNet2Seg(n_classes=tr.N_CLASSES, in_dim=5).to(dev)
    model.load_state_dict(torch.load(args.checkpoint, map_location=dev))
    model.eval()
    print(f'Loaded {args.checkpoint}')

    val_txt = os.path.join(args.prepared, 'val.txt')
    base    = os.path.dirname(val_txt)
    files   = [os.path.join(base, l.strip()) for l in open(val_txt) if l.strip()]

    # rank by dynamic-point count (pick most informative windows)
    scored = []
    for f in files[::7]:
        lab = tr.LABEL_MAP[np.load(f)['labels']]
        scored.append((int((lab != 5).sum()), f))
    scored.sort(reverse=True)
    chosen = [f for _, f in scored[:args.n]]
    print(f'Selected {len(chosen)} windows')

    rows = len(chosen)
    fig, axes = plt.subplots(rows, 3, figsize=(18, 5 * rows),
                             gridspec_kw={'width_ratios': [2, 1, 1]},
                             squeeze=False)

    for r, f in enumerate(chosen):
        seq_name, win_idx = parse_npz_name(f)

        data  = np.load(f)
        pts   = data['points'].astype(np.float32)
        gt    = tr.LABEL_MAP[data['labels']]

        N   = len(pts)
        idx = np.random.choice(N, args.n_points, replace=N < args.n_points)
        pts_s, gt_s = pts[idx], gt[idx]

        with torch.no_grad():
            logits = model(torch.from_numpy(pts_s).unsqueeze(0).to(dev))
            pred_s = logits.argmax(-1).squeeze(0).cpu().numpy()

        x, y = pts_s[:, 0], pts_s[:, 1]

        # --- column 0: camera image ---
        cam_img, sync_ms = find_camera_frame(seq_name, win_idx, n_sweeps=args.n_sweeps)
        ax_cam = axes[r][0]
        if cam_img is not None:
            ax_cam.imshow(cam_img)
            ax_cam.set_title(f'{seq_name}  win {win_idx}  (cam sync ±{sync_ms:.0f} ms)',
                             fontsize=9)
        else:
            ax_cam.text(0.5, 0.5, 'camera\nnot found', ha='center', va='center',
                        transform=ax_cam.transAxes, fontsize=12, color='grey')
            ax_cam.set_title(f'{seq_name}  win {win_idx}', fontsize=9)
        ax_cam.axis('off')

        # --- columns 1 & 2: BEV GT / prediction ---
        for c, (lab, title) in enumerate([(gt_s, 'GT'), (pred_s, 'Pred')]):
            ax = axes[r][c + 1]
            order = np.argsort(lab == 5)[::-1]   # static first, dynamic on top
            ax.scatter(x[order], y[order], c=PALETTE[lab[order]], s=20, linewidths=0)
            ax.set_title(title, fontsize=9)
            ax.set_aspect('equal')
            ax.set_xlabel('x (m)', fontsize=7); ax.set_ylabel('y (m)', fontsize=7)
            ax.set_xlim(-40, 40); ax.set_ylim(-40, 40)
            ax.tick_params(labelsize=7)
            ax.grid(alpha=0.2)

    handles = [mpatches.Patch(color=PALETTE[i], label=tr.CLASS_NAMES[i])
               for i in range(tr.N_CLASSES)]
    fig.legend(handles=handles, loc='upper center', ncol=6, fontsize=9,
               bbox_to_anchor=(0.5, 1.0))
    plt.tight_layout(rect=[0, 0, 1, 0.98])
    out = os.path.join(args.out, 'cam_fused.png')
    plt.savefig(out, dpi=130, bbox_inches='tight')
    print(f'Saved: {out}')


if __name__ == '__main__':
    main()
