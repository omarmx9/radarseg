"""
Visualise the trained PointNet++ on RadarScenes: ground-truth vs prediction (BEV).

Picks val windows that actually contain dynamic objects (not all-STATIC) so the
plots are informative, runs the with-velocity model, and saves side-by-side
bird's-eye-view scatter plots coloured by the 6-class scheme.

Usage:
    python3 scripts/visualize_pred.py                 # 6 most-dynamic val windows
    python3 scripts/visualize_pred.py --n 12          # more examples
    python3 scripts/visualize_pred.py --checkpoint work_dirs/best_with_velocity.pth
"""
import argparse, os, importlib.util
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location('tr', os.path.join(HERE, 'train.py'))
tr = importlib.util.module_from_spec(spec); spec.loader.exec_module(tr)

# 6-class palette (matches train.py CLASS_NAMES order)
PALETTE = np.array([
    [ 31, 119, 180],  # 0 CAR            blue
    [214,  39,  40],  # 1 PEDESTRIAN     red
    [148, 103, 189],  # 2 PED_GROUP      purple
    [ 44, 160,  44],  # 3 TWO_WHEELER    green
    [255, 127,  14],  # 4 LARGE_VEHICLE  orange
    [200, 200, 200],  # 5 STATIC         light grey
], dtype=np.float32) / 255.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--checkpoint', default=os.path.join(tr.WORK_DIR, 'best_with_velocity.pth'))
    ap.add_argument('--prepared',   default=tr.PREPARED)
    ap.add_argument('--n',          type=int, default=6, help='number of example windows')
    ap.add_argument('--n-points',   type=int, default=1024)
    ap.add_argument('--out',        default=os.path.join(tr.WORK_DIR, 'viz'))
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    model = tr.PointNet2Seg(n_classes=tr.N_CLASSES, in_dim=5).to(dev)
    model.load_state_dict(torch.load(args.checkpoint, map_location=dev))
    model.eval()
    print(f'Loaded {args.checkpoint}')

    # rank val windows by dynamic-point count (label != STATIC=5) so plots are interesting
    val_txt = os.path.join(args.prepared, 'val.txt')
    base    = os.path.dirname(val_txt)
    files   = [os.path.join(base, l.strip()) for l in open(val_txt) if l.strip()]

    scored = []
    for f in files[::7]:                      # subsample for speed when scanning
        lab = tr.LABEL_MAP[np.load(f)['labels']]
        scored.append((int((lab != 5).sum()), f))
    scored.sort(reverse=True)
    chosen = [f for _, f in scored[:args.n]]
    print(f'Selected {len(chosen)} windows with the most dynamic points')

    cols = 2
    rows = len(chosen)
    fig, axes = plt.subplots(rows, cols, figsize=(12, 5 * rows), squeeze=False)

    for r, f in enumerate(chosen):
        data = np.load(f)
        pts  = data['points'].astype(np.float32)        # [N,5]
        gt   = tr.LABEL_MAP[data['labels']]             # [N] 0-5

        # fixed-size sample to match training
        N = len(pts)
        idx = (np.random.choice(N, args.n_points, replace=N < args.n_points))
        pts_s, gt_s = pts[idx], gt[idx]

        with torch.no_grad():
            logits = model(torch.from_numpy(pts_s).unsqueeze(0).to(dev))
            pred_s = logits.argmax(-1).squeeze(0).cpu().numpy()

        x, y = pts_s[:, 0], pts_s[:, 1]
        for c, (ax, lab, title) in enumerate([
                (axes[r][0], gt_s,   'Ground truth'),
                (axes[r][1], pred_s, 'Prediction')]):
            # draw static first (background), dynamic on top
            order = np.argsort(lab == 5)[::-1]
            ax.scatter(x[order], y[order], c=PALETTE[lab[order]], s=18, linewidths=0)
            ax.set_title(f'{title}  —  {os.path.basename(f)}', fontsize=9)
            ax.set_aspect('equal'); ax.set_xlabel('x (m)'); ax.set_ylabel('y (m)')
            ax.set_xlim(-40, 40); ax.set_ylim(-40, 40)
            ax.grid(alpha=0.2)

    handles = [mpatches.Patch(color=PALETTE[i], label=tr.CLASS_NAMES[i])
               for i in range(tr.N_CLASSES)]
    fig.legend(handles=handles, loc='upper center', ncol=6, fontsize=9,
               bbox_to_anchor=(0.5, 1.0))
    plt.tight_layout(rect=[0, 0, 1, 0.98])
    out = os.path.join(args.out, 'pred_vs_gt.png')
    plt.savefig(out, dpi=130, bbox_inches='tight')
    print(f'Saved: {out}')


if __name__ == '__main__':
    main()
