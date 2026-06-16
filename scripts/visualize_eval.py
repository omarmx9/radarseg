"""
Model-output report for the RadarScenes PointNet++ segmenter.

Radar segmentation is 2D by construction (classic radar measures no elevation,
z == 0), so the useful views of model output are aggregate / 2D, not a 3D scene.
This script runs the trained model over the val set at full point resolution and
produces two PNGs:

  eval_report.png
      • row-normalised 6x6 confusion matrix   (which classes get confused)
      • per-class IoU + accuracy bars          (what the model recovers vs misses)
      • feature-space scatter  vr x RCS        (how predictions use Doppler velocity)

  eval_errors.png
      • most-dynamic val windows in BEV, correct points greyed and
        mis-classified points highlighted by predicted class

Usage:
    python3 scripts/visualize_eval.py
    python3 scripts/visualize_eval.py --stride 3 --errors 8
    python3 scripts/visualize_eval.py --checkpoint work_dirs/best_with_velocity.pth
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

STATIC_CLASS = 5
NC = tr.N_CLASSES

# 6-class palette (matches scripts/visualize_pred.py)
PALETTE = np.array([
    [ 31, 119, 180],  # 0 CAR
    [214,  39,  40],  # 1 PEDESTRIAN
    [148, 103, 189],  # 2 PED_GROUP
    [ 44, 160,  44],  # 3 TWO_WHEELER
    [255, 127,  14],  # 4 LARGE_VEHICLE
    [200, 200, 200],  # 5 STATIC
], dtype=np.float32) / 255.0


def load_model(checkpoint, device):
    model = tr.PointNet2Seg(n_classes=NC, in_dim=5).to(device)
    model.load_state_dict(torch.load(checkpoint, map_location=device))
    model.eval()
    print(f'Loaded {checkpoint}')
    return model


def predict(model, pts, device):
    """Full-resolution forward pass for a single window. pts: [N,5] -> pred [N]."""
    with torch.no_grad():
        logits = model(torch.from_numpy(pts).unsqueeze(0).to(device))
        return logits.argmax(-1).squeeze(0).cpu().numpy()


def scan_val(model, prepared, device, stride, feat_cap):
    """Accumulate a confusion matrix + a capped feature-space sample over val."""
    val_txt = os.path.join(prepared, 'val.txt')
    base    = os.path.dirname(val_txt)
    files   = [os.path.join(base, l.strip()) for l in open(val_txt) if l.strip()]
    files   = files[::stride]

    conf = np.zeros((NC, NC), dtype=np.int64)
    feats = []   # (vr, rcs, pred, correct)
    print(f'Scanning {len(files)} val windows (stride {stride}) ...')
    for i, f in enumerate(files):
        d   = np.load(f)
        pts = d['points'].astype(np.float32)
        gt  = tr.LABEL_MAP[d['labels']]
        pr  = predict(model, pts, device)
        np.add.at(conf, (gt, pr), 1)
        feats.append(np.stack([pts[:, 3], pts[:, 4], pr, (pr == gt)], axis=1))
        if (i + 1) % 500 == 0:
            print(f'  {i + 1}/{len(files)}')

    feats = np.concatenate(feats, axis=0)
    if len(feats) > feat_cap:
        feats = feats[np.random.choice(len(feats), feat_cap, replace=False)]
    return conf, feats


def metrics_from_conf(conf):
    """Per-class IoU, per-class recall (accuracy), overall acc, mIoU."""
    tp   = np.diag(conf).astype(np.float64)
    row  = conf.sum(1)                       # gt totals
    col  = conf.sum(0)                       # pred totals
    iou  = np.where((row + col - tp) > 0, tp / (row + col - tp + 1e-9), np.nan)
    recall = np.where(row > 0, tp / (row + 1e-9), np.nan)
    overall = tp.sum() / conf.sum()
    miou = np.nanmean(iou)
    return iou, recall, overall, miou


def plot_report(conf, feats, iou, recall, miou, overall, out):
    fig, axes = plt.subplots(1, 3, figsize=(20, 6))

    # ---- panel 1: row-normalised confusion matrix ----
    cm = conf / conf.sum(1, keepdims=True).clip(min=1)
    ax = axes[0]
    im = ax.imshow(cm, cmap='Blues', vmin=0, vmax=1)
    ax.set_xticks(range(NC)); ax.set_yticks(range(NC))
    ax.set_xticklabels(tr.CLASS_NAMES, rotation=45, ha='right', fontsize=8)
    ax.set_yticklabels(tr.CLASS_NAMES, fontsize=8)
    ax.set_xlabel('predicted'); ax.set_ylabel('ground truth')
    ax.set_title('Confusion matrix (row-normalised)', fontweight='bold')
    for i in range(NC):
        for j in range(NC):
            v = cm[i, j]
            if v >= 0.005:
                ax.text(j, i, f'{v:.2f}', ha='center', va='center',
                        color='white' if v > 0.5 else 'black', fontsize=7)
    plt.colorbar(im, ax=ax, fraction=0.046)

    # ---- panel 2: per-class IoU + recall ----
    ax = axes[1]
    x = np.arange(NC); w = 0.4
    ax.bar(x - w/2, np.nan_to_num(iou),    w, label='IoU',    color=PALETTE)
    ax.bar(x + w/2, np.nan_to_num(recall), w, label='recall', color=PALETTE, alpha=0.45)
    ax.axhline(miou, ls='--', color='k', lw=1)
    ax.text(NC - 1, miou + 0.02, f'mIoU={miou*100:.1f}%', ha='right', fontsize=9)
    ax.set_xticks(x); ax.set_xticklabels(tr.CLASS_NAMES, rotation=45, ha='right', fontsize=8)
    ax.set_ylim(0, 1); ax.set_ylabel('score')
    ax.set_title(f'Per-class IoU & recall  ·  overall acc {overall*100:.1f}%',
                 fontweight='bold')
    ax.legend(fontsize=8); ax.grid(axis='y', alpha=0.3)

    # ---- panel 3: feature space vr x RCS coloured by predicted class ----
    ax = axes[2]
    vr, rcs, pr, ok = feats[:, 0], feats[:, 1], feats[:, 2].astype(int), feats[:, 3].astype(bool)
    order = np.argsort(pr == STATIC_CLASS)[::-1]      # dynamic on top
    ax.scatter(vr[order], rcs[order], c=PALETTE[pr[order]], s=6, alpha=0.5, linewidths=0)
    ax.axvline(0, color='grey', lw=0.8, ls=':')
    ax.set_xlim(-20, 20); ax.set_ylim(-30, 40)
    ax.set_xlabel('vr — Doppler velocity (m/s)'); ax.set_ylabel('RCS (dBsm)')
    ax.set_title('Feature space, coloured by prediction\n(STATIC clusters at vr≈0)',
                 fontweight='bold')
    handles = [mpatches.Patch(color=PALETTE[i], label=tr.CLASS_NAMES[i]) for i in range(NC)]
    ax.legend(handles=handles, fontsize=7, loc='upper right')

    plt.tight_layout()
    plt.savefig(out, dpi=130, bbox_inches='tight')
    print(f'Saved: {out}')


def plot_errors(model, prepared, device, n, out):
    """BEV of the most-dynamic windows: correct=grey, errors coloured by prediction."""
    val_txt = os.path.join(prepared, 'val.txt')
    base    = os.path.dirname(val_txt)
    files   = [os.path.join(base, l.strip()) for l in open(val_txt) if l.strip()]

    scored = []
    for f in files[::7]:
        lab = tr.LABEL_MAP[np.load(f)['labels']]
        scored.append((int((lab != STATIC_CLASS).sum()), f))
    scored.sort(reverse=True)
    chosen = [f for _, f in scored[:n]]

    cols = 3
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(6 * cols, 6 * rows), squeeze=False)

    for k, f in enumerate(chosen):
        ax  = axes[k // cols][k % cols]
        d   = np.load(f)
        pts = d['points'].astype(np.float32)
        gt  = tr.LABEL_MAP[d['labels']]
        pr  = predict(model, pts, device)
        x, y = pts[:, 0], pts[:, 1]
        wrong = pr != gt

        ax.scatter(x[~wrong], y[~wrong], c='0.8', s=10, linewidths=0, label='correct')
        ax.scatter(x[wrong],  y[wrong],  c=PALETTE[pr[wrong]], s=26,
                   edgecolors='k', linewidths=0.3)
        acc = (~wrong).mean() * 100
        ax.set_title(f'{os.path.basename(f)}\nacc {acc:.1f}%  ·  {wrong.sum()} errors',
                     fontsize=9)
        ax.set_aspect('equal'); ax.set_xlim(-40, 40); ax.set_ylim(-40, 40)
        ax.set_xlabel('x (m)'); ax.set_ylabel('y (m)'); ax.grid(alpha=0.2)

    for k in range(n, rows * cols):
        axes[k // cols][k % cols].axis('off')

    handles = [mpatches.Patch(color=PALETTE[i], label=tr.CLASS_NAMES[i]) for i in range(NC)]
    fig.legend(handles=handles, loc='upper center', ncol=NC, fontsize=9,
               bbox_to_anchor=(0.5, 1.0), title='mis-predicted as')
    plt.tight_layout(rect=[0, 0, 1, 0.97])
    plt.savefig(out, dpi=130, bbox_inches='tight')
    print(f'Saved: {out}')


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--checkpoint', default=os.path.join(tr.WORK_DIR, 'best_with_velocity.pth'))
    ap.add_argument('--prepared',   default=tr.PREPARED)
    ap.add_argument('--stride',     type=int, default=5, help='subsample val windows for the scan')
    ap.add_argument('--errors',     type=int, default=6, help='# windows in the error BEV grid')
    ap.add_argument('--feat-cap',   type=int, default=40000, help='max points in feature scatter')
    ap.add_argument('--out',        default=os.path.join(tr.WORK_DIR, 'viz'))
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model  = load_model(args.checkpoint, device)

    conf, feats = scan_val(model, args.prepared, device, args.stride, args.feat_cap)
    iou, recall, overall, miou = metrics_from_conf(conf)

    print('\nPer-class IoU:')
    for c in range(NC):
        print(f'  {tr.CLASS_NAMES[c]:<14s} IoU={iou[c]*100:5.1f}%  recall={recall[c]*100:5.1f}%')
    print(f'  mIoU={miou*100:.2f}%   overall acc={overall*100:.2f}%')

    plot_report(conf, feats, iou, recall, miou, overall,
                os.path.join(args.out, 'eval_report.png'))
    plot_errors(model, args.prepared, device, args.errors,
                os.path.join(args.out, 'eval_errors.png'))


if __name__ == '__main__':
    main()
