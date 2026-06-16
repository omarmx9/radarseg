"""
Convert RadarScenes HDF5 → sweep-accumulated .npz files + official train/val split.

Label mapping (from RadarScenes Readme):
    0: CAR             1: LARGE_VEHICLE   2: TRUCK
    3: BUS             4: TRAIN           5: BICYCLE
    6: TWO_WHEELER     7: PEDESTRIAN      8: PEDESTRIAN_GROUP
    9: ANIMAL          10: OTHER_DYNAMIC  11: STATIC

Each .npz output:
    points : float32 [N, 5]  (x, y, 0, vr_compensated, rcs)  z is always 0 — radar is 2D
    labels : int32   [N]     (0–11)

Output structure:
    data/prepared/
    ├── train/   sequence_1_000000.npz ...
    ├── val/     sequence_5_000000.npz ...
    ├── train.txt
    └── val.txt

Train/val split comes from the official sequences.json (category: train / validation).
Sweep accumulation: stack n_sweeps consecutive timestamps → ~n_sweeps × 200 pts per window.

Usage:
    python3 scripts/prepare.py
    python3 scripts/prepare.py --data-root /path/to/RadarScenes/data --n-sweeps 5
"""

import argparse, os, sys, json
import numpy as np


RADAR_DATA_DEFAULT = os.path.expanduser(
    '~/Autonomy/radarseg/data/radarscenes/RadarScenes/data')
PREPARED_DEFAULT   = os.path.expanduser(
    '~/Autonomy/radarseg/data/prepared')


def load_split(data_root):
    """Return {seq_name: 'train'|'val'} from the official sequences.json."""
    seq_json = os.path.join(data_root, 'sequences.json')
    if not os.path.isfile(seq_json):
        sys.exit(f'sequences.json not found at {seq_json}')
    meta = json.load(open(seq_json))
    seqs = meta.get('sequences', meta)  # handle both wrapper and bare dict
    split = {}
    for name, info in seqs.items():
        cat = info.get('category', 'train')
        split[name] = 'val' if cat == 'validation' else 'train'
    return split


def get_sequences(data_root, max_seq=None):
    seqs = [
        d for d in os.listdir(data_root)
        if os.path.isdir(os.path.join(data_root, d)) and d.startswith('sequence_')
    ]
    # numeric sort so 'first N' = sequence_1 .. sequence_N (not string order)
    seqs.sort(key=lambda s: int(s.split('_')[1]))
    if max_seq is not None:
        seqs = seqs[:max_seq]
    return seqs


def accumulate_sweeps(h5_data, n_sweeps):
    """
    Yield (cloud [N,5], labels [N]) for non-overlapping windows of n_sweeps timestamps.
    z is always 0 — automotive radar has no elevation.
    """
    timestamps = np.unique(h5_data['timestamp'])
    for start in range(0, len(timestamps) - n_sweeps + 1, n_sweeps):
        ts_window = timestamps[start:start + n_sweeps]
        mask = np.isin(h5_data['timestamp'], ts_window)
        pts  = h5_data[mask]

        x   = pts['x_cc'].astype(np.float32)
        y   = pts['y_cc'].astype(np.float32)
        z   = np.zeros_like(x)                             # radar has no elevation
        vr  = pts['vr_compensated'].astype(np.float32)
        rcs = pts['rcs'].astype(np.float32)
        lbl = pts['label_id'].astype(np.int32)

        cloud = np.stack([x, y, z, vr, rcs], axis=1)      # [N, 5]
        yield cloud, lbl


def main(data_root, out_root, n_sweeps, max_seq=None):
    try:
        import h5py
    except ImportError:
        sys.exit('pip install h5py')

    sequences = get_sequences(data_root, max_seq=max_seq)
    if not sequences:
        sys.exit(f'No sequence_* directories found in:\n  {data_root}\nRun: make extract')

    split_map = load_split(data_root)
    train_seqs = [s for s in sequences if split_map.get(s, 'train') == 'train']
    val_seqs   = [s for s in sequences if split_map.get(s, 'train') == 'val']
    print(f'Found {len(sequences)} sequences: {len(train_seqs)} train, {len(val_seqs)} val')

    train_dir = os.path.join(out_root, 'train')
    val_dir   = os.path.join(out_root, 'val')
    os.makedirs(train_dir, exist_ok=True)
    os.makedirs(val_dir,   exist_ok=True)

    train_files, val_files = [], []

    for seq in sequences:
        split   = split_map.get(seq, 'train')
        out_dir = train_dir if split == 'train' else val_dir
        h5_path = os.path.join(data_root, seq, 'radar_data.h5')

        if not os.path.isfile(h5_path):
            print(f'  SKIP {seq}: no radar_data.h5')
            continue

        print(f'Processing {seq} ({split}) ...', flush=True)
        with h5py.File(h5_path, 'r') as f:
            h5_data = f['radar_data'][:]       # load full sequence into RAM

        n_saved = 0
        for idx, (cloud, labels) in enumerate(accumulate_sweeps(h5_data, n_sweeps)):
            fname = f'{seq}_{idx:06d}.npz'
            fpath = os.path.join(out_dir, fname)
            np.savez_compressed(fpath, points=cloud, labels=labels)
            rel   = os.path.join(split, fname)
            (val_files if split == 'val' else train_files).append(rel)
            n_saved += 1

        print(f'  → {n_saved} windows  ({len(h5_data):,} pts in sequence)')

    with open(os.path.join(out_root, 'train.txt'), 'w') as f:
        f.write('\n'.join(train_files) + '\n')
    with open(os.path.join(out_root, 'val.txt'), 'w') as f:
        f.write('\n'.join(val_files) + '\n')

    print(f'\nDone.')
    print(f'  Train windows : {len(train_files)}')
    print(f'  Val   windows : {len(val_files)}')
    print(f'  Points/window : ~{n_sweeps * 200} avg  ({n_sweeps} sweeps × ~200 pts)')
    print(f'\nNext: make train')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-root', default=None)
    parser.add_argument('--out-root',  default=None)
    parser.add_argument('--n-sweeps',  type=int, default=5)
    parser.add_argument('--max-seq',   type=int, default=None,
                        help='process only the first N sequences (numeric order)')
    args = parser.parse_args()

    data_root = args.data_root or os.environ.get('RADAR_DATA', RADAR_DATA_DEFAULT)
    out_root  = args.out_root  or os.environ.get('RADAR_PREPARED', PREPARED_DEFAULT)

    main(data_root, out_root, args.n_sweeps, max_seq=args.max_seq)
