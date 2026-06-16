"""
Visualise RadarScenes: radar point cloud coloured by class + velocity,
side-by-side density comparison with LiDAR.

Usage:
    python3 scripts/explore.py                        # first scene, first window
    python3 scripts/explore.py --scene scene_1        # specific scene
    python3 scripts/explore.py --scene scene_1 --accumulate 5   # 5-sweep stack
    python3 scripts/explore.py --density-compare      # radar vs LiDAR density chart
"""
import argparse, os, sys
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

CLASS_NAMES = {
    0:  'STATIC',
    1:  'CAR',
    2:  'LARGE_VEHICLE',
    3:  'TWO_WHEELER',
    4:  'PEDESTRIAN',
    5:  'PEDESTRIAN_GROUP',
    6:  'ANIMAL',
    7:  'OTHER_VEHICLE',
    8:  'BICYCLE',
    9:  'MOPED',
    10: 'NOISE',
}

# colour palette per class
PALETTE = np.array([
    [150,150,150],  # 0 STATIC       grey
    [31, 119,180],  # 1 CAR           blue
    [255, 127, 14], # 2 LARGE_VEHICLE orange
    [44, 160, 44],  # 3 TWO_WHEELER   green
    [214,  39, 40], # 4 PEDESTRIAN    red
    [148, 103,189], # 5 PED_GROUP     purple
    [140,  86, 75], # 6 ANIMAL        brown
    [227,119,194],  # 7 OTHER         pink
    [188,189, 34],  # 8 BICYCLE       olive
    [ 23,190,207],  # 9 MOPED         teal
    [255,255,  0],  # 10 NOISE        yellow
], dtype=np.uint8)


def load_scene(data_root, scene_name, n_sweeps=5):
    """Load n_sweeps consecutive timesteps from a scene, accumulate."""
    try:
        import h5py
    except ImportError:
        sys.exit("pip install h5py")

    h5_path = os.path.join(data_root, scene_name, 'radar_data.h5')
    if not os.path.exists(h5_path):
        sys.exit(f'Not found: {h5_path}\nRun: make download')

    with h5py.File(h5_path, 'r') as f:
        data = np.array(f['radar_data'])

    timestamps = np.unique(data['timestamp'])
    ts_window  = timestamps[:n_sweeps]

    mask = np.isin(data['timestamp'], ts_window)
    pts  = data[mask]

    x   = pts['x_cc'].astype(np.float32)
    y   = pts['y_cc'].astype(np.float32)
    z   = pts['z_cc'].astype(np.float32)
    vr  = pts['vr_compensated'].astype(np.float32)
    rcs = pts['rcs'].astype(np.float32)
    lbl = pts['label_id'].astype(np.int32)

    cloud = np.stack([x, y, z, vr, rcs], axis=1)
    return cloud, lbl, ts_window


def visualise_scene(cloud, labels, ts_window, scene_name, n_sweeps):
    x, y = cloud[:, 0], cloud[:, 1]
    vr   = cloud[:, 3]
    rcs  = cloud[:, 4]

    colors = PALETTE[np.clip(labels, 0, 10)]

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    fig.suptitle(f'RadarScenes  —  {scene_name}  ({n_sweeps} sweeps accumulated, {len(x):,} pts)',
                 fontsize=12, y=1.01)

    # panel 1: semantic class BEV
    axes[0].scatter(x, y, c=colors/255, s=4, alpha=0.8)
    axes[0].set_title('Semantic class (BEV)', fontweight='bold')
    axes[0].set_xlabel('X (m, forward)')
    axes[0].set_ylabel('Y (m, left)')
    axes[0].set_aspect('equal')
    patches = [mpatches.Patch(color=PALETTE[i]/255, label=CLASS_NAMES[i])
               for i in range(11) if i in labels]
    axes[0].legend(handles=patches, fontsize=7, loc='upper right')

    # panel 2: Doppler velocity
    sc = axes[1].scatter(x, y, c=vr, cmap='RdBu_r', s=4, alpha=0.8,
                         vmin=-15, vmax=15)
    axes[1].set_title('Radial velocity vr (m/s)\nblue=approaching, red=receding',
                      fontweight='bold')
    axes[1].set_xlabel('X (m, forward)')
    axes[1].set_ylabel('Y (m, left)')
    axes[1].set_aspect('equal')
    plt.colorbar(sc, ax=axes[1], fraction=0.046, label='m/s')

    # panel 3: RCS (reflectivity)
    sc2 = axes[2].scatter(x, y, c=rcs, cmap='hot', s=4, alpha=0.8,
                          vmin=-20, vmax=30)
    axes[2].set_title('RCS — radar cross section (dBsm)\nhigh=large metal, low=pedestrian',
                      fontweight='bold')
    axes[2].set_xlabel('X (m, forward)')
    axes[2].set_ylabel('Y (m, left)')
    axes[2].set_aspect('equal')
    plt.colorbar(sc2, ax=axes[2], fraction=0.046, label='dBsm')

    plt.tight_layout()
    os.makedirs('docs/images', exist_ok=True)
    out = f'docs/images/explore_{scene_name}_{n_sweeps}sweeps.png'
    plt.savefig(out, dpi=120, bbox_inches='tight')
    print(f'Saved: {out}')
    plt.show()

    print(f'\n── Scene stats ─────────────────────────────────────')
    print(f'  Scene         : {scene_name}')
    print(f'  Sweeps stacked: {n_sweeps} ({len(ts_window)} timestamps)')
    print(f'  Total points  : {len(x):,}  (vs LiDAR ~125,000 per frame)')
    print(f'  X range       : {x.min():.1f} – {x.max():.1f} m')
    print(f'  Y range       : {y.min():.1f} – {y.max():.1f} m')
    print(f'  vr range      : {vr.min():.1f} – {vr.max():.1f} m/s')
    print(f'  RCS range     : {rcs.min():.1f} – {rcs.max():.1f} dBsm')
    class_ids, counts = np.unique(labels, return_counts=True)
    print(f'\n  Class distribution:')
    for cid, cnt in zip(class_ids, counts):
        bar = '█' * int(20 * cnt / counts.max())
        print(f'    {cid:2d}  {CLASS_NAMES.get(cid,"?"):<20s} {bar:<20s} {cnt:6d} pts')


def density_comparison():
    """Bar chart: radar vs LiDAR points per range band."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle('Radar vs LiDAR — density by range band', fontsize=13)

    bands = ['0–10m', '10–20m', '20–30m', '30–40m', '40–50m']
    lidar_pts  = [93864, 17800, 6000, 1700, 1107]
    radar_pts  = [120,   80,    40,   20,   10]    # approx per single sweep

    x = np.arange(len(bands))
    w = 0.35

    axes[0].bar(x - w/2, lidar_pts, w, label='LiDAR (Velodyne HDL-64E)', color='steelblue')
    axes[0].bar(x + w/2, radar_pts, w, label='Radar (1 sweep, classic 2D)', color='coral')
    axes[0].set_xticks(x); axes[0].set_xticklabels(bands)
    axes[0].set_ylabel('Points in range band')
    axes[0].set_title('Absolute point count')
    axes[0].legend()
    axes[0].set_yscale('log')

    axes[1].text(0.5, 0.5,
        'LiDAR:  125,000 pts/frame\n'
        'Radar:    200 pts/frame (1 sweep)\n'
        'Radar:  1,000 pts/frame (5 sweeps)\n\n'
        '→  Radar is 125× sparser\n'
        '→  Sweep accumulation is mandatory\n\n'
        'BUT radar has:\n'
        '✓  Velocity per point (Doppler)\n'
        '✓  Works in fog/rain/snow\n'
        '✓  Range 150 m+ vs 80 m\n'
        '✓  $30–200 vs $500–75k',
        transform=axes[1].transAxes,
        fontsize=11, va='center', ha='center',
        bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8))
    axes[1].set_title('Key differences')
    axes[1].axis('off')

    plt.tight_layout()
    os.makedirs('docs/images', exist_ok=True)
    out = 'docs/images/density_radar_vs_lidar.png'
    plt.savefig(out, dpi=120, bbox_inches='tight')
    print(f'Saved: {out}')
    plt.show()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--scene',            default='scene_1')
    parser.add_argument('--accumulate',       type=int, default=5)
    parser.add_argument('--density-compare',  action='store_true')
    parser.add_argument('--data-root',        default=None)
    args = parser.parse_args()

    if args.density_compare:
        density_comparison()
        sys.exit(0)

    data_root = args.data_root or os.environ.get('RADAR_DATA',
                os.path.expanduser('~/Autonomy/radarseg/data/radarscenes/data'))

    cloud, labels, ts_window = load_scene(data_root, args.scene, args.accumulate)
    visualise_scene(cloud, labels, ts_window, args.scene, args.accumulate)
