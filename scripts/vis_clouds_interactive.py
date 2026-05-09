#!/usr/bin/env python3
"""
Interactive point cloud viewer for sim_camera_explore outputs.

Controls (Open3D window):
  Mouse drag       — orbit
  Scroll           — zoom
  Shift + drag     — pan
  R                — reset view
  Q / Esc          — close window and move to next seed

Run:
  python scripts/vis_clouds_interactive.py          # all seeds
  python scripts/vis_clouds_interactive.py --seed 0 # single seed
"""

import argparse
import numpy as np
import open3d as o3d
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent / 'eval_logs/sim_camera_explore'
OBJECTS = {0: 'TableClock', 1: 'Jar', 2: 'Jar (v2)'}

PARTIAL_COLOR = [0.13, 0.59, 0.95]   # blue
FULL_COLOR    = [0.96, 0.26, 0.21]   # red


def load_cloud(path: Path, color: list) -> o3d.geometry.PointCloud:
    pcd = o3d.io.read_point_cloud(str(path))
    pcd.paint_uniform_color(color)
    return pcd


def make_frame(size=0.1) -> o3d.geometry.TriangleMesh:
    return o3d.geometry.TriangleMesh.create_coordinate_frame(size=size)


def show_seed(seed: int):
    d = BASE / f'sim_camera_explore_s{seed}'
    obj = OBJECTS[seed]

    partial = load_cloud(d / 'partial_cloud.ply', PARTIAL_COLOR)
    full    = load_cloud(d / 'full_cloud.ply',    FULL_COLOR)
    frame   = make_frame(size=0.05)

    # Print stats
    pa = np.asarray(partial.points)
    fa = np.asarray(full.points)
    print(f'\n── Seed {seed}  ({obj}) ──────────────────────────')
    print(f'  partial_cloud  {len(pa)} pts  '
          f'z=[{pa[:,2].min():.3f}, {pa[:,2].max():.3f}] m  (blue)')
    print(f'  full_cloud     {len(fa)} pts  '
          f'z=[{fa[:,2].min():.3f}, {fa[:,2].max():.3f}] m  (red)')
    print('  Controls: drag=orbit  scroll=zoom  R=reset  Q/Esc=next')

    o3d.visualization.draw_geometries(
        [partial, full, frame],
        window_name=f'Seed {seed} — {obj} | blue=partial  red=full  axes=origin',
        width=900, height=700,
        point_show_normal=False,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--seed', type=int, default=None,
                        help='Which seed to show (0/1/2). Omit to cycle all.')
    args = parser.parse_args()

    seeds = [args.seed] if args.seed is not None else [0, 1, 2]
    for s in seeds:
        show_seed(s)


if __name__ == '__main__':
    main()
