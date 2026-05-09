#!/usr/bin/env python3
"""
Visualize partial_cloud and full_cloud from sim_camera_explore runs.
Saves eval_logs/sim_camera_explore/cloud_vis.png
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
from pathlib import Path
import open3d as o3d

BASE = Path(__file__).resolve().parent.parent / 'eval_logs/sim_camera_explore'
SEEDS = [0, 1, 2]
OBJECTS = ['TableClock', 'Jar', 'Jar (v2)']

# ── load ──────────────────────────────────────────────────────────────────────
clouds = {}
for s in SEEDS:
    d = BASE / f'sim_camera_explore_s{s}'
    pc = np.asarray(o3d.io.read_point_cloud(str(d / 'partial_cloud.ply')).points)
    fc = np.asarray(o3d.io.read_point_cloud(str(d / 'full_cloud.ply')).points)
    clouds[s] = {'partial': pc, 'full': fc}

# ── figure layout: 2 rows (partial / full) × 3 cols (seeds) ──────────────────
fig = plt.figure(figsize=(15, 9))
fig.suptitle('Sim NVDR Camera — Point Clouds (num_env=1)', fontsize=14, fontweight='bold')

def scatter3(ax, pts, color, title, xlabel='X', ylabel='Y', zlabel='Z'):
    ax.scatter(pts[:, 0], pts[:, 1], pts[:, 2],
               s=2, c=color, alpha=0.6)
    ax.set_title(title, fontsize=10)
    ax.set_xlabel(xlabel, fontsize=7)
    ax.set_ylabel(ylabel, fontsize=7)
    ax.set_zlabel(zlabel, fontsize=7)
    ax.tick_params(labelsize=6)

PARTIAL_COLOR = '#2196F3'   # blue
FULL_COLOR    = '#F44336'   # red

for col, s in enumerate(SEEDS):
    obj = OBJECTS[col]
    pc = clouds[s]['partial']
    fc = clouds[s]['full']

    # row 0 — partial cloud (depth-unprojected, what policy sees)
    ax = fig.add_subplot(2, 3, col + 1, projection='3d')
    scatter3(ax, pc, PARTIAL_COLOR,
             f'Seed {s} — partial_cloud\n({obj})')
    ax.view_init(elev=25, azim=-60)

    # row 1 — full cloud (mesh-sampled, ground truth)
    ax2 = fig.add_subplot(2, 3, col + 4, projection='3d')
    scatter3(ax2, fc, FULL_COLOR,
             f'Seed {s} — full_cloud\n({obj})')
    ax2.view_init(elev=25, azim=-60)

# legend
from matplotlib.lines import Line2D
legend_elements = [
    Line2D([0], [0], marker='o', color='w', markerfacecolor=PARTIAL_COLOR,
           markersize=8, label='partial_cloud  (depth unprojection — policy input)'),
    Line2D([0], [0], marker='o', color='w', markerfacecolor=FULL_COLOR,
           markersize=8, label='full_cloud  (mesh-sampled — ground-truth reference)'),
]
fig.legend(handles=legend_elements, loc='lower center', ncol=2, fontsize=9,
           bbox_to_anchor=(0.5, 0.01))

plt.tight_layout(rect=[0, 0.05, 1, 1])
out = BASE / 'cloud_vis.png'
plt.savefig(str(out), dpi=150, bbox_inches='tight')
print(f'Saved → {out}')
