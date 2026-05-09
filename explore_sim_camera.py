#!/usr/bin/env python3
"""
explore_sim_camera.py

Exploration script: understand NVDR sim camera calibration and point clouds.

Loads the CORN sim env with the NVDR camera enabled, does one env.reset(),
and saves to eval_logs/sim_camera_explore_s{seed}/:
  depth.png            - depth image (normalized, uint8)
  depth.npy            - depth image (raw float32, meters)
  color.png            - RGB render
  label.png            - instance segmentation mask
  partial_cloud.ply    - point cloud from depth unprojection (what the policy sees)
  full_cloud.ply       - ground-truth mesh-sampled cloud (for comparison)
  camera_params.json   - intrinsics K + extrinsics eye/at/up + T_cam

Also prints camera intrinsics/extrinsics to stdout.

Run inside the Docker container:
  python explore_sim_camera.py
"""

import sys
import os
import numpy as np

# Fix deprecated numpy alias used by Isaac Gym (must come before any Isaac import)
if not hasattr(np, 'float'):
    np.float = float

# Configure sys.argv BEFORE Hydra initialises (it reads sys.argv at import time)
sys.argv = [
    'explore_sim_camera.py',
    '+platform=debug',      # num_env=4, headless, no wandb
    '+env=icra_base',       # CORN tabletop push env
    '+run=icra_ours',       # run config (ICP obs disabled below)
    '++env.seed=0',
    '++tag=explore_camera',
    '++global_device=cuda:0',
    '++path.root=/tmp/pkm/explore-cam',
    '++env.num_env=1',
    '++env.use_viewer=0',
    '++use_nvdr_record_viewer=0',
    # ---- data paths (override /input to actual dataset location) ----
    '++env.single_object_scene.dgn.data_path=/home/brucezhang/datasets/DGN/meta-v8',
    '++env.single_object_scene.dgn.pose_path=/home/brucezhang/datasets/DGN/meta-v8/unique_dgn_poses',
    '++env.single_object_scene.filter_file=/home/brucezhang/datasets/DGN/yes.json',
    # ---- enable all NVDR camera outputs ----
    '++use_camera=true',
    '++camera.use_color=true',
    '++camera.use_label=true',
    '++camera.use_cloud=true',
    '++camera.cloud_type=visible',   # all visible depth pts (avoids object_id lookup)
    # ---- disable ICP embedding so no checkpoint is required ----
    '++use_icp_obs=false',
]

# Make local package imports work (same as run_valid_viewer.py)
_script_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_script_dir, 'pkm/scripts/train'))
sys.path.insert(0, os.path.join(_script_dir, 'pkm/src'))

import json
import math
from pathlib import Path

from isaacgym import gymtorch  # must be imported before torch

import torch as th
import cv2
import open3d as o3d

from pkm.util.hydra_cli import hydra_cli
from pkm.util.config import recursive_replace_map
from pkm.util.torch_util import dcn
from pkm.env.util import set_seed

from train_ppo_arm import Config as TrainConfig, load_env

_SEED = next(a.split('=')[1] for a in sys.argv if a.startswith('++env.seed='))
OUT_DIR = Path(f'eval_logs/sim_camera_explore/sim_camera_explore_s{_SEED}')


# ──────────────────────────── helpers ────────────────────────────

def save_depth_png(depth: np.ndarray, path: Path):
    """Save (H, W) float32 depth (meters) as a normalised uint8 PNG."""
    valid = depth > 0
    if valid.any():
        d_min = depth[valid].min()
        d_max = depth[valid].max()
    else:
        d_min, d_max = 0.0, 1.0
    norm = np.zeros_like(depth)
    norm[valid] = (depth[valid] - d_min) / (d_max - d_min + 1e-8)
    cv2.imwrite(str(path), (255 * norm).astype(np.uint8))


def save_cloud_ply(xyz: np.ndarray, path: Path):
    """Save (N, 3) float32 XYZ as a .ply file via Open3D."""
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(xyz.astype(np.float64))
    o3d.io.write_point_cloud(str(path), pcd)


def compute_K(fov_deg: float, width: int, height: int) -> np.ndarray:
    """Pinhole intrinsic matrix K from horizontal FOV (square pixels assumed)."""
    fov_rad = math.radians(fov_deg)
    fx = width / (2.0 * math.tan(fov_rad / 2.0))
    fy = fx
    cx = width / 2.0
    cy = height / 2.0
    return np.array([
        [fx,  0.0, cx],
        [0.0,  fy, cy],
        [0.0, 0.0, 1.0],
    ])


# ──────────────────────────── main ────────────────────────────

def main(cfg: TrainConfig):
    cfg = recursive_replace_map(cfg, {'finalize': True})
    if cfg.global_device is not None:
        th.cuda.set_device(cfg.global_device)
    set_seed(cfg.env.seed)

    # Build env (includes NvdrCameraWrapper because use_camera=true in argv)
    cfg, env = load_env(cfg, path=None, freeze_env=False, check_viewer=False)

    # Capture one reset observation
    obs = env.reset()

    # ── Camera intrinsics ──────────────────────────────────────────────
    cam_cfg = cfg.camera
    fov_deg = math.degrees(cam_cfg.fov)   # 90.0 degrees by default
    H, W = cam_cfg.img_size               # (224, 224) by default
    K = compute_K(fov_deg, W, H)

    print("\n=== Sim Camera Intrinsics ===")
    print(f"  Resolution : {W} x {H} px")
    print(f"  FOV        : {fov_deg:.1f} deg")
    print(f"  K matrix   :")
    print(f"    [[fx={K[0,0]:.2f},   0,  cx={K[0,2]:.2f}],")
    print(f"     [  0,  fy={K[1,1]:.2f},  cy={K[1,2]:.2f}],")
    print(f"     [  0,    0,     1   ]]")

    print("\n=== Sim Camera Extrinsics ===")
    print(f"  eye (camera position, robot-base frame) : {cam_cfg.eye}")
    print(f"  at  (look-at point)                     : {cam_cfg.at}")
    print(f"  up                                      : {cam_cfg.up}")
    print(f"  z_near = {cam_cfg.z_near} m,  z_far = {cam_cfg.z_far} m")
    print(f"  (4x4 T_cam computed at runtime via pytorch3d.look_at_view_transform)")

    # ── Save outputs ───────────────────────────────────────────────────
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    obs_keys_found = list(obs.keys()) if isinstance(obs, dict) else []
    print(f"\nObservation keys: {obs_keys_found}")

    # Depth: (B, 1, H, W)
    if 'depth' in obs:
        depth_np = dcn(obs['depth'][0, 0])   # (H, W)
        valid_depth = depth_np[depth_np > 0]
        if len(valid_depth):
            print(f"  depth range: [{valid_depth.min():.3f}, {valid_depth.max():.3f}] m  "
                  f"(valid pixels: {len(valid_depth)}/{depth_np.size})")
        save_depth_png(depth_np, OUT_DIR / 'depth.png')
        np.save(str(OUT_DIR / 'depth.npy'), depth_np)

    # Color: (B, 3, H, W)  values in [0, 1]
    if 'color' in obs:
        color_np = dcn(obs['color'][0])             # (3, H, W)
        color_hwc = color_np.transpose(1, 2, 0)     # (H, W, 3)
        color_bgr = (np.clip(color_hwc, 0, 1) * 255).astype(np.uint8)[..., ::-1]
        cv2.imwrite(str(OUT_DIR / 'color.png'), color_bgr)

    # Label mask: (B, H, W) — float from bilinear interp, round to nearest int
    if 'label' in obs:
        label_np = dcn(obs['label'][0].round()).astype(np.int32)  # (H, W)
        unique_ids = np.unique(label_np)
        print(f"  label unique body IDs: {unique_ids}")
        # Scale label values for visibility (0=background stays 0, others get amplified)
        label_vis = (label_np.astype(np.float32) / max(label_np.max(), 1) * 255).astype(np.uint8)
        cv2.imwrite(str(OUT_DIR / 'label.png'), label_vis)

    # Partial cloud from depth: (B, N, 3) in world frame
    if 'partial_cloud' in obs:
        pc_np = dcn(obs['partial_cloud'][0])  # (512, 3)
        save_cloud_ply(pc_np, OUT_DIR / 'partial_cloud.ply')
        valid_pts = pc_np[np.any(pc_np != 0, axis=-1)]
        print(f"  partial_cloud: {pc_np.shape[0]} pts total, "
              f"{len(valid_pts)} non-zero")
        if len(valid_pts):
            print(f"    x: [{valid_pts[:,0].min():.3f}, {valid_pts[:,0].max():.3f}]  "
                  f"y: [{valid_pts[:,1].min():.3f}, {valid_pts[:,1].max():.3f}]  "
                  f"z: [{valid_pts[:,2].min():.3f}, {valid_pts[:,2].max():.3f}]")

    # Full mesh cloud from AddObjectFullCloud: (B, N, 3) in world frame
    if 'cloud' in obs:
        fc_np = dcn(obs['cloud'][0])  # (512, 3)
        save_cloud_ply(fc_np, OUT_DIR / 'full_cloud.ply')
        print(f"  full_cloud (mesh-sampled): {fc_np.shape[0]} pts")

    # Save camera parameters as JSON
    cam_params = {
        'note': (
            'Sim NVDR camera. K is derived from FOV for a pinhole model. '
            'T_cam (world->camera) is computed at runtime by pytorch3d '
            'look_at_view_transform(eye, at, up).'
        ),
        'resolution': {'width': W, 'height': H},
        'fov_deg': fov_deg,
        'K': K.tolist(),
        'eye': list(cam_cfg.eye),
        'at': list(cam_cfg.at),
        'up': list(cam_cfg.up),
        'z_near': cam_cfg.z_near,
        'z_far': cam_cfg.z_far,
    }
    with open(OUT_DIR / 'camera_params.json', 'w') as f:
        json.dump(cam_params, f, indent=2)

    print(f"\nAll outputs saved to: {OUT_DIR.resolve()}/")
    print("  depth.png / depth.npy  – depth image")
    print("  color.png              – RGB render")
    print("  label.png              – instance segmentation")
    print("  partial_cloud.ply      – point cloud from depth (policy input)")
    print("  full_cloud.ply         – ground-truth mesh cloud (reference)")
    print("  camera_params.json     – K matrix + extrinsics")


if __name__ == '__main__':
    @hydra_cli(config_name='show')
    def _main(cfg: TrainConfig):
        main(cfg)
    _main()
