"""
Single fixed-scale eval for a quick sanity check on large objects.

Set TARGET_SCALE to the radius (m) you want to test.
"""

import os, sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
if not hasattr(np, 'float'):
    np.float = float

TARGET_SCALE = 0.15

sys.path.insert(0, os.path.join(REPO_ROOT, 'pkm/scripts/train'))
sys.path.insert(0, os.path.join(REPO_ROOT, 'pkm/src'))

sys.argv = [
    'valid_ppo_arm.py',
    '+platform=debug',
    '+env=icra_base',
    '+run=icra_ours',
    '++env.single_object_scene.use_scale_dr=true',
    f'++env.single_object_scene.min_scale={TARGET_SCALE}',
    f'++env.single_object_scene.max_scale={TARGET_SCALE}',
    '++env.seed=56081',
    '++tag=large_obj_eval',
    '++global_device=cuda:0',
    '++path.root=/tmp/pkm/ppo-a',
    '++icp_obs.icp.ckpt=imm-unicorn/corn-public:512-32-balanced-SAM-wd-5e-05-920',
    '++load_ckpt=imm-unicorn/corn-public:dr-icra_base-icra_ours-ours-final-000042',
    '++env.num_env=1024',
    '++env.use_viewer=0',
]

import runpy
runpy.run_path(
    os.path.join(REPO_ROOT, 'pkm/scripts/train/valid_ppo_arm.py'),
    run_name='__main__'
)
