import sys, runpy, numpy as np

# Restore deprecated numpy alias used by Isaac Gym
if not hasattr(np, 'float'):
    np.float = float

# Hydra/PKM args for viewer recording
sys.argv = [
    'valid_ppo_arm.py',
    '+platform=debug',
    '+env=icra_base',
    '+run=icra_ours',
    '++env.seed=56081',
    '++tag=policy',
    '++global_device=cuda:0',
    '++path.root=/tmp/pkm/ppo-a',
    "++icp_obs.icp.ckpt=imm-unicorn/corn-public:512-32-balanced-SAM-wd-5e-05-920",
    "++load_ckpt=imm-unicorn/corn-public:dr-icra_base-icra_ours-ours-final-000042",
    '++env.num_env=1024',
    '++env.use_viewer=0',
    '++use_nvdr_record_viewer=1',
    '++nvdr_record_viewer.record_dir=eval_logs/nvdr_record/corn_icra_ours_seed56081_env256_latest',
]

# Run the PKM validation entrypoint
# Ensure local script-relative imports like `envs.*` resolve
import os, sys
script_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(script_dir, 'pkm/scripts/train'))
sys.path.insert(0, os.path.join(script_dir, 'pkm/src'))
# Execute the training validation script by path
runpy.run_path(os.path.join(script_dir, 'pkm/scripts/train/valid_ppo_arm.py'), run_name='__main__')