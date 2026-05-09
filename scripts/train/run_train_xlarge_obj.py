"""
Fine-tune the CORN policy on an extended object scale range [0.05, 0.30] m.

Transfer chain: original (0.10 m) → 0.20 m fine-tune → this run (0.30 m fine-tune).
Starting from the 0.20 m checkpoint means the policy already handles 0.10–0.20 m
objects, so only the 0.20–0.30 m regime needs to be learned.

Uses subprocess so train_ppo_arm.py runs as a proper __main__ module.
"""

import os, subprocess, sys, numpy as np

if not hasattr(np, 'float'):
    np.float = float

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

ARGS = [
    '+platform=debug',
    '+env=icra_xlarge_obj',        # extended scale range [0.05, 0.30] m
    '+run=icra_ours',
    '++env.seed=56081',
    '++tag=xlarge_obj_finetune',
    '++global_device=cuda:0',
    '++path.root=/tmp/pkm/ppo-a/xlarge_obj_finetune',
    '++env.num_env=4096',
    '++env.use_viewer=0',
    '++icp_obs.icp.ckpt=imm-unicorn/corn-public:512-32-balanced-SAM-wd-5e-05-920',
    # Transfer from the 0.20 m fine-tuned checkpoint (not the original).
    '++transfer_ckpt=/tmp/pkm/ppo-a/large_obj_finetune/run-002/ckpt',
    '++freeze_transferred=false',
    '++agent.train.train_steps=500000',
]

train_script = os.path.join(REPO_ROOT, 'pkm/scripts/train/train_ppo_arm.py')

env = os.environ.copy()
env['PYTHONPATH'] = os.pathsep.join([
    os.path.join(REPO_ROOT, 'pkm/scripts/train'),
    os.path.join(REPO_ROOT, 'pkm/src'),
    env.get('PYTHONPATH', ''),
])

cmd = [sys.executable, train_script] + ARGS
print('Running:', ' '.join(cmd))
result = subprocess.run(cmd, env=env)
sys.exit(result.returncode)
