import os, sys, runpy, subprocess, numpy as np

# Restore deprecated numpy alias used by Isaac Gym
if not hasattr(np, 'float'):
    np.float = float

CORN_ROOT = os.path.dirname(os.path.abspath(__file__))

# run-009: stopped early at step-786432 (curve converged ~26%; ETA exceeded deadline)
CKPT_PATH = '/tmp/pkm/ppo-a/run-009/ckpt/step-786432.ckpt'

RECORD_DIR = f'{CORN_ROOT}/eval_logs/nvdr_record/obj_subset_test_rollout'

sys.argv = [
    'valid_ppo_arm.py',
    '+platform=debug',
    '+env=obj_subset_test',
    '+run=icra_ours',
    '++env.seed=56081',
    '++tag=obj_subset_rollout',
    '++global_device=cuda:0',
    '++path.root=/tmp/pkm/ppo-a',
    '++icp_obs.icp.ckpt=imm-unicorn/corn-public:512-32-balanced-SAM-wd-5e-05-920',
    f'++load_ckpt={CKPT_PATH}',
    f'++env.single_object_scene.obj_subset.root_path={CORN_ROOT}/objects_obj_subset',
    f'++env.single_object_scene.obj_subset.obj_list={CORN_ROOT}/objects_obj_subset/test_objects.txt',
    '++env.num_env=10',
    '++env.use_viewer=0',
    '++use_nvdr_record_viewer=1',
    f'++nvdr_record_viewer.record_dir={RECORD_DIR}',
    '++eval_track_per_obj_suc_rate=1',
]

sys.path.insert(0, os.path.join(CORN_ROOT, 'pkm/scripts/train'))
sys.path.insert(0, os.path.join(CORN_ROOT, 'pkm/src'))
runpy.run_path(
    os.path.join(CORN_ROOT, 'pkm/scripts/train/valid_ppo_arm.py'),
    run_name='__main__')

# Encode frames to video
out_mp4 = f'{CORN_ROOT}/eval_logs/obj_subset_test_rollout.mp4'
subprocess.run([
    'ffmpeg', '-y',
    '-framerate', '30',
    '-i', f'{RECORD_DIR}/%04d.png',
    '-c:v', 'libx264',
    '-pix_fmt', 'yuv420p',
    out_mp4,
], check=False)
print(f'Video saved to {out_mp4}')
