import os, sys, runpy, numpy as np

# Restore deprecated numpy alias used by Isaac Gym
if not hasattr(np, 'float'):
    np.float = float

CORN_ROOT = os.path.dirname(os.path.abspath(__file__))

sys.argv = [
    'valid_ppo_arm.py',
    '+platform=debug',
    '+env=archive2_test',
    '+run=icra_ours',
    '++env.seed=56081',
    '++tag=archive2_rollout',
    '++global_device=cuda:0',
    '++path.root=/tmp/pkm/ppo-a',
    '++icp_obs.icp.ckpt=imm-unicorn/corn-public:512-32-balanced-SAM-wd-5e-05-920',
    '++load_ckpt=/tmp/pkm/ppo-a/run-004/ckpt/last.ckpt',
    f'++env.single_object_scene.archive2.root_path={CORN_ROOT}/Archive_2/CORN_objects',
    f'++env.single_object_scene.archive2.obj_list={CORN_ROOT}/Archive_2/test_objects.txt',
    '++env.num_env=10',
    '++env.use_viewer=0',
    '++use_nvdr_record_viewer=1',
    f'++nvdr_record_viewer.record_dir={CORN_ROOT}/eval_logs/nvdr_record/archive2_test_rollout',
    '++eval_track_per_obj_suc_rate=1',
]

sys.path.insert(0, os.path.join(CORN_ROOT, 'pkm/scripts/train'))
sys.path.insert(0, os.path.join(CORN_ROOT, 'pkm/src'))
runpy.run_path(os.path.join(CORN_ROOT, 'pkm/scripts/train/valid_ppo_arm.py'), run_name='__main__')
