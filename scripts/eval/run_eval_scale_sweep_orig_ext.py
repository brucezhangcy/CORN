"""
Sweep the ORIGINAL pretrained policy on the extended scale range [0.22, 0.30] m.

We already have 0.06–0.20 m results from the previous sweep
(/tmp/docker/scale_sweep_results.csv). This script covers only the new points.

Results saved to /tmp/scale_sweep_orig_ext.csv.
"""

import subprocess, sys, os, re, csv

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

SCALE_VALUES = [0.22, 0.24, 0.26, 0.28, 0.30]

COMMON_ARGS = [
    '+platform=debug',
    '+env=icra_base',
    '+run=icra_ours',
    '++env.seed=56081',
    '++tag=policy_orig_ext',
    '++global_device=cuda:0',
    '++path.root=/tmp/pkm/ppo-a',
    '++icp_obs.icp.ckpt=imm-unicorn/corn-public:512-32-balanced-SAM-wd-5e-05-920',
    '++load_ckpt=imm-unicorn/corn-public:dr-icra_base-icra_ours-ours-final-000042',
    '++env.num_env=1024',
    '++env.use_viewer=0',
    '++env.single_object_scene.use_scale_dr=true',
]

SCRIPT = os.path.join(REPO_ROOT, 'pkm/scripts/train/valid_ppo_arm.py')
SUC_RATE_RE = re.compile(r"'valid/suc_rate'\s*:\s*([\d.]+)")


def run_eval(scale: float):
    scale_str = f'{scale:.4f}'
    args = COMMON_ARGS + [
        f'++env.single_object_scene.min_scale={scale_str}',
        f'++env.single_object_scene.max_scale={scale_str}',
    ]
    cmd = [sys.executable, SCRIPT] + args
    print(f'\n{"=" * 60}')
    print(f'Running scale = {scale:.2f} m  (original policy)')
    print(f'{"=" * 60}')

    env = os.environ.copy()
    env['PYTHONPATH'] = os.pathsep.join([
        os.path.join(REPO_ROOT, 'pkm/scripts/train'),
        os.path.join(REPO_ROOT, 'pkm/src'),
        env.get('PYTHONPATH', ''),
    ])

    result = subprocess.run(cmd, capture_output=True, text=True, env=env)
    print(result.stdout)
    if result.stderr:
        print(result.stderr, file=sys.stderr)
    match = SUC_RATE_RE.search(result.stdout + result.stderr)
    if match:
        return float(match.group(1))
    print(f'[WARNING] Could not parse success rate for scale={scale:.2f}')
    print('stdout tail:', result.stdout[-500:])
    return None


def main():
    results = []
    for scale in SCALE_VALUES:
        suc_rate = run_eval(scale)
        results.append((scale, suc_rate))

    print('\n' + '=' * 50)
    print(f'{"Scale (m)":>10}  {"Suc Rate":>10}')
    print('-' * 50)
    for scale, suc in results:
        print(f'{scale:>10.2f}  {suc if suc is not None else "N/A":>10}')
    print('=' * 50)

    out_csv = '/tmp/scale_sweep_orig_ext.csv'
    with open(out_csv, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['scale_m', 'suc_rate'])
        for scale, suc in results:
            writer.writerow([scale, suc if suc is not None else ''])
    print(f'\nResults saved to {out_csv}')


if __name__ == '__main__':
    main()
