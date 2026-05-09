"""
Sweep the 0.30 m fine-tuned policy over the full range [0.06, 0.30] m.

Loads the latest run from /tmp/pkm/ppo-a/xlarge_obj_finetune/.
Results saved to /tmp/scale_sweep_xlarge.csv.
"""

import subprocess, sys, os, re, csv
from pathlib import Path

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

SCALE_VALUES = [0.06, 0.08, 0.10, 0.12, 0.14, 0.16, 0.18, 0.20,
                0.22, 0.24, 0.26, 0.28, 0.30]

SCRIPT = os.path.join(REPO_ROOT, 'pkm/scripts/train/valid_ppo_arm.py')
SUC_RATE_RE = re.compile(r"'valid/suc_rate'\s*:\s*([\d.]+)")


def latest_ckpt_dir(root: str) -> str:
    runs = sorted(Path(root).glob('run-*'))
    if not runs:
        raise FileNotFoundError(f'No run-* dirs found under {root}')
    return str(runs[-1] / 'ckpt')


def run_eval(scale: float, ckpt: str):
    scale_str = f'{scale:.4f}'
    args = [
        '+platform=debug',
        '+env=icra_base',
        '+run=icra_ours',
        '++env.seed=56081',
        '++tag=policy_xlarge',
        '++global_device=cuda:0',
        '++path.root=/tmp/pkm/ppo-a',
        '++icp_obs.icp.ckpt=imm-unicorn/corn-public:512-32-balanced-SAM-wd-5e-05-920',
        f'++load_ckpt={ckpt}',
        '++env.num_env=1024',
        '++env.use_viewer=0',
        '++env.single_object_scene.use_scale_dr=true',
        f'++env.single_object_scene.min_scale={scale_str}',
        f'++env.single_object_scene.max_scale={scale_str}',
    ]
    cmd = [sys.executable, SCRIPT] + args
    print(f'\n{"=" * 60}')
    print(f'Running scale = {scale:.2f} m  (0.30 m fine-tuned policy)')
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
    ckpt = latest_ckpt_dir('/tmp/pkm/ppo-a/xlarge_obj_finetune')
    print(f'Using checkpoint: {ckpt}')

    results = []
    for scale in SCALE_VALUES:
        suc_rate = run_eval(scale, ckpt)
        tag = 'in-dist' if scale <= 0.10 else 'OOD'
        results.append((scale, suc_rate, tag))

    print('\n' + '=' * 50)
    print(f'{"Scale (m)":>10}  {"Suc Rate":>10}  {"Note"}')
    print('-' * 50)
    for scale, suc, tag in results:
        print(f'{scale:>10.2f}  {suc if suc is not None else "N/A":>10}  {tag}')
    print('=' * 50)

    out_csv = '/tmp/scale_sweep_xlarge.csv'
    with open(out_csv, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['scale_m', 'suc_rate', 'note'])
        for scale, suc, tag in results:
            writer.writerow([scale, suc if suc is not None else '', tag])
    print(f'\nResults saved to {out_csv}')


if __name__ == '__main__':
    main()
