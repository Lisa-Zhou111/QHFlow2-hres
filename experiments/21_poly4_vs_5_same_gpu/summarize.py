"""Paired order 4 vs 5 statistics; writes JSON and uploads comparison charts to W&B."""
import json
from collections import Counter
from pathlib import Path
import numpy as np
import wandb

ENTITY = 'jl16678-new-york-university'; PROJECT = 'aspirin-extrapolation-order'
p = Path('/scratch/wz2999/experiments/poly4_vs_5_same_gpu')
START, END = 6, 300
frames = list(range(START, END + 1))
METRICS = ['cycles', 'scf_seconds', 'seconds_per_cycle', 'force_seconds', 'initialization_seconds', 'extrapolation_seconds',
           'accounted_step_seconds', 'initial_h_rmse_hartree', 'initial_density_error', 'virtual_electron_leakage',
           'energy_error_hartree', 'max_force_error_hartree_per_bohr', 'final_density_error', 'commutator_max']
R = {o: [json.loads((p / f'order_{o}/result_{i:05d}.json').read_text()) for i in frames] for o in (4, 5)}
col = lambda o, k: np.array([r[k] for r in R[o]], float)
rng = np.random.default_rng(0)
summary = {'frames': len(frames), 'start': START, 'end': END, 'all_converged': all(r['converged'] for o in R for r in R[o]),
           'hosts': dict(Counter(r['hostname'] for r in R[4] + R[5])), 'job_ids': dict(Counter(str(r['job_id']) for r in R[4] + R[5])), 'metrics': {}}
for k in METRICS:
    a, b = col(4, k), col(5, k); d = b - a
    boot = d[rng.integers(0, len(d), (5000, len(d)))].mean(axis=1)
    summary['metrics'][k] = {'order_4_mean': a.mean(), 'order_5_mean': b.mean(), 'order_4_median': np.median(a), 'order_5_median': np.median(b),
                             'order_4_max': a.max(), 'order_5_max': b.max(), 'order_5_minus_4_mean': d.mean(),
                             'ci95_low': np.percentile(boot, 2.5), 'ci95_high': np.percentile(boot, 97.5),
                             'frames_5_lower': int((d < 0).sum()), 'frames_tied': int((d == 0).sum()), 'frames_5_higher': int((d > 0).sum())}
# Check that the alternating sequence did its job: does running first or second change the time?
first = {o: np.array([r['first_in_pair'] for r in R[o]]) for o in R}
summary['position_effect_scf_seconds'] = {str(o): {'first_mean': col(o, 'scf_seconds')[first[o]].mean(), 'second_mean': col(o, 'scf_seconds')[~first[o]].mean()} for o in R}
summary['metrics'] = {k: {m: float(v) if not isinstance(v, int) else v for m, v in s.items()} for k, s in summary['metrics'].items()}
summary['position_effect_scf_seconds'] = {o: {m: float(v) for m, v in s.items()} for o, s in summary['position_effect_scf_seconds'].items()}
(p / 'summary_paired.json').write_text(json.dumps(summary, indent=2))
print(json.dumps(summary, indent=2), flush=True)


def rolling(y, window=21):
    half = window // 2
    return [float(np.mean(y[max(0, i - half):i + half + 1])) for i in range(len(y))]


run = wandb.init(entity=ENTITY, project=PROJECT, id='fair-same-gpu-paired-summary', name='paired-summary-order4-vs-5',
                 group='fair-same-gpu-order4-vs-5', job_type='summary', resume='allow', dir=str(p), settings=wandb.Settings(init_timeout=60))
keys = ['order 4', 'order 5']
table = wandb.Table(columns=['metric', 'order_4_mean', 'order_5_mean', 'order_5_minus_4_mean', 'ci95_low', 'ci95_high', 'frames_5_lower', 'frames_tied', 'frames_5_higher'],
                    data=[[k] + [s[c] for c in ['order_4_mean', 'order_5_mean', 'order_5_minus_4_mean', 'ci95_low', 'ci95_high', 'frames_5_lower', 'frames_tied', 'frames_5_higher']] for k, s in summary['metrics'].items()])
logged = {'paired_comparison': table}
for k, title in [('cycles', 'SCF cycles'), ('scf_seconds', 'SCF time (s)'), ('accounted_step_seconds', 'Guess + SCF + force time (s)')]:
    logged[f'rolling/{k}'] = wandb.plot.line_series(xs=frames, ys=[rolling(col(o, k)) for o in (4, 5)], keys=keys, title=f'{title} per frame, 21-frame rolling mean', xname='frame')
run.log(logged)
for k, s in summary['metrics'].items():
    for m in ['order_4_mean', 'order_5_mean', 'order_5_minus_4_mean', 'ci95_low', 'ci95_high']:
        run.summary[f'{k}/{m}'] = s[m]
run.summary['all_converged'] = summary['all_converged']; run.summary['hosts'] = summary['hosts']
print('WANDB_URL', run.url, flush=True)
run.finish()
print('WANDB_SUMMARY_UPLOADED', flush=True)
