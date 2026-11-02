"""Paired statistics over the three arms; writes JSON locally and window means into each W&B run's summary."""
import json
from pathlib import Path
import numpy as np
import wandb

ENTITY = 'jl16678-new-york-university'; PROJECT = 'aspirin-poly4-d-loss'
ROOT = Path('/scratch/wz2999/experiments/poly4_d_loss')
ARMS = {'linear_h_d_loss': ('Linear H_D loss', 'linear-h-d-loss'), 'poly4': ('poly4', 'poly4'), 'poly4_h_d_loss': ('poly4 H_D loss', 'poly4-h-d-loss')}
START, END = 5, 300
BLOCK = 20  # frames are autocorrelated, so CIs resample blocks rather than single frames
WINDOWS = {'5_300': (5, 300), '5_100': (5, 100), '101_200': (101, 200), '201_300': (201, 300)}
METRICS = ['cycles', 'scf_seconds', 'seconds_per_cycle', 'force_seconds', 'training_seconds', 'prediction_seconds', 'initialization_seconds', 'accounted_step_seconds',
           'baseline_h_rmse_hartree', 'nn_residual_rmse_hartree', 'initial_h_rmse_hartree', 'initial_density_error', 'virtual_electron_leakage',
           'occupied_subspace_mismatch_count', 'block_diagonal_wrong_occupied_count', 'energy_error_hartree', 'max_force_error_hartree_per_bohr', 'final_density_error', 'commutator_max']
PAIRS = [('poly4_h_d_loss', 'poly4'), ('poly4_h_d_loss', 'linear_h_d_loss'), ('linear_h_d_loss', 'poly4')]

R = {arm: [json.loads((ROOT / arm / f'result_{i:05d}.json').read_text()) for i in range(1, END + 1)] for arm in ARMS}
col = lambda arm, key, lo=START, hi=END: np.array([r[key] for r in R[arm][lo - 1:hi]], float)
rng = np.random.default_rng(0)


def block_ci(d, reps=5000):
    n = len(d); count = n // BLOCK + 1
    starts = rng.integers(0, n - BLOCK + 1, (reps, count))
    idx = (starts[..., None] + np.arange(BLOCK)).reshape(reps, -1)[:, :n]
    return np.percentile(d[idx].mean(axis=1), [2.5, 97.5]).tolist()


summary = dict(frames=END - START + 1, start=START, end=END, ci='95% moving-block bootstrap, 20-frame blocks',
               all_converged=all(r['converged'] for arm in R for r in R[arm]),
               hosts=sorted({r['hostname'] for arm in R for r in R[arm]}), job_ids=sorted({str(r['job_id']) for arm in R for r in R[arm]}),
               strict_reference_agreement_frames={arm: sum(r['consistent'] for r in R[arm][START - 1:]) for arm in R},
               means={arm: {w: {k: float(col(arm, k, *span).mean()) for k in METRICS} for w, span in WINDOWS.items()} for arm in R},
               max={arm: {k: float(col(arm, k).max()) for k in METRICS} for arm in R}, paired={})
for x, y in PAIRS:
    entry = {}
    for k in METRICS:
        d = col(x, k) - col(y, k); low, high = block_ci(d)
        entry[k] = dict(mean_difference=float(d.mean()), ci95_low=low, ci95_high=high, frames_lower=int((d < 0).sum()), frames_tied=int((d == 0).sum()), frames_higher=int((d > 0).sum()))
    summary['paired'][f'{x}_minus_{y}'] = entry

# The poly4 guess uses only reference history, so it must reproduce experiment 21 exactly on their shared frames.
frames = range(6, END + 1)
old = [json.loads(Path(f'/scratch/wz2999/experiments/poly4_vs_5_same_gpu/order_4/result_{i:05d}.json').read_text()) for i in frames]
new = R['poly4'][5:]
summary['poly4_reproduces_experiment_21'] = dict(
    frames=len(old), max_abs_initial_h_rmse_difference=max(abs(o['initial_h_rmse_hartree'] - n['initial_h_rmse_hartree']) for o, n in zip(old, new)),
    mean_cycles_here=float(np.mean([n['cycles'] for n in new])), mean_cycles_experiment_21=float(np.mean([o['cycles'] for o in old])))
assert summary['poly4_reproduces_experiment_21']['max_abs_initial_h_rmse_difference'] < 1e-10, 'poly4 guess differs from experiment 21'

(ROOT / 'summary.json').write_text(json.dumps(summary, indent=2))
print(json.dumps(summary, indent=2), flush=True)

for arm, (name, run_id) in ARMS.items():
    run = wandb.init(entity=ENTITY, project=PROJECT, id=run_id, name=name, resume='allow', dir=str(ROOT / arm), settings=wandb.Settings(init_timeout=60))
    for w, values in summary['means'][arm].items():
        for k, v in values.items():
            run.summary[f'mean_{w}/{k}'] = v
    run.summary['all_converged'] = summary['all_converged']
    print('WANDB_URL', name, run.url, flush=True)
    run.finish()
print('WANDB_SUMMARY_UPLOADED', flush=True)
