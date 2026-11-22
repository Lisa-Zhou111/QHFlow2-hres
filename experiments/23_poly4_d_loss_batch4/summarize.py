"""Paired statistics for the batch-4 arms against each other and against experiment 22; adds window means to the two new W&B runs only."""
import json
from pathlib import Path
import numpy as np
import wandb

ENTITY = 'jl16678-new-york-university'; PROJECT = 'aspirin-poly4-d-loss'
ROOT = Path('/scratch/wz2999/experiments/poly4_d_loss_batch4'); OLD = Path('/scratch/wz2999/experiments/poly4_d_loss')
NEW = {'batch4_recent': ('poly4 H_D loss batch4 recent', 'poly4-h-d-loss-batch4-recent'), 'batch4_random': ('poly4 H_D loss batch4 random', 'poly4-h-d-loss-batch4-random')}
START, END = 5, 300
BLOCK = 20  # frames are autocorrelated, so CIs resample blocks rather than single frames
WINDOWS = {'5_300': (5, 300), '5_100': (5, 100), '101_200': (101, 200), '201_300': (201, 300)}
METRICS = ['cycles', 'scf_seconds', 'seconds_per_cycle', 'force_seconds', 'training_seconds', 'prediction_seconds', 'initialization_seconds', 'accounted_step_seconds',
           'baseline_h_rmse_hartree', 'nn_residual_rmse_hartree', 'initial_h_rmse_hartree', 'initial_density_error', 'virtual_electron_leakage',
           'occupied_subspace_mismatch_count', 'block_diagonal_wrong_occupied_count', 'energy_error_hartree', 'max_force_error_hartree_per_bohr', 'final_density_error', 'commutator_max']
# Only the first pair shares a job, so only its timing differences are same-job comparisons.
PAIRS = [('batch4_recent', 'batch4_random'), ('batch4_recent', 'batch1'), ('batch4_random', 'batch1'), ('batch4_recent', 'poly4'), ('batch4_random', 'poly4')]

load = lambda root, arm: [json.loads((root / arm / f'result_{i:05d}.json').read_text()) for i in range(1, END + 1)]
R = {arm: load(ROOT, arm) for arm in NEW}
R['batch1'] = load(OLD, 'poly4_h_d_loss'); R['poly4'] = load(OLD, 'poly4')
col = lambda arm, key, lo=START, hi=END: np.array([r[key] for r in R[arm][lo - 1:hi]], float)
rng = np.random.default_rng(0)


def block_ci(d, reps=5000):
    n = len(d); count = n // BLOCK + 1
    starts = rng.integers(0, n - BLOCK + 1, (reps, count))
    idx = (starts[..., None] + np.arange(BLOCK)).reshape(reps, -1)[:, :n]
    return np.percentile(d[idx].mean(axis=1), [2.5, 97.5]).tolist()


# The extrapolation baseline uses only reference history, so it must match experiment 22 on every frame.
baseline_diff = max(abs(x['baseline_h_rmse_hartree'] - y['baseline_h_rmse_hartree']) for arm in NEW for x, y in zip(R[arm], R['batch1']))
assert baseline_diff < 1e-10, f'poly4 baseline differs from experiment 22: {baseline_diff}'

summary = dict(frames=END - START + 1, start=START, end=END, ci='95% moving-block bootstrap, 20-frame blocks',
               all_converged=all(r['converged'] for arm in R for r in R[arm]), max_baseline_h_rmse_difference_vs_exp22=baseline_diff,
               hosts={arm: sorted({r['hostname'] for r in R[arm]}) for arm in R}, job_ids={arm: sorted({str(r['job_id']) for r in R[arm]}) for arm in R},
               gpu_note='batch-4 arms share a job; batch1 and poly4 come from experiment 22, a different job, so timing differences against them are not same-job comparisons',
               batch_sizes_seen={arm: sorted({r['batch_size_used'] for r in R[arm]}) for arm in NEW},
               strict_reference_agreement_frames={arm: sum(r['consistent'] for r in R[arm][START - 1:]) for arm in R},
               means={arm: {w: {k: float(col(arm, k, *span).mean()) for k in METRICS} for w, span in WINDOWS.items()} for arm in R},
               max={arm: {k: float(col(arm, k).max()) for k in METRICS} for arm in R}, paired={})
for x, y in PAIRS:
    entry = {}
    for k in METRICS:
        d = col(x, k) - col(y, k); low, high = block_ci(d)
        entry[k] = dict(mean_difference=float(d.mean()), ci95_low=low, ci95_high=high, frames_lower=int((d < 0).sum()), frames_tied=int((d == 0).sum()), frames_higher=int((d > 0).sum()))
    summary['paired'][f'{x}_minus_{y}'] = entry

(ROOT / 'summary.json').write_text(json.dumps(summary, indent=2))
print(json.dumps({k: summary[k] for k in ['all_converged', 'hosts', 'batch_sizes_seen', 'strict_reference_agreement_frames']}, indent=2), flush=True)

for arm, (name, run_id) in NEW.items():
    run = wandb.init(entity=ENTITY, project=PROJECT, id=run_id, name=name, resume='allow', dir=str(ROOT / arm), settings=wandb.Settings(init_timeout=60))
    for w, values in summary['means'][arm].items():
        for k, v in values.items():
            run.summary[f'mean_{w}/{k}'] = v
    run.summary['all_converged'] = summary['all_converged']
    print('WANDB_URL', name, run.url, flush=True)
    run.finish()
print('WANDB_SUMMARY_UPLOADED', flush=True)
