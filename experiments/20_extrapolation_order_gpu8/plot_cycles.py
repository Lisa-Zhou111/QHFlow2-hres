"""Upload overlaid SCF-cycles-per-frame charts for orders 1-8 to W&B."""
import json
from pathlib import Path
import wandb

ENTITY = 'jl16678-new-york-university'; PROJECT = 'aspirin-extrapolation-order'
p = Path('/scratch/wz2999/experiments/extrapolation_order_gpu8')
START, END, WINDOW = 5, 300, 21
ORDERS = range(1, 9)
frames = list(range(START, END + 1))
cycles = {o: [json.loads((p / f'order_{o}/result_{i:05d}.json').read_text())['cycles'] for i in frames] for o in ORDERS}


def rolling(values, window=WINDOW):
    """Centered mean; windows are truncated at the ends of the trajectory."""
    half = window // 2
    return [sum(values[max(0, i - half):i + half + 1]) / len(values[max(0, i - half):i + half + 1]) for i in range(len(values))]


keys = [f'order {o}' for o in ORDERS]
run = wandb.init(entity=ENTITY, project=PROJECT, id='gpu-h200-cycles-per-frame', name='cycles-per-frame-gpu-h200-orders1-8',
                 group='replay-300-gpu-h200', job_type='summary', resume='allow', dir=str(p),
                 config=dict(start_frame=START, end_frame=END, rolling_window=WINDOW), settings=wandb.Settings(init_timeout=60))
table = wandb.Table(columns=['frame'] + keys, data=[[f] + [cycles[o][i] for o in ORDERS] for i, f in enumerate(frames)])
run.log({
    'scf_cycles_per_frame': wandb.plot.line_series(xs=frames, ys=[cycles[o] for o in ORDERS], keys=keys,
                                                   title='SCF cycles per frame', xname='frame'),
    'scf_cycles_rolling_mean': wandb.plot.line_series(xs=frames, ys=[rolling(cycles[o]) for o in ORDERS], keys=keys,
                                                      title=f'SCF cycles per frame ({WINDOW}-frame rolling mean)', xname='frame'),
    'scf_cycles_table': table,
})
for o in ORDERS:
    run.summary[f'mean_cycles_order_{o}'] = sum(cycles[o]) / len(cycles[o])
print('WANDB_URL', run.url, flush=True)
run.finish()
print('WANDB_CYCLES_UPLOADED', flush=True)
