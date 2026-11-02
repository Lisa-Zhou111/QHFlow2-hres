"""Graph per-order means (frames 5-300). `render` writes the PNG; `upload` sends it and native charts to W&B."""
import json
import sys
from pathlib import Path

p = Path('/scratch/wz2999/experiments/extrapolation_order_gpu8')
PNG = p / 'metrics_by_order.png'
summary = json.loads((p / 'summary_00005_00300.json').read_text())
ORDERS = list(range(1, 9))
# SCF time is left out on purpose: each order mostly ran on a different node, so times are not comparable.
PANELS = [('cycles', 'Mean SCF cycles per frame', False, '{:.3f}'),
          ('initial_h_rmse_hartree', 'Initial Hamiltonian RMSE (Ha, log scale)', True, '{:.2e}'),
          ('initial_density_error', 'Initial density error (log scale)', True, '{:.2e}'),
          ('virtual_electron_leakage', 'Virtual electron leakage (log scale)', True, '{:.2e}')]
values = {k: [summary[str(o)]['mean'][k] for o in ORDERS] for k, *_ in PANELS}


def render():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import LogLocator, NullFormatter

    SURFACE, INK, SECONDARY, MUTED, GRID, AXIS, SERIES = '#fcfcfb', '#0b0b0b', '#52514e', '#898781', '#e1e0d9', '#c3c2b7', '#2a78d6'
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), facecolor=SURFACE, layout='constrained')
    fig.suptitle('Extrapolation order 4–5 gives the best initial guess; error rises again from order 6',
                 color=INK, fontsize=14, fontweight='bold', x=0.01, ha='left')
    for ax, (key, title, log, fmt) in zip(axes.flat, PANELS):
        y = values[key]
        best = min(range(len(y)), key=y.__getitem__)
        ax.set_facecolor(SURFACE)
        ax.plot(ORDERS, y, color=SERIES, lw=2, zorder=2)
        ax.scatter(ORDERS, y, s=44, color=SERIES, edgecolor=SURFACE, linewidth=1.5, zorder=3)
        ax.scatter(ORDERS[best], y[best], s=110, color=SERIES, edgecolor=INK, linewidth=1.5, zorder=4)
        if log:
            ax.set_yscale('log')
            ax.yaxis.set_major_locator(LogLocator(base=10, subs=(1, 2, 3, 5)))
            ax.yaxis.set_minor_formatter(NullFormatter())
            ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f'{v:.0e}'))
        ax.margins(y=0.2)
        ax.annotate(f'Lowest: order {ORDERS[best]}, {fmt.format(y[best])}', (ORDERS[best], y[best]), xytext=(0, -24),
                    textcoords='offset points', ha='center', color=INK, fontsize=10, fontweight='bold')
        ax.set_title(title, loc='left', color=INK, fontsize=11, pad=10)
        ax.set_xticks(ORDERS)
        ax.set_xlabel('Extrapolation order', color=SECONDARY, fontsize=10)
        ax.tick_params(colors=MUTED, length=0, labelsize=9.5, which='both')
        ax.grid(axis='y', color=GRID, lw=0.8, which='major')
        ax.set_axisbelow(True)
        for side in ('top', 'right', 'left'):
            ax.spines[side].set_visible(False)
        ax.spines['bottom'].set_color(AXIS)
    fig.savefig(PNG, dpi=150, facecolor=SURFACE)
    print('WROTE', PNG)


def upload():
    import wandb
    run = wandb.init(entity='jl16678-new-york-university', project='aspirin-extrapolation-order', id='gpu-h200-metrics-by-order',
                     name='metrics-by-order-gpu-h200-orders1-8', group='replay-300-gpu-h200', job_type='summary', resume='allow',
                     dir=str(p), settings=wandb.Settings(init_timeout=60))
    keys = [k for k, *_ in PANELS]
    table = wandb.Table(columns=['order'] + keys, data=[[o] + [values[k][i] for k in keys] for i, o in enumerate(ORDERS)])
    logged = {'metrics_by_order': wandb.Image(str(PNG)), 'metrics_by_order_table': table}
    for key, title, *_ in PANELS:
        logged[f'by_order/{key}'] = wandb.plot.line(table, 'order', key, title=title)
    run.log(logged)
    print('WANDB_URL', run.url, flush=True)
    run.finish()


{'render': render, 'upload': upload}[sys.argv[1]]()
