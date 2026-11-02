import json
from pathlib import Path
import wandb

ENTITY='jl16678-new-york-university'; PROJECT='aspirin-extrapolation-order'
p=Path('/scratch/wz2999/experiments/extrapolation_order_gpu8')
summary={}
metrics=['cycles','initial_h_rmse_hartree','initial_density_error','energy_error_hartree','max_force_error_hartree_per_bohr','final_density_error','virtual_electron_leakage','occupied_subspace_mismatch_count','block_diagonal_wrong_occupied_count','scf_seconds','force_seconds','accounted_step_seconds','diagnostic_seconds','total_with_diagnostics_seconds','frame_compute_seconds']
for order in range(1,9):
    rows=[json.loads((p/f'order_{order}/result_{i:05d}.json').read_text()) for i in range(5,301)]
    summary[str(order)]={'frames':len(rows),'start':5,'end':300,'all_converged':all(r['converged'] for r in rows),'strict_reference_agreement_count':sum(r['consistent'] for r in rows),'mean':{k:sum(r[k] for r in rows)/len(rows) for k in metrics},'max':{k:max(r[k] for r in rows) for k in metrics},'sum_seconds':{k:sum(r[k] for r in rows) for k in metrics if k.endswith('_seconds')}}
(p/'summary_00005_00300.json').write_text(json.dumps(summary,indent=2))
print(json.dumps(summary,indent=2))

# Upload aggregate summary to W&B.
run=wandb.init(entity=ENTITY,project=PROJECT,
               id='gpu-h200-summary-orders1-8',
               name='summary-gpu-h200-orders1-8',
               group='replay-300-gpu-h200',
               job_type='summary',resume='allow',
               dir=str(p),
               settings=wandb.Settings(init_timeout=60))
run.define_metric('order')
run.define_metric('*',step_metric='order')

for order in range(1,9):
    s=summary[str(order)]
    row={'order':order,'all_converged':s['all_converged'],'strict_reference_agreement_count':s['strict_reference_agreement_count']}
    row.update({'mean_'+k:s['mean'][k] for k in metrics})
    row.update({'max_'+k:s['max'][k] for k in metrics})
    run.log(row,step=order)

# Upload summary JSON as an artifact.
art=wandb.Artifact('extrapolation-order-gpu-h200-summary',type='summary',
                   description='Per-order aggregate metrics for GPU H200 polynomial-H extrapolation orders 1-8, frames 5-300')
art.add_file(str(p/'summary_00005_00300.json'))
run.log_artifact(art)
run.finish()
print('WANDB_SUMMARY_UPLOADED',flush=True)
