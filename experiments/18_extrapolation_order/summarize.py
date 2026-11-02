import json
from pathlib import Path
p=Path('/scratch/wz2999/experiments/extrapolation_order')
summary={}
metrics=['cycles','initial_h_rmse_hartree','initial_density_error','energy_error_hartree','max_force_error_hartree_per_bohr','final_density_error','virtual_electron_leakage','occupied_subspace_mismatch_count','block_diagonal_wrong_occupied_count','scf_seconds','force_seconds','accounted_step_seconds','diagnostic_seconds','total_with_diagnostics_seconds','frame_compute_seconds']
for order in range(1,5):
 rows=[json.loads((p/f'order_{order}/result_{i:05d}.json').read_text()) for i in range(5,301)]
 summary[str(order)]={'frames':len(rows),'start':5,'end':300,'all_converged':all(r['converged'] for r in rows),'strict_reference_agreement_count':sum(r['consistent'] for r in rows),'mean':{k:sum(r[k] for r in rows)/len(rows) for k in metrics},'max':{k:max(r[k] for r in rows) for k in metrics},'sum_seconds':{k:sum(r[k] for r in rows) for k in metrics if k.endswith('_seconds')}}
(p/'summary_00005_00300.json').write_text(json.dumps(summary,indent=2))
print(json.dumps(summary,indent=2))
