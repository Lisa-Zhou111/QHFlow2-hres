import json,statistics,argparse
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--phase',required=True);a=p.parse_args();root=Path('/scratch/wz2999/experiments/ablation')/a.phase
by={arm:{int(f.stem.split('_')[1]):json.loads(f.read_text()) for f in (root/arm).glob('result_*.json')} for arm in 'ABCDE'}
common=sorted(set.intersection(*(set(v) for v in by.values()))-{1});keys=['cycles','initial_h_rmse_hartree','initial_density_error','virtual_electron_leakage','occupied_subspace_mismatch_count','block_diagonal_wrong_occupied_count','prediction_seconds','scf_seconds','force_seconds','training_seconds','accounted_step_seconds','total_with_diagnostics_seconds','frame_compute_seconds'];summary={}
for arm,dd in by.items():
 rows=[dd[i] for i in common];s={k:statistics.mean(r[k] for r in rows) if rows else None for k in keys};s.update(n=len(rows),converged=sum(r['converged'] for r in rows),consistent=sum(r['consistent'] for r in rows));summary[arm]=s
out=dict(phase=a.phase,matched_frames=common,arms=summary,comparisons={})
for left,right,label in [('B','A','baseline_effect_Hloss'),('C','A','loss_effect_previousH'),('D','B','loss_effect_linearH'),('D','C','baseline_effect_Dloss'),('D','E','NN_value_over_linear')]:
 ds=[by[left][i]['cycles']-by[right][i]['cycles'] for i in common];out['comparisons'][label]=dict(left=left,right=right,mean_cycle_difference=statistics.mean(ds) if ds else None,fewer=sum(v<0 for v in ds),equal=sum(v==0 for v in ds),more=sum(v>0 for v in ds))
(root/'summary.json').write_text(json.dumps(out,indent=2));lines=['# Ablation '+a.phase,'','Matched frames: '+str(len(common))+'; first-frame linear fallback excluded.','','| Arm | SCF cycles | H RMSE / Ha | Initial D error | Virtual electrons | Occupied mismatch count | Total accounted seconds |','|---|---:|---:|---:|---:|---:|---:|']
for arm,s in summary.items():lines.append('| '+arm+' | '+' | '.join(f'{s[k]:.6g}' if s[k] is not None else '-' for k in ['cycles','initial_h_rmse_hartree','initial_density_error','virtual_electron_leakage','occupied_subspace_mismatch_count','accounted_step_seconds'])+' |')
lines+=['','Same teacher-forced trajectory and initialization. SCF evaluated before training on this frame. Timings are concurrent, not isolated speedups. D-loss is orthonormal density MSE divided by constant target-projector RMS squared; H-loss preserves original per-frame residual-RMS normalization. Thus loss-scale choice is part of this comparison. Occupied mismatch is a principal-angle proxy, not an exact orbital assignment. Block-diagonal wrong count is an oracle diagnostic.']
(root/'results.md').write_text('\n'.join(lines)+'\n');print(json.dumps(out),flush=True)
