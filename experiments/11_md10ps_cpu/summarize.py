import argparse,json,csv
from pathlib import Path
import numpy as np
from hres_io import atomic_json
p=argparse.ArgumentParser();p.add_argument('--root',required=True);p.add_argument('--end',type=int,required=True);a=p.parse_args();root=Path(a.root)
methods=['online','frozen','previous_density','previous_hamiltonian'];allrows={};summaries=[]
for arm,method in enumerate(methods):
 rows=[json.loads((root/'arms'/str(arm)/f'result_{i:05d}.json').read_text()) for i in range(1,a.end+1)]
 assert all(r['step']==i and r['converged'] and r['consistent'] for i,r in enumerate(rows,1))
 allrows[method]=rows
 summary=dict(method=method,frames=len(rows),cycles_total=sum(r['cycles'] for r in rows),cycles_mean=float(np.mean([r['cycles'] for r in rows])),consistent=sum(r['consistent'] for r in rows),max_energy_error_hartree=max(r['energy_error_hartree'] for r in rows),max_force_error_hartree_per_bohr=max(r['max_force_error_hartree_per_bohr'] for r in rows))
 for key in ['initial_h_rmse_hartree','initial_density_error','prediction_seconds','scf_seconds','force_seconds','training_seconds','accounted_step_seconds','frame_compute_seconds']:
  values=[r[key] for r in rows if r[key] is not None];summary[key+'_mean']=float(np.mean(values)) if values else None
 summaries.append(summary)
base=[]
for i in range(a.end+1):
 with np.load(root/'baseline'/f'frame_{i:03d}.npz') as f:base.append(json.loads(str(f['row_json'])))
drift=np.array([r['total_hartree']-base[0]['total_hartree'] for r in base]);time_fs=np.arange(a.end+1,dtype=float)
base_summary=dict(steps=a.end,dt_fs=1.,time_ps=a.end/1000,max_absolute_energy_drift_hartree=float(abs(drift).max()),energy_drift_slope_hartree_per_ps=float(np.polyfit(time_fs/1000,drift,1)[0]),temperature_min_K=min(r['temperature_K'] for r in base),temperature_max_K=max(r['temperature_K'] for r in base))
paired={}
for method in methods[1:]:
 d=np.array([r['cycles'] for r in allrows['online']])-np.array([r['cycles'] for r in allrows[method]])
 paired[method]=dict(online_fewer=int((d<0).sum()),equal=int((d==0).sum()),online_more=int((d>0).sum()),saved_cycles=int(-d.sum()))
blocks=[]
for start in range(1,a.end+1,1000):
 end=min(start+999,a.end)
 for method,rows in allrows.items():
  block=rows[start-1:end];blocks.append(dict(start=start,end=end,method=method,cycles_mean=float(np.mean([r['cycles'] for r in block])),h_rmse_mean=float(np.mean([r['initial_h_rmse_hartree'] for r in block])) if method!='previous_density' else None,d_error_mean=float(np.mean([r['initial_density_error'] for r in block]))))
result=dict(completed=a.end==10000,steps=a.end,baseline=base_summary,methods=summaries,paired=paired,blocks=blocks,scope='Chronological teacher-forced online replay; NN originally H200, then CPU after recorded transition; PySCF CPU throughout; concurrent shared-node timings, not isolated end-to-end MD speedup')
atomic_json(root/'summary.json',result);atomic_json(root/'segments'/f'{a.end:05d}'/'summary.json',result)
flat=[dict(method=m,**{k:v for k,v in row.items() if k!='method' and not isinstance(v,(list,dict))}) for m,rows in allrows.items() for row in rows]
with (root/'per_frame_metrics.csv').open('w',newline='') as f:
 writer=csv.DictWriter(f,fieldnames=list(flat[0]));writer.writeheader();writer.writerows(flat)
text=['# Aspirin Hamiltonian residual: 1 fs / 10 ps CPU continuation experiment','',f'Completed {a.end}/10000 MD steps ({a.end/1000:g} ps).','', 'B3LYP / spherical 6-31G*, initial 300 K, NVE. Early frames used H200; subsequent frames use CPU (see cpu_transition.json); PySCF uses 3 CPU threads per worker. Same initial geometry/velocities and synthetic-pair pretrained starting checkpoint as prior experiments. Online: 5 Adam updates per newly converged frame, lr 0.001.','', '| Method | Frames | Total SCF cycles | Mean cycles | Initial H RMSE (Ha) | Initial D error | Consistent |','|---|---:|---:|---:|---:|---:|---:|']
for s in summaries:
 h='—' if s['initial_h_rmse_hartree_mean'] is None else f"{s['initial_h_rmse_hartree_mean']:.6g}"
 text.append(f"| {s['method']} | {s['frames']} | {s['cycles_total']} | {s['cycles_mean']:.4f} | {h} | {s['initial_density_error_mean']:.6g} | {s['consistent']} |")
text+=['','| Method | Predict s/frame | SCF s/frame | Force s/frame | Train s/frame | Accounted s/frame |','|---|---:|---:|---:|---:|---:|']
for s in summaries:text.append('| '+s['method']+' | '+' | '.join(f"{s[k+'_mean']:.4f}" for k in ['prediction_seconds','scf_seconds','force_seconds','training_seconds','accounted_step_seconds'])+' |')
text+=['','## Paired SCF comparison','', '| Comparison | Online fewer | Equal | Online more | Cycles saved by online |','|---|---:|---:|---:|---:|']
for m,s in paired.items():text.append(f"| vs {m} | {s['online_fewer']} | {s['equal']} | {s['online_more']} | {s['saved_cycles']} |")
text+=['','## Trend by 1,000 steps','','| Steps | Method | Mean cycles | H RMSE (Ha) | D error |','|---|---|---:|---:|---:|']
for b in blocks:
 h='—' if b['h_rmse_mean'] is None else f"{b['h_rmse_mean']:.6g}"
 text.append(f"| {b['start']}–{b['end']} | {b['method']} | {b['cycles_mean']:.4f} | {h} | {b['d_error_mean']:.6g} |")
text+=['','## MD numerical diagnostics','',f"Maximum absolute total-energy drift: {base_summary['max_absolute_energy_drift_hartree']:.6g} Ha.",f"Linear energy drift: {base_summary['energy_drift_slope_hartree_per_ps']:.6g} Ha/ps.",f"Instantaneous temperature range: {base_summary['temperature_min_K']:.3f}–{base_summary['temperature_max_K']:.3f} K.",'','## Interpretation limits\n\nTiming aggregates mix early GPU and later CPU execution; use cpu_transition.json boundaries for hardware-specific comparisons.','','SCF consistency checks compare each arm against tighter converged DFT on the same geometry (energy 1e-8 Ha, weighted density error 1e-7, maximum force difference 1e-6 Ha/Bohr, commutator 1e-6). This verifies electronic convergence, not 1 fs time-integration accuracy. No half-timestep validation over 10 ps has been performed. NVE is not held at 300 K.','', 'This is streaming teacher-forced replay on a pure-DFT trajectory, not independent model-driven geometry propagation. Timings include inference/training but are concurrent shared-node measurements; they do not establish isolated end-to-end MD speedup. Full segment wall time includes all five workers and I/O.','']
(root/'results.md').write_text('\n'.join(text))
if a.end==10000:
 with (root/'trajectory.xyz').open('w') as f:
  from ase import Atoms
  for i in range(a.end+1):
   with np.load(root/'baseline'/f'frame_{i:03d}.npz') as snap:
    atoms=Atoms(numbers=snap['atomic_numbers'],positions=snap['coordinates_angstrom'])
    f.write(f'{len(atoms)}\nstep={i} time_fs={i}\n')
    for symbol,r in zip(atoms.get_chemical_symbols(),atoms.positions):f.write(f'{symbol} {r[0]:.12f} {r[1]:.12f} {r[2]:.12f}\n')
print('SUMMARY_COMPLETE',a.end,flush=True)
