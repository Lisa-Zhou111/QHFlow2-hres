import argparse,json
from pathlib import Path
import numpy as np
p=argparse.ArgumentParser();p.add_argument('--root',required=True);p.add_argument('--output',required=True);a=p.parse_args();root=Path(a.root);out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
results=[];missing=[]
for i in range(4):
 f=root/str(i)/'result.json'
 if not f.exists():missing.append(i)
 else:results.append(json.loads(f.read_text()))
if missing:
 (out/'incomplete.json').write_text(json.dumps(dict(missing_arms=missing,root=str(root)),indent=2));raise RuntimeError(f'Incomplete arms: {missing}; inspect job errors')
for result in results:
 result['summary']['initial_density_error_mean']=float(np.mean([x['initial_density_error'] for x in result['records']]))
 result['summary']['max_energy_error_hartree']=max(x['energy_error_hartree'] for x in result['records'])
 result['summary']['max_force_error_hartree_per_bohr']=max(x['max_force_error_hartree_per_bohr'] for x in result['records'])
by={r['summary']['method']:r for r in results};online=by['online']['records'];frozen=by['frozen']['records']
assert all(len(r['records'])==50 for r in results)
assert np.allclose(online[0]['initial_h_rmse_hartree'],frozen[0]['initial_h_rmse_hartree'],atol=1e-12,rtol=1e-6),'Online and frozen must start from same prediction'
paired={}
for name in ['frozen','previous_density','previous_hamiltonian']:
 b=by[name]['records'];paired[name]=dict(fewer_cycles=sum(x['cycles']<y['cycles'] for x,y in zip(online,b)),equal_cycles=sum(x['cycles']==y['cycles'] for x,y in zip(online,b)),more_cycles=sum(x['cycles']>y['cycles'] for x,y in zip(online,b)),online_lower_H_error=sum(x['initial_h_rmse_hartree']<y['initial_h_rmse_hartree'] for x,y in zip(online,b)) if name!='previous_density' else None)
blocks=[]
for lo,hi in [(0,12),(12,25),(25,38),(38,50)]:
 blocks.append(dict(frames=f'{lo+1}-{hi}',online_H_rmse=float(np.mean([r['initial_h_rmse_hartree'] for r in online[lo:hi]])),frozen_H_rmse=float(np.mean([r['initial_h_rmse_hartree'] for r in frozen[lo:hi]])),online_cycles=float(np.mean([r['cycles'] for r in online[lo:hi]])),frozen_cycles=float(np.mean([r['cycles'] for r in frozen[lo:hi]]))))
new_segment={}
for name,data in by.items():
 rr=data['records'][12:]
 new_segment[name]=dict(frames=len(rr),cycles_total=sum(x['cycles'] for x in rr),cycles_mean=float(np.mean([x['cycles'] for x in rr])),initial_H_rmse_mean=float(np.mean([x['initial_h_rmse_hartree'] for x in rr])) if name!='previous_density' else None)
report=dict(new_segment_13_to_50=new_segment,summary=[r['summary'] for r in results],paired=paired,blocks=blocks,per_frame=[dict(step=i+1,online_cycles=online[i]['cycles'],frozen_cycles=frozen[i]['cycles'],previous_density_cycles=by['previous_density']['records'][i]['cycles'],previous_hamiltonian_cycles=by['previous_hamiltonian']['records'][i]['cycles'],online_D_error=online[i]['initial_density_error'],frozen_D_error=frozen[i]['initial_density_error'],online_H_rmse=online[i]['initial_h_rmse_hartree'],frozen_H_rmse=frozen[i]['initial_h_rmse_hartree']) for i in range(50)],all_consistent=all(r['summary']['consistent']==50 for r in results),timing_definition='Accounted time sums inference, initial-density construction, SCF, forces and training; excludes startup, warmup, Fock reconstruction, verification and checkpoint I/O. Arms run in separate allocations; the first 12 records are retained from the prior run, so combined timings are preliminary.',scope='One chronological replay extended to 50 temporally correlated frames; fixed trajectory, current-frame-only 5 Adam updates at lr=1e-3; not autonomous online MD',hosts={r['summary']['method']:r['config']['hostname'] for r in results})
(out/'summary.json').write_text(json.dumps(report,indent=2)+'\n')
lines=['# Online replay pilot results','',report['scope'],'','| Method | Mean cycles | Total cycles | Mean H RMSE (Ha) | Mean prediction (s) | Mean training (s) | Mean accounted time (s) | Consistent frames |','|---|---:|---:|---:|---:|---:|---:|---:|']
for r in report['summary']:
 err='N/A' if r['initial_h_rmse_mean_hartree'] is None else f"{r['initial_h_rmse_mean_hartree']:.6g}"
 lines.append(f"| {r['method']} | {r['cycles_mean']:.3f} | {r['cycles_total']} | {err} | {r['prediction_seconds_mean']:.3f} | {r['training_seconds_mean']:.3f} | {r['accounted_step_seconds_mean']:.3f} | {r['consistent']}/50 |")
lines+=['',report['timing_definition'],'','| Frame | Online cycles | Frozen cycles | Previous D cycles | Previous H cycles | Online H RMSE | Frozen H RMSE | Online D error | Frozen D error |','|---|---:|---:|---:|---:|---:|---:|---:|---:|']
for r in report['per_frame']:lines.append(f"| {r['step']} | {r['online_cycles']} | {r['frozen_cycles']} | {r['previous_density_cycles']} | {r['previous_hamiltonian_cycles']} | {r['online_H_rmse']:.6g} | {r['frozen_H_rmse']:.6g} | {r['online_D_error']:.6g} | {r['frozen_D_error']:.6g} |")
(out/'results.md').write_text('\n'.join(lines)+'\n');print(json.dumps(report,indent=2),flush=True)
