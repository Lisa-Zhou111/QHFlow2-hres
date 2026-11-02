from pathlib import Path
import json,numpy as np
from ase import Atoms,units
root=Path('/scratch/wz2999/experiments/independent_md_300');initial=[];report={}
for arm in ['D','E']:
 p=root/arm;s0=np.load(p/'frame_000.npz');initial.append((s0['coordinates_angstrom'],s0['velocities_ase']))
 residuals=[]
 for i in [1,2]:
  prev=np.load(p/f'frame_{i-1:03d}.npz');cur=np.load(p/f'frame_{i:03d}.npz');row=json.loads((p/f'result_{i:05d}.json').read_text())
  mass=Atoms(numbers=prev['atomic_numbers']).get_masses()[:,None];dt=units.fs
  f0=prev['forces_hartree_per_bohr']*units.Hartree/units.Bohr;f1=cur['forces_hartree_per_bohr']*units.Hartree/units.Bohr
  rp=prev['coordinates_angstrom']+dt*prev['velocities_ase']+.5*dt*dt*f0/mass
  vp=prev['velocities_ase']+.5*dt*(f0+f1)/mass
  re=float(abs(rp-cur['coordinates_angstrom']).max());ve=float(abs(vp-cur['velocities_ase']).max())
  assert re<1e-10 and ve<1e-10,(arm,i,re,ve)
  assert row['converged'] and row['scf_solution_valid'] and np.isfinite(row['energy_drift_hartree'])
  assert row['training_seconds']>0 if arm=='D' else row['training_seconds']==0
  residuals.append({'step':i,'position_residual_A':re,'velocity_residual_ASE':ve,'energy_drift_Ha':row['energy_drift_hartree']})
 report[arm]=residuals
assert all(np.array_equal(a,b) for a,b in zip(initial[0],initial[1]))
report['passed']=True;(root/'preflight_gate.json').write_text(json.dumps(report,indent=2));print(json.dumps(report))
