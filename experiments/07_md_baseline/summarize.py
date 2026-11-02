"""Summarize timestep baseline and four-way frozen-model comparison."""
import argparse,json
from pathlib import Path
import numpy as np
p=argparse.ArgumentParser(); p.add_argument('--coarse',required=True); p.add_argument('--fine',required=True); p.add_argument('--comparison',required=True); p.add_argument('--output',required=True); a=p.parse_args()
coarse=Path(a.coarse); fine=Path(a.fine); out=Path(a.output); out.mkdir(parents=True,exist_ok=True)
c=json.loads((coarse/'baseline.json').read_text()); f=json.loads((fine/'baseline.json').read_text()); cmp=json.loads((Path(a.comparison)/'comparison.json').read_text())
assert c['config']['steps']*c['config']['dt_fs']==f['config']['steps']*f['config']['dt_fs']
cc=np.load(coarse/'frame_000.npz'); ff=np.load(fine/'frame_000.npz')
assert np.array_equal(cc['coordinates_angstrom'],ff['coordinates_angstrom']) and np.array_equal(cc['velocities_ase'],ff['velocities_ase'])
posdiff=[]
for i in range(c['config']['steps']+1):
    rc=np.load(coarse/f'frame_{i:03d}.npz')['coordinates_angstrom']; rf=np.load(fine/f'frame_{2*i:03d}.npz')['coordinates_angstrom']
    posdiff.append(float(np.sqrt(np.mean((rc-rf)**2))))
base=dict(coarse_max_energy_drift_hartree=c['max_total_energy_drift_hartree'],fine_max_energy_drift_hartree=f['max_total_energy_drift_hartree'],coarse_drift_eV_per_atom=c['max_total_energy_drift_eV_per_atom'],fine_drift_eV_per_atom=f['max_total_energy_drift_eV_per_atom'],energy_drift_decreased_with_half_step=f['max_total_energy_drift_hartree']<c['max_total_energy_drift_hartree'],both_pass_short_drift_screen=c['energy_drift_screen_passed'] and f['energy_drift_screen_passed'],position_rmse_angstrom_at_shared_times=posdiff,scope='Short 3 fs numerical test, not proof of long trajectory stability')
report=dict(baseline=base,comparison=cmp['summary'],paired=cmp['paired'],all_consistent=cmp['all_consistent'],scope=cmp['scope'])
(out/'summary.json').write_text(json.dumps(report,indent=2)+'\n')
lines=['# Short MD baseline and frozen residual test','',cmp['scope'],'','| Guess | Converged | Consistent | Mean SCF cycles | Total cycles | Mean guess + SCF seconds |','|---|---:|---:|---:|---:|---:|']
for row in cmp['summary']: lines.append(f"| {row['method']} | {row['converged']}/12 | {row['consistent']}/12 | {row['cycles_mean']:.2f} | {row['cycles_total']} | {row['guess_plus_scf_seconds_mean']:.3f} |")
lines+=['','Timing excludes training, forces, startup and diagnostic work.','',f"Maximum NVE energy drift (0.25 fs): {base['coarse_max_energy_drift_hartree']:.8g} Hartree.",f"Maximum NVE energy drift (0.125 fs): {base['fine_max_energy_drift_hartree']:.8g} Hartree.",f"Final matched-time coordinate RMSE: {posdiff[-1]:.8g} Angstrom.",'','The model was frozen after training on one synthetic pair. A negative result does not rule out online residual learning.']
(out/'results.md').write_text('\n'.join(lines)+'\n'); print(json.dumps(report,indent=2),flush=True)
