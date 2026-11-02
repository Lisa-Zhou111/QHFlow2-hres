"""Short NVE baseline using ASE VelocityVerlet and converged PySCF forces."""
import argparse,json,os,time,shutil
from pathlib import Path
import numpy as np
from ase import Atoms,units
from ase.calculators.calculator import Calculator,all_changes
from ase.md.verlet import VelocityVerlet
from pyscf import gto,dft,lib
p=argparse.ArgumentParser(); p.add_argument('--output',required=True); p.add_argument('--dt',type=float,required=True); p.add_argument('--steps',type=int,required=True); a=p.parse_args()
out=Path(a.output); out.mkdir(parents=True,exist_ok=True); lib.num_threads(int(os.environ.get('SLURM_CPUS_PER_TASK','4')))
ref=np.load('/scratch/wz2999/experiments/hres_aspirin_scf/18620530/reference.npz'); z=ref['atomic_numbers']; r0=ref['coordinates_angstrom']
config=dict(dt_fs=a.dt,steps=a.steps,initial_temperature_K=300.,temperature_dof=3*len(z)-3,seed=20260927,method='RKS/B3LYP',basis='6-31G*',grid_level=3,conv_tol=1e-11,conv_tol_grad=1e-8,integrator='ASE VelocityVerlet',ensemble='NVE',initial_geometry='experiment02 reference; no minimization',remove_com=True,remove_rotation=False)
(out/'config.json').write_text(json.dumps(config,indent=2)+'\n')
class DFTCalculator(Calculator):
    implemented_properties=['energy','forces']
    def __init__(self):
        super().__init__(); self.dm=ref['density_matrix'].copy(); self.index=0
    def calculate(self,atoms=None,properties=('energy','forces'),system_changes=all_changes):
        super().calculate(atoms,properties,system_changes)
        mol=gto.M(atom=list(zip(z.tolist(),self.atoms.positions)),basis='6-31g*',unit='Angstrom',cart=False,charge=0,spin=0,verbose=4,output=str(out/f'scf_{self.index:03d}.log'))
        mf=dft.RKS(mol); mf.xc='b3lyp'; mf.grids.level=3; mf.conv_tol=1e-11; mf.conv_tol_grad=1e-8; mf.max_cycle=100; mf.max_memory=6000; mf.chkfile=str(out/f'scf_{self.index:03d}.chk')
        cycles=[]; mf.callback=lambda e:cycles.append(float(e['e_tot']))
        start=time.perf_counter(); energy=mf.kernel(dm0=self.dm); scf_time=time.perf_counter()-start
        if not mf.converged: raise RuntimeError('SCF failed: stop MD before propagation')
        self.dm=mf.make_rdm1(); h=mf.get_fock(dm=self.dm); s=mf.get_ovlp()
        start=time.perf_counter(); forces=-mf.nuc_grad_method().kernel(); force_time=time.perf_counter()-start
        comm=float(np.max(np.abs(h@self.dm@s-s@self.dm@h)))
        assert all(np.isfinite(x).all() for x in [h,self.dm,forces]) and comm<1e-6
        self.state=dict(energy_hartree=float(energy),hamiltonian_hartree=h,density=self.dm.copy(),overlap=s,forces_hartree_per_bohr=forces)
        self.metrics=dict(scf_cycles=len(cycles),scf_seconds=scf_time,force_seconds=force_time,commutator_max=comm)
        self.results={'energy':float(energy)*units.Hartree,'forces':forces*units.Hartree/units.Bohr}; self.index+=1
source=Path('/scratch/wz2999/experiments/hres_md_baseline/18683868/0')
assert a.dt==0.25 and a.steps==50
old=json.loads((source/'baseline.json').read_text())
assert old['config']['steps']==12 and old['config']['dt_fs']==a.dt
snap=np.load(source/'frame_012.npz')
for i in range(13): shutil.copy2(source/f'frame_{i:03d}.npz',out/f'frame_{i:03d}.npz')
atoms=Atoms(numbers=z,positions=snap['coordinates_angstrom'])
atoms.set_velocities(snap['velocities_ase'])
calc=DFTCalculator(); calc.dm=snap['density'].copy();calc.index=13
calc.atoms=atoms.copy()
calc.results={'energy':float(snap['energy_hartree'])*units.Hartree,'forces':snap['forces_hartree_per_bohr']*units.Hartree/units.Bohr}
calc.state={k:snap[k].copy() for k in ['energy_hartree','hamiltonian_hartree','density','overlap','forces_hartree_per_bohr']}
calc.metrics={k:old['frames'][-1][k] for k in ['scf_cycles','scf_seconds','force_seconds','commutator_max']}
atoms.calc=calc
assert np.array_equal(atoms.positions,snap['coordinates_angstrom'])
assert np.allclose(atoms.get_velocities(),snap['velocities_ase'],rtol=1e-14,atol=1e-14)
assert np.array_equal(atoms.get_forces(),calc.results['forces']) and calc.index==13
rows=old['frames'][:13]
config['resumed_from']=str(source/'frame_012.npz')
config['half_timestep_validation_scope']='Only first 3 fs tested at half timestep in experiment07'
(out/'config.json').write_text(json.dumps(config,indent=2)+'\n')
(out/'progress.json').write_text(json.dumps(rows,indent=2)+'\n')
dyn=VelocityVerlet(atoms,timestep=a.dt*units.fs)
print('RESUME_VERIFIED',12,flush=True)
def save(step):
    e=atoms.get_potential_energy(); f=atoms.get_forces(); kinetic=atoms.get_kinetic_energy()
    row=dict(step=step,time_fs=step*a.dt,potential_hartree=e/units.Hartree,kinetic_hartree=kinetic/units.Hartree,total_hartree=(e+kinetic)/units.Hartree,temperature_K=2*kinetic/(config['temperature_dof']*units.kB),max_force_eV_per_A=float(np.max(np.abs(f))),momentum_ase=atoms.get_momenta().sum(axis=0).tolist(),**atoms.calc.metrics)
    assert np.isfinite(row['total_hartree'])
    rows.append(row)
    np.savez_compressed(out/f'frame_{step:03d}.npz',atomic_numbers=z,coordinates_angstrom=atoms.positions,velocities_ase=atoms.get_velocities(),**atoms.calc.state)
    (out/'progress.json').write_text(json.dumps(rows,indent=2)+'\n')
    print('FRAME',step,round(row['total_hartree']-rows[0]['total_hartree'],10),row['scf_cycles'],flush=True)
for step in range(13,a.steps+1): dyn.run(1); save(step)
drift=np.array([r['total_hartree']-rows[0]['total_hartree'] for r in rows]); max_drift=float(np.max(np.abs(drift)))
report=dict(config=config,frames=rows,max_total_energy_drift_hartree=max_drift,max_total_energy_drift_eV_per_atom=max_drift*units.Hartree/len(z),screening_tolerance_eV_per_atom=1e-4,energy_drift_screen_passed=bool(max_drift*units.Hartree/len(z)<1e-4),scope='12.5 fs extended baseline; half-timestep comparison available only for initial 3 fs')
(out/'baseline.json').write_text(json.dumps(report,indent=2)+'\n')
xyz=[]
for i in range(a.steps+1):
    rr=np.load(out/f'frame_{i:03d}.npz')['coordinates_angstrom']; xyz.extend([str(len(z)),f'frame={i} time_fs={i*a.dt}']+[f'{s} {x:.12f} {y:.12f} {zz:.12f}' for s,(x,y,zz) in zip(atoms.get_chemical_symbols(),rr)])
(out/'trajectory.xyz').write_text('\n'.join(xyz)+'\n'); print('BASELINE_FINISHED',max_drift,flush=True)
