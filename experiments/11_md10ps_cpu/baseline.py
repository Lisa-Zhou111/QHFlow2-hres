"""Short NVE baseline using ASE VelocityVerlet and converged PySCF forces."""
import argparse,json,os,time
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
config['steps']=10000; config['scope']='10 ps NVE, 1 fs; baseline for chronological online replay'
(out/'config.json').write_text(json.dumps(config,indent=2)+'\n')
class DFTCalculator(Calculator):
    implemented_properties=['energy','forces']
    def __init__(self):
        super().__init__(); self.dm=ref['density_matrix'].copy(); self.index=0
    def calculate(self,atoms=None,properties=('energy','forces'),system_changes=all_changes):
        super().calculate(atoms,properties,system_changes)
        mol=gto.M(atom=list(zip(z.tolist(),self.atoms.positions)),basis='6-31g*',unit='Angstrom',cart=False,charge=0,spin=0,verbose=0)
        mf=dft.RKS(mol); mf.xc='b3lyp'; mf.grids.level=3; mf.conv_tol=1e-11; mf.conv_tol_grad=1e-8; mf.max_cycle=100; mf.max_memory=6000; mf.chkfile=None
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

assert a.dt==1.0 and 0<a.steps<=10000
source=Path('/scratch/wz2999/experiments/hres_md_baseline/18683868/0')
def atomic_frame(path, **data):
    tmp=path.with_suffix('.tmp')
    with tmp.open('wb') as f: np.savez_compressed(f,**data)
    tmp.replace(path)
if not (out/'frame_000.npz').exists():
    snap=np.load(source/'frame_000.npz')
    first=json.loads((source/'baseline.json').read_text())['frames'][0]
    atomic_frame(out/'frame_000.npz',**dict(snap),row_json=json.dumps(first))
paths=list(out.glob('frame_*.npz'))
last=max(int(x.stem.split('_')[1]) for x in paths)
assert last<=a.steps
snap=np.load(out/f'frame_{last:03d}.npz')
first=np.load(out/'frame_000.npz'); firstrow=json.loads(str(first['row_json']))
atoms=Atoms(numbers=z,positions=snap['coordinates_angstrom']);atoms.set_velocities(snap['velocities_ase'])
calc=DFTCalculator();calc.dm=snap['density'].copy();calc.index=last+1;calc.atoms=atoms.copy()
calc.results={'energy':float(snap['energy_hartree'])*units.Hartree,'forces':snap['forces_hartree_per_bohr']*units.Hartree/units.Bohr}
calc.state={k:snap[k].copy() for k in ['energy_hartree','hamiltonian_hartree','density','overlap','forces_hartree_per_bohr']}
atoms.calc=calc;dyn=VelocityVerlet(atoms,timestep=a.dt*units.fs)
print('BASELINE_RESUME',last,flush=True)
for step in range(last+1,a.steps+1):
    dyn.run(1)
    e=atoms.get_potential_energy(); f=atoms.get_forces(); kinetic=atoms.get_kinetic_energy()
    row=dict(step=step,time_fs=step*a.dt,potential_hartree=e/units.Hartree,kinetic_hartree=kinetic/units.Hartree,total_hartree=(e+kinetic)/units.Hartree,temperature_K=2*kinetic/(config['temperature_dof']*units.kB),max_force_eV_per_A=float(np.max(np.abs(f))),momentum_ase=atoms.get_momenta().sum(axis=0).tolist(),**calc.metrics)
    assert np.isfinite(row['total_hartree']) and np.isfinite(atoms.get_velocities()).all()
    row['energy_drift_hartree']=row['total_hartree']-firstrow['total_hartree']
    atomic_frame(out/f'frame_{step:03d}.npz',atomic_numbers=z,coordinates_angstrom=atoms.positions,velocities_ase=atoms.get_velocities(),row_json=json.dumps(row),**calc.state)
    tmp=out/'progress.tmp';tmp.write_text(json.dumps(row,indent=2)+'\n');tmp.replace(out/'progress.json')
    print('BASELINE_FRAME',step,row['energy_drift_hartree'],row['scf_cycles'],flush=True)
print('BASELINE_SEGMENT_COMPLETE',a.steps,flush=True)
