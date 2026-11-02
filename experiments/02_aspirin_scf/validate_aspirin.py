"""Single-point DFT sanity check; no ML and no MD propagation."""
import argparse
import json
import os
import platform
import socket
import time
from pathlib import Path
import numpy as np
import pyscf
from pyscf import dft, gto, lib

parser = argparse.ArgumentParser()
parser.add_argument('--output', required=True)
args = parser.parse_args()
out = Path(args.output)
out.mkdir(parents=True, exist_ok=True)
lib.num_threads(int(os.environ.get('SLURM_CPUS_PER_TASK', '2')))
source_path = '/scratch/wz2999/srdft/data/rmd17/npz_data/rmd17_aspirin.npz'
with np.load(source_path, allow_pickle=False) as data:
    charges = data['nuclear_charges'].copy()
    coords = data['coords'][0].copy()
    old_index = int(data['old_indices'][0])
assert dict(zip(*np.unique(charges, return_counts=True))) == {1: 8, 6: 9, 8: 4}
assert coords.shape == (21, 3) and np.isfinite(coords).all()
symbols = [{1: 'H', 6: 'C', 8: 'O'}[int(z)] for z in charges]
source_info = {'file': source_path, 'row_index': 0, 'original_md17_index': old_index, 'coordinate_unit': 'Angstrom', 'usage': 'Geometry only; original energies and forces are not used'}
(out / 'geometry_source.json').write_text(json.dumps(source_info, indent=2) + '\n')
(out / 'initial.xyz').write_text(str(len(symbols)) + '\nAspirin; rMD17 row 0; coordinates in Angstrom\n' + '\n'.join(f'{s} {r[0]:.14f} {r[1]:.14f} {r[2]:.14f}' for s, r in zip(symbols, coords)) + '\n')
start = time.perf_counter()
mol = gto.M(atom=list(zip(symbols, coords)), unit='Angstrom', basis='6-31g*', cart=False, charge=0, spin=0, verbose=4, output=str(out / 'pyscf.log'))
mf = dft.RKS(mol)
mf.xc = 'b3lyp'
mf.max_memory = 6000
mf.grids.level = 3
mf.conv_tol = 1e-10
mf.conv_tol_grad = 1e-7
mf.max_cycle = 100
mf.chkfile = str(out / 'aspirin.chk')
cycles = []
def callback(env):
    cycles.append({'cycle': int(env['cycle']) + 1, 'energy_hartree': float(env['e_tot'])})
mf.callback = callback
energy = mf.kernel()
if not mf.converged:
    raise RuntimeError('SCF did not converge; no valid reference result produced')
density = mf.make_rdm1()
overlap = mf.get_ovlp()
# Rebuild the physical KS matrix at the converged density, without DIIS history.
hamiltonian = mf.get_fock(dm=density)
forces = -mf.nuc_grad_method().kernel()
electron_count = float(np.trace(density @ overlap))
commutator = hamiltonian @ density @ overlap - overlap @ density @ hamiltonian
checks = {
    'scf_converged': bool(mf.converged),
    'all_finite': bool(all(np.isfinite(x).all() for x in [energy, hamiltonian, overlap, density, forces])),
    'hamiltonian_symmetric': bool(np.max(np.abs(hamiltonian-hamiltonian.T)) < 1e-10),
    'overlap_positive_definite': bool(np.linalg.eigvalsh(overlap).min() > 0),
    'electron_count_correct': bool(abs(electron_count - mol.nelectron) < 1e-8),
    'forces_shape_correct': bool(forces.shape == (21, 3)),
    'self_consistency_residual_small': bool(np.max(np.abs(commutator)) < 1e-6),
}
np.savez_compressed(out / 'reference.npz', atomic_numbers=mol.atom_charges(), coordinates_angstrom=coords, hamiltonian_hartree=hamiltonian, overlap=overlap, density_matrix=density, energy_hartree=energy, forces_hartree_per_bohr=forces, orbital_energies_hartree=mf.mo_energy, orbital_coefficients=mf.mo_coeff, occupations=mf.mo_occ)
summary = {
    'purpose': 'Single aspirin geometry SCF and analytic-force validation, not an MD trajectory',
    'hostname': socket.gethostname(), 'job_id': os.environ.get('SLURM_JOB_ID'),
    'python_version': platform.python_version(), 'pyscf_version': pyscf.__version__,
    'method': 'RKS/B3LYP', 'basis': '6-31G*', 'cartesian_ao': False, 'geometry_source': source_info, 'xc_definition': str(dft.libxc.parse_xc(mf.xc)), 'charge': 0, 'spin': 0, 'grid_level': 3,
    'conv_tol': mf.conv_tol, 'conv_tol_grad': mf.conv_tol_grad,
    'density_fitting': False, 'atom_order': symbols, 'coordinates_angstrom': coords.tolist(),
    'ao_convention': 'Native PySCF AO ordering; not converted to QHFlow/e3nn',
    'energy_hartree': float(energy), 'nao': int(mol.nao_nr()),
    'electron_count': electron_count, 'scf_cycles_logged': len(cycles),
    'forces_hartree_per_bohr': forces.tolist(),
    'net_force_hartree_per_bohr': forces.sum(axis=0).tolist(),
    'max_hamiltonian_asymmetry': float(np.max(np.abs(hamiltonian-hamiltonian.T))),
    'max_scf_commutator': float(np.max(np.abs(commutator))),
    'elapsed_seconds': time.perf_counter()-start, 'checks': checks, 'scf_history': cycles,
}
(out / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
print(json.dumps(summary, indent=2), flush=True)
if not all(checks.values()):
    raise RuntimeError('Validation failed; inspect summary.json')
print('VALIDATION PASSED', flush=True)
