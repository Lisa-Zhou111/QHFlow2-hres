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
coords = np.array([[0., 0., 0.], [0.758, 0., 0.504], [-0.758, 0., 0.504]])
symbols = ['O', 'H', 'H']
(out / 'initial.xyz').write_text('3\nWater sanity check; coordinates in angstrom\n' + '\n'.join(f'{s} {r[0]:.12f} {r[1]:.12f} {r[2]:.12f}' for s, r in zip(symbols, coords)) + '\n')
start = time.perf_counter()
mol = gto.M(atom=list(zip(symbols, coords)), unit='Angstrom', basis='def2-svp', charge=0, spin=0, verbose=4, output=str(out / 'pyscf.log'))
mf = dft.RKS(mol)
mf.xc = 'pbe'
mf.grids.level = 3
mf.conv_tol = 1e-10
mf.conv_tol_grad = 1e-7
mf.max_cycle = 100
mf.chkfile = str(out / 'water.chk')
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
    'forces_shape_correct': bool(forces.shape == (3, 3)),
    'self_consistency_residual_small': bool(np.max(np.abs(commutator)) < 1e-6),
}
np.savez_compressed(out / 'reference.npz', atomic_numbers=mol.atom_charges(), coordinates_angstrom=coords, hamiltonian_hartree=hamiltonian, overlap=overlap, density_matrix=density, energy_hartree=energy, forces_hartree_per_bohr=forces, orbital_energies_hartree=mf.mo_energy, orbital_coefficients=mf.mo_coeff, occupations=mf.mo_occ)
summary = {
    'purpose': 'Single water geometry SCF and analytic-force validation, not an MD trajectory',
    'hostname': socket.gethostname(), 'job_id': os.environ.get('SLURM_JOB_ID'),
    'python_version': platform.python_version(), 'pyscf_version': pyscf.__version__,
    'method': 'RKS/PBE', 'basis': 'def2-svp', 'charge': 0, 'spin': 0, 'grid_level': 3,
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
