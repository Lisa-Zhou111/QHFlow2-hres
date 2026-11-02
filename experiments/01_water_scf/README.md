# Validation 1: single water geometry

This is a single-point calculation, not geometry optimization or an MD trajectory.
No neural network, external training data, or GPU is required.

## Calculation
- Neutral singlet water, atom order O/H/H; coordinates in the Python script.
- PySCF restricted Kohn-Sham DFT, PBE / def2-SVP, grid level 3.
- Energy tolerance 1e-10 Hartree; orbital-gradient tolerance 1e-7.
- Analytic forces are minus nuclear gradients, in Hartree/Bohr.
- Hamiltonian is the KS/Fock matrix rebuilt at the converged density in native PySCF AO order.
- This structure is intentionally not optimized; nonzero forces are expected.

## Run on Torch
From the repository root:

```bash
mkdir -p /scratch/wz2999/experiments/hres_water_scf
sbatch experiments/01_water_scf/run.sbatch
```

The job uses 4 CPU cores, 4 GB RAM, and a 10-minute limit. The existing srt container overlay is mounted read-only. Paths and Slurm account in run.sbatch are specific to this Torch account.

## Outputs
`/scratch/wz2999/experiments/hres_water_scf/<job_id>/` contains:
- initial.xyz: input geometry in Angstrom.
- reference.npz: H, S, density, orbitals, energy, forces, and coordinates with explicit units in keys.
- summary.json: settings, versions, convergence history, numerical diagnostics, and checks.
- pyscf.log and water.chk: PySCF calculation log and checkpoint.

The script fails if SCF does not converge or checks fail. Checks cover finite results, Hamiltonian symmetry, positive-definite overlap, correct electron count, force shape, and a small SCF commutator. These are sanity checks, not a full force finite-difference validation or a test of MD stability.

## First successful run
- Slurm job: 18614004; compute node: cs677.hpc.nyu.edu; exit code 0.
- Python 3.12.4, PySCF 2.8.0; 8 logged SCF cycles.
- Energy: -76.2628665929971 Hartree; 24 AO basis functions; 10 electrons.
- All seven script checks passed; maximum SCF commutator element: 4.07e-8.
- Script calculation elapsed: approximately 3.90 seconds; total Slurm elapsed: 11 seconds.
- Results: /scratch/wz2999/experiments/hres_water_scf/18614004/
