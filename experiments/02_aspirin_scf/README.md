# Aspirin single-point validation: B3LYP / 6-31G*

This experiment repeats validation 1 with neutral singlet aspirin (C9H8O4, 21 atoms, 94 electrons).
Only an initial geometry is borrowed from the existing rMD17 aspirin file, row 0 (original MD17 index 161596), in Angstrom. Dataset energy/force labels are NOT used. This does not require offline dataset training.

## Settings
- PySCF RKS, the installed PySCF/Libxc B3LYP alias; its resolved definition is recorded in summary.json.
- 6-31G* with spherical d functions (cart=False, PySCF convention).
- Integration grid level 3; no density fitting.
- SCF energy tolerance 1e-10 Hartree, gradient tolerance 1e-7, maximum 100 cycles.
- Analytic nuclear forces, reported in Hartree/Bohr.
- H rebuilt from the converged density, in native PySCF AO ordering.
- Initial geometry is not optimized. This is not yet MD or neural-network training.

## Run
From the repository root:

```bash
mkdir -p /scratch/wz2999/experiments/hres_aspirin_scf
sbatch experiments/02_aspirin_scf/run.sbatch
```

The job requests 8 CPU cores, 8 GB RAM, and 20 minutes. It reuses the existing read-only srt container overlay.
Outputs go to /scratch/wz2999/experiments/hres_aspirin_scf/<job_id>/.
initial.xyz and geometry_source.json record the geometry and provenance.
reference.npz contains H, S, density, orbital data, energy, and forces.
summary.json records versions, settings, SCF history, and numerical checks.
This validates numerical sanity; it is not a finite-difference force test or proof of MD stability.

## First successful run
- Slurm job 18620530, cs611, COMPLETED, exit 0; total elapsed 68 seconds.
- RKS/B3LYP / 6-31G*, 198 AO functions, 94 electrons.
- Energy: -648.6299572314737 Hartree; 19 logged SCF cycles.
- All seven sanity checks passed; calculation elapsed approximately 59.93 seconds.
- Net-force maximum component about 1.19e-4 Hartree/Bohr; grid/force accuracy has not been validated for long MD.
- Outputs: /scratch/wz2999/experiments/hres_aspirin_scf/18620530/
