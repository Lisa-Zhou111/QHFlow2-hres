# Short DFT MD baseline and frozen residual evaluation

User-approved parameters: aspirin, neutral singlet, RKS/B3LYP, spherical
6-31G*, 300 K initial internal kinetic temperature, NVE, ASE VelocityVerlet.
Initial coordinates come from experiment 02. Velocities use seed 20260927,
center-of-mass momentum removal and temperature rescaling using 3N-3 DOF.
No geometry optimization, thermostat or rotation removal is performed.

Two independent baselines use exactly the same coordinates and velocities:
12 steps at 0.25 fs and 24 steps at 0.125 fs, both 3 fs total. Each geometry
uses fresh RKS with previous density initialization, grid level 3, SCF
conv_tol=1e-11 and conv_tol_grad=1e-8. Analytic forces are converted from
Hartree/Bohr to eV/Angstrom for ASE. Every converged frame is checkpointed;
SCF failure stops MD. Baseline total NVE energy drift and matched-time
coordinates are compared. The 1e-4 eV/atom short drift screening threshold is
not a long-time production MD accuracy claim.

Four independent guesses are evaluated on each of the same 12 coarse-trajectory
frames: default minao, previous converged density, previous H/current overlap,
and previous H plus frozen predicted residual/current overlap. The model is the
experiment 05 one-pair-trained checkpoint; no optimizer or online updates are
used. Previous H/D are always from the immediately preceding DFT baseline frame.
All 12 target geometries must differ from the two training geometries.
Methods use identical 1e-10/1e-7 SCF thresholds and are randomly ordered per frame.
Energy, density, commutator and analytic force differences are checked against
the more tightly converged baseline. Failures are recorded, never scored as wins.

Timing includes explicit initialization and inference, plus SCF. Force timing is
recorded separately; training, model startup/warmup, common overlap, I/O and
diagnostics are excluded. One run per method per geometry: small differences
are not statistically established speedups. Frames are temporally correlated.
A negative frozen-model result does not disprove the online-learning approach.

Submitted run chain (no Git commits/push):
- baseline array 18683868: /scratch/wz2999/experiments/hres_md_baseline/18683868/0
  and /scratch/wz2999/experiments/hres_md_baseline/18683868/1
- comparison 18683923, after both baseline tasks succeed:
  /scratch/wz2999/experiments/hres_md_baseline/18683923
- summary 18683953, after comparison succeeds:
  /scratch/wz2999/experiments/hres_md_baseline/18683953

Final artifacts: summary.json and results.md; per-frame metrics and failures
in comparison.json; trajectory.xyz, frame_*.npz and baseline.json per timestep.
These are scheduled jobs; submission alone does not establish successful results.
The two baseline tasks currently share a Slurm console log due to the original
%j naming; independent frame data and PySCF logs are separate. The saved array
script now uses %A_%a for future launches.
