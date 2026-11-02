# Frozen-model initial-guess comparison

Aspirin, neutral closed-shell RKS/B3LYP, spherical 6-31G*, grid level 3, 4 CPU
threads. Previous geometry/density/H come from experiment 05 job 18665352.
The unseen geometry continues atom 13's +x displacement by another 0.001 A.
This is an easy synthetic extrapolation, not an MD-generated or independent
molecule test. The frozen checkpoint was fitted on only the preceding pair.

Prediction is saved before computing any new SCF reference. No optimizer is
created and the checkpoint file hash is verified unchanged. Four guesses:

1. PySCF default minao density (explicitly constructed, timed separately).
2. Previous converged AO density copied without projection or renormalization.
3. Previous H diagonalized using current S, occupied with 94 electrons.
4. Previous H + frozen predicted residual, diagonalized using current S.

Each solver is a fresh RKS instance with identical grids and thresholds:
conv_tol=1e-10, conv_tol_grad=1e-7, max_cycle=100. Three repetitions per method,
sequentially shuffled with a fixed seed. Cycles count callback iterations;
PySCF's final extra convergence check is not an additional callback iteration.

The reference uses default initialization at tighter thresholds 1e-12/1e-9.
It is a numerical reference, not a proven global ground state. Final energies,
densities and reconstructed Fock matrices are compared for every run; analytic
forces are compared once per method. Initial density error is
||S^(1/2)(D-D_ref)S^(1/2)||_F / N_e, permitting comparison of all four methods.
Initial H RMSE is reported only for methods 3 and 4, whose inputs are H guesses.
Copying D across geometries can slightly change Tr(D S_current); it is recorded.

SCF time excludes explicit initialization. Guess-plus-SCF includes initialization
and, for the network, warmed-up median prediction time. Common overlap, model
startup/warmup, force evaluation, historical training, job startup, and output
I/O are not included. These timings cannot establish end-to-end online MD speed.

Run run.sbatch. Outputs: comparison.json, partial.json, frozen_prediction.npz,
reference.npz, individual SCF logs and checkpoints. A favorable single-geometry
result is preliminary evidence only; necessity of residual learning requires
more unseen geometries, online costs and stronger history baselines.

## Result: job 18672552

All four methods agreed with the tighter reference within the declared tolerances.
Default: 19 cycles; all three history-based guesses: 10 cycles in every repeat.
The frozen residual predictor reduced initial H RMSE from 1.22123e-5 to
4.59041e-6 Hartree, but did not reduce cycles relative to copying previous H/D.
Guess-plus-SCF median seconds: default 33.7392, previous D 20.2999, previous H
19.9747, network 20.4695. Small timing differences should not be treated as
statistically established speedups. Prediction median: 0.1431 seconds.
No additional SCF acceleration from residual learning was demonstrated here.
Initial overlap-weighted density error improved only modestly vs previous H,
and copying previous D had the smallest initial density error.

Reference energy: -648.6299411796027 Hartree. Largest final energy discrepancy
across methods/repeats: 9.55e-12 Hartree. Largest tested force discrepancy:
3.09e-8 Hartree/Bohr. These support a common numerical solution on this geometry,
not a global ground-state proof. No model training occurred in this experiment.
