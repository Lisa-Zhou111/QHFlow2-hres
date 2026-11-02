# Temporal Hamiltonian residual interface smoke test

This stage checks the neural interface for aspirin / spherical 6-31G*. It does
not train on physical labels, propagate MD, or demonstrate SCF acceleration.
The reference Hamiltonian is the converged B3LYP result from experiment 02.

## Inputs and architecture

`TemporalResidualModel(layout)(R_previous, R_current, H_previous)` returns a
symmetric 198 x 198 residual in Hartree, in native PySCF AO ordering.
Positions are in Angstrom. Atom identity/order and the AO basis remain fixed.

- A shared QHFlow2 SO(2) geometry backbone encodes both geometries.
- All diagonal and directed off-diagonal blocks of H_previous enter learned
  contractions and are fused with node/pair geometry features before readout.
- The verified experiment 03 adapter handles 14 AOs on C/O and 2 on H.
  The upstream def2-SVP 14-slot representation is reused, not its hydrogen mask.
- The flow input is zero and time is fixed at zero. There is no ODE sampler.
- Default zero readout initialization produces H_guess = H_previous.
- The smoke test uses a tiny random model with nonzero readout first, to check
  that both reference inputs actually affect the residual; then tests zero init.

## Environment and execution

The existing PySCF overlay is read-only. Neural packages are installed in an
isolated scratch venv by setup_environment.sh, executed within the container.
Torch 2.6 CPU follows fairchem-core 2.6.0 package requirements. Temporary files
and pip cache use scratch because the login node /tmp was full.

Run setup_environment.sh in the container, then submit run.sbatch from this
repository. The job uses 4 CPU cores and an 8 GB memory limit. It creates
report.json and diagnostic_prediction.npz under the job-specific output folder.
Full resolved package versions are saved in environment.freeze.txt after setup.

## Checks

Finite symmetric output; finite nonzero parameter and input gradients;
reference geometry/matrix perturbation sensitivity; final-atom matrix coverage;
common translation invariance; exactly zero default residual. The current
geometry is a synthetic 0.001 Angstrom displacement, not an MD-generated frame.

Before scientific use: verify rotation covariance with the PySCF AO convention,
connect converged SCF residual targets, verify actual optimization, then test
SCF correction and MD. A successful interface test does not establish accuracy,
stable trajectories, or reduced SCF/wall time. Larger models and GPU execution
remain untested.

## Verified result

Torch job 18664885 completed successfully: all 14 checks passed.
Report: /scratch/wz2999/experiments/hres_network_smoke/18664885/report.json
The small model has 528,833 parameters. Output shape is 198 x 198; common
translation error was 3.47e-18 Hartree. All three input gradients were finite
and nonzero; both reference perturbations changed the predicted residual.
Zeroing the readout gave exactly zero residual and copied H_previous exactly.
The diagnostic test body took 4.41 seconds; complete job wall time was 40 seconds
including container startup/imports. These are not SCF acceleration benchmarks.
Peak reported batch memory was approximately 1 GB. TorchScript emitted annotation
warnings, but execution completed without errors. No optimizer update occurred.

After experiment 05's rotation fixes, regression job 18665354 also passed all
14 interface checks. The earlier result above predates these rotation fixes.
