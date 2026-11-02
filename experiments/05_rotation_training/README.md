# Rotation covariance and first physical residual training label

Stage 1 (rotation.py) independently determines native PySCF AO rotations by
least-squares fits to AO values at rotated spatial points. It checks the fit,
orthogonality and overlap transformation before testing three finite rotations
of a nonzero, random residual network. Inputs R_previous, R_current and
H_previous are all rotated consistently. A zero output cannot mask errors.

The initial prototype failed this check. Local GeometryEncoder adaptations now
convert backbone [component, channel] blocks to e3nn [channel, component] order,
use the same y,z,x axes as the AO/readout convention, match geometry/pair edges
by atom identities and compute transpose edges by explicit lookup. Grid
nonlinearities use a finer quadrature grid. Original upstream files are not
modified; these fixes are scoped to the online residual model.

Stage 2 (train_pair.py) generates a new B3LYP / spherical 6-31G* SCF solution
for a synthetic 0.001 Angstrom displacement of atom 13 along x. It uses the
previous converged H, diagonalized with the current overlap, to form the SCF
initial density. The converged target is H_current - H_previous. The model
inputs never include H_current. Forty Adam updates test whether actual
supervised residual loss decreases from a zero-residual initialization.

This is a one-pair training diagnostic, not MD, generalization or a speed test.
Do not benchmark SCF acceleration on this fitted pair. First predict an unseen
future frame, converge SCF, record metrics, and only then update online weights.
MD integration, velocities and force accuracy require a subsequent stage.

Run rotation.sbatch first and inspect rotation.json. After rotation passes,
run train_pair.sbatch. Job-specific outputs are under
/scratch/wz2999/experiments/hres_rotation_training/.

Rotation job 18665346 passed all three rotations after the adaptations above
and increasing the spherical quadrature resolution to 32. Largest residual
covariance error: 6.41e-10 Hartree; largest relative max error: 4.21e-7. This is
finite numerical accuracy, not an assertion of exact covariance. Intermediate
failed jobs are retained in scratch for diagnosis. The independent AO-value and
overlap checks had errors below 2e-14. Optional --checkpoint verifies a trained
model using the same architecture and test rotations.

Training job 18665352 passed. The new SCF solution converged in 10 logged
cycles (21.72 seconds); rebuilt-Fock commutator max was 2.15e-8. This used only
the previous Hamiltonian as initialization, not a learned prediction.
Forty Adam updates reduced same-pair RMSE from 1.22270e-5 to 4.58971e-6 Hartree
(about 62.5%); normalized MSE fell from 1 to 0.140907. All gradients tested were
finite. Training loop time was 17.39 seconds. The single-pair reduction must not
be interpreted as accuracy on unseen MD frames. best.pt, pair.npz,
best_prediction.npz and training.json are in this job's scratch directory.

Trained-checkpoint rotation job 18665373 passed all three rotations. Maximum
covariance error was 2.93e-9 Hartree (relative max error 4.26e-6). Thus both
before-training and after-training models passed this finite rotation test.
Next: evaluate an unseen geometry using a frozen pre-update model, compare SCF
initial guesses on the same geometry/settings, then incorporate that label.
