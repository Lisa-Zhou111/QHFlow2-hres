# Continue to 50 frames

Extension of experiment 08, not a restart: frame 0 plus 50 MD steps at 0.25 fs
(12.5 fs total). Preserve prior frames 0-12 and all four arms' result records
1-12. Extend the same pure-DFT NVE trajectory from saved frame 12 coordinates,
velocities, density and cached converged forces using ASE VelocityVerlet.
The restart checks coordinates, velocities and cached forces before propagation.
No new initial velocities or thermostat are introduced.

Online learning resumes checkpoint_012.pt with model AND Adam state. Same
lr=1e-3, 5 updates/frame, current-frame residual MSE, test-then-train ordering.
Old checkpoints did not save RNG state: this is a weight/optimizer continuation,
not a bitwise continuation. Record resume seed 2038; new checkpoints include RNG.
Frozen model and previous-D/H controls keep their original definitions. Newly
computed frames are 13-50; combined summaries retain the old 12-frame records.
MD geometries remain DFT baseline geometries, not independent network-led paths.

Jobs:
- baseline extension 18724677
- four-arm continuation 18724685, after baseline success
- summary 18724696, after arms finish; incomplete arms produce an error report
Output root: /scratch/wz2999/experiments/hres_extend50

Final outputs include per-frame H RMSE, D error and SCF cycles together,
frame blocks 1-12 / 13-25 / 26-38 / 39-50, and separate new-segment totals.
Compute hosts/times differ across runs; combined wall timings are preliminary.
The half-timestep validation from experiment 07 covers only the original 3 fs;
it has not been extended to 12.5 fs. This remains a short trend experiment.
