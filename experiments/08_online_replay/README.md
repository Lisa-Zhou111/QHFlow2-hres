# Chronological online-training replay pilot

Same aspirin B3LYP / spherical 6-31G* 12-frame, 3 fs trajectory as experiment 07.
Four independent arms: online model, frozen model, previous converged density,
and previous converged Hamiltonian converted with current overlap. Online and
frozen start from the exact same experiment 05 one-pair-trained checkpoint.

For every frame, only current coordinates and previous-frame electronic data
enter prediction. Predictions are saved BEFORE current SCF or reference access.
Run SCF at 1e-10/1e-7, compute forces, verify against the tighter baseline, then
(and only then) allow online training on that arm's just-converged H-H_previous.
Reference-trajectory electronic labels are used only for evaluation, never for
optimization. The previous state is teacher-forced from the DFT baseline in all
arms. This isolates learning from trajectory divergence; it is not autonomous MD.

Online settings are fixed before evaluation: fresh Adam optimizer, lr=1e-3,
five updates per frame, clip gradient norm at 10, normalized current-frame
residual MSE, no replay buffer, no future samples, float64 CPU. Report PRE-update
prediction errors, not the post-training fit. The frozen first-frame prediction
must match online first-frame prediction. Non-convergence, non-finite gradients
or inconsistent electronic solutions stop training rather than producing labels.

Four tasks run on separately allocated four-core CPU slots. Hostnames and thread
counts are recorded. Their wall times are preliminary, not a controlled same-node
speed benchmark. Inference wall/process CPU time, initialization, SCF, force and
training times are separate. Accounted step time sums these components but
excludes startup, warmup, Fock reconstruction, verification and checkpoint I/O.
Never call this complete MD wall time. Full state and optimizer checkpoints are
written after each update stage; each arm records progress independently.

Jobs: array 18722883 (0 online, 1 frozen, 2 previous density, 3 previous H).
Output root: /scratch/wz2999/experiments/hres_online_replay/18722883.
Summary job 18723003 follows after all tasks finish and emits summary.json and
results.md under /scratch/wz2999/experiments/hres_online_replay/18723003.
If any arm is incomplete it emits incomplete.json and fails, not a success table.

A 12-frame replay can establish plumbing and preliminary predictive changes;
it cannot establish general MD acceleration or select optimal hyperparameters.

## Completed result

All four arms and summary completed successfully. All 48 SCF/force comparisons
passed the declared reference tolerances. Online total SCF cycles were 179,
frozen 179, previous H 179, previous density 172. Online H RMSE averaged
4.390964e-4 Hartree versus frozen 5.794751e-4, an approximately 24.2% reduction;
overlap-weighted initial density error instead increased from 1.499614e-3 to
2.040866e-3. Last four frames averaged 14.75 versus frozen 15.5 cycles, but early
extra cycles erased that advantage in the full 12-frame total. Online spent
24.864 seconds training across 12 frames. Different compute hosts prevent a
controlled wall-time speedup claim. This pilot demonstrates sequential learning
and late-frame improvement, not net MD acceleration.
