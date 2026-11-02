# Two new baselines and Online NN diagnosis

Read-only source trajectory: `/scratch/wz2999/experiments/hres_md10ps_h200`.
New results: `/scratch/wz2999/experiments/hres_diagnostics`.
CPU only; original trajectory, checkpoints and four production arms are not modified.

## Baselines

- SAD: explicit `RKS.get_init_guess(key='atom')`, occupancy-averaged atomic HF densities. This is PySCF's atomic-density option, not MINAO or SAP.
- Linear H: `2*H[t-1]-H[t-2]` in consistently labelled native spherical AOs. Checks element/atom ordering, AO labels/offsets, contracted basis definitions, spherical/cartesian flag, charge/spin and reconstruction of saved overlaps. Current overlap is used to solve `H C = S C e` and form `D=2*Cocc*Cocc.T`. Frame 1 falls back to previous H and is excluded from extrapolation comparisons.
- Identical AO labels identify moving atom-centred functions, not identical spatial basis functions at different geometries. This is labelled-AO matrix extrapolation; no undisclosed AO transport, molecular rotation or reordering is applied.
- Same B3LYP / spherical 6-31G*, grids level 3, no density fitting, neutral closed-shell aspirin, energy tolerance 1e-10, gradient tolerance 1e-7, max 100 cycles. New baselines save nonconverged attempts and continue rather than dropping them from convergence-rate denominators.
- Final energies, densities and commutators checked against tighter saved DFT reference. Forces checked at frames 2 and 1500 only to avoid duplicating expensive gradients on every comparison frame. Existing methods retain their historical full force checks. Timing of new jobs must not be compared directly with historical shared-node timings.

## Diagnostics

Use actual saved pre-update NN predictions; do not use a later model to recreate historical predictions. Existing SCF counts and convergence results are reused, not rerun.

- AO H RMSE, orthogonalized H RMSE, occupied/virtual-block error, and gap-weighted occupied-to-virtual error in reference MO basis.
- Density error `norm(S^0.5*(D0-Dref)*S^0.5)_F / Ne`, electron count, symmetry, orthogonal occupation range, and restricted idempotency `norm(P^2-2P)_F / Ne`.
- Physical initial residual `R=F[D0]*D0*S-S*D0*F[D0]`, both raw Frobenius norm and `norm(S^-0.5*R*S^-0.5)_F/Ne`. F[D0] is newly built with the DFT functional, with no DIIS or damping. Using Hguess in this commutator would be a misleading near-zero diagnostic; that value is recorded separately as a negative control.
- Density-derived methods (SAD, previous D) have no predicted H; their H RMSE is null. The separately labelled initial F[D0] RMSE is available for every method.
- Converged-H to saved-D round trip, independent scipy versus production PySCF H-to-D conversion, generalized eigenproblem residual, orbital S-orthogonality and overlap conditioning.
- Same matched frames for six-method comparisons; per-method Pearson and Spearman correlations against SCF cycles, plus 500-frame trends. Correlations are descriptive, not causal evidence or independent-sample significance tests. Failed SCFs are counted and excluded only from explicitly labelled successful-SCF correlations.
- Read-only checkpoint audit at frame 1000: compare pre-update saved guess versus post-update model on the training frame; reproduce saved next-frame prediction from the archived checkpoint; inspect optimizer rate, actual recorded losses, dropout/batchnorm and gradient flow in eval mode. This is not a retraining experiment and changes no production parameters. Baseline reference H is used only for an offline gradient test.

## Execution

`run.py --mode pilot` validates frames 2,500,1500 and the frame-1 fallback.
`run.py --mode baseline --method sad --start 1 --end N` (or linear_hamiltonian) backfills saved frames.
`run.py --mode diagnostics --start 1 --end N` computes diagnostics for all four historical methods.
`array_worker.py` partitions work into <=100-frame tasks for all three groups; up to four tasks run concurrently.
`summarize.py` writes `results.md`, `diagnostic_summary.json`, and `per_frame_diagnostics.csv`.
`jobs.json` records submitted ranges, dependencies and continuation stages. Each result is committed atomically; resume skips committed frames. No current/future converged data are used to construct new guesses.
