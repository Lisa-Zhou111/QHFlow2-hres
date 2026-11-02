# Aspirin 1 fs × 10,000 steps, H200 online replay

- Account: `torch_pr_637_tandon_advanced`; partition: `h200_tandon`; one H200, 16 CPU cores, 64 GB per segment.
- NN prediction and training: CUDA float64. PySCF 2.8 remains CPU, three threads per worker. Original CPU environment is unchanged; CUDA environment is `/scratch/wz2999/envs/qhflow-hres-cu124`.
- Aspirin C9H8O4, neutral closed-shell, spherical 6-31G*, B3LYP, grid level 3, no density fitting. Baseline SCF tolerances 1e-11 / 1e-8; comparison tolerances 1e-10 / 1e-7.
- Restart from the original frame 0 and its exact stored velocities (initial internal temperature 300 K, seed 20260927). Velocity Verlet, NVE, no thermostat or bond constraints, dt=1 fs, 10,000 transitions / 10 ps / 10,001 geometries.
- A pure-DFT producer publishes each converged MD frame atomically. Four independent consumers compare online NN, frozen NN, previous D, and previous H on these identical geometries. Inputs use previous baseline H and current geometry only. Current labels are accessed for evaluation after prediction and SCF. The online target is its own newly converged H minus previous H.
- Online and frozen start from experiment 05 `best.pt`, not the model trained through the old 50-frame trajectory. Five Adam updates per frame, lr=0.001, current-frame normalized residual MSE, gradient clip 10, no replay buffer; architecture unchanged.
- This is streaming chronological teacher-forced replay, not a network-driven independent MD trajectory. The model does not select the next geometry.
- Baseline frames store positions, velocities, H/D/S, forces and step metrics. Online atomic checkpoints store weights, Adam, CPU/CUDA RNG and the committed result; every 1,000 steps gets an archival checkpoint. CPU and frozen result JSONs are committed per frame. On resume, completed frames are skipped.
- All five workers run concurrently on one allocated node, with failure propagation. Nonconverged SCF, nonfinite tensors or electronically inconsistent solutions stop the segment and prevent dependent segments from starting. Checkpoint data remain usable for manual resubmission. Slurm timeouts are not silently retried.
- GPU validation is a required preceding job: actual H200, CPU/GPU prediction agreement <1e-7 Ha, forward/backward/Adam, save/reload and a second optimizer update.
- First segment ends at step 10; later segments end at 1,000, 2,000, ..., 10,000. All are submitted with `afterok` dependencies, 36-hour limit per long segment. The first segment uses the same scientific settings and is part of the trajectory.
- `summarize.py` writes cumulative `summary.json`, `results.md`, `per_frame_metrics.csv` after each segment; the final segment also exports `trajectory.xyz`. Energy drift and temperature are reported, not hidden. A 10 ps half-timestep validation is outside this launch.
- Timings reflect concurrent shared-node work, not isolated end-to-end MD speedups. Accounted per-frame time includes prediction, guess construction, SCF, force and online training. Full segment time additionally includes all workers, startup, waiting and I/O.

Output: `/scratch/wz2999/experiments/hres_md10ps_h200`.
