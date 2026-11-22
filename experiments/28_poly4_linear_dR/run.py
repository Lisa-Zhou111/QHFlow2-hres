"""poly4 vs poly4 + online linear correction from the geometry extrapolation error: one job, one GPU, rotating arm order.

Teacher-forced replay as experiment 22 (same reference trajectory, SCF settings, diagnostics and timers), PySCF default
thresholds. Arms:
- poly4: H_guess = H_base(t), the poly4 extrapolation of past reference Hamiltonians.
- linear_dR (lambda 1) and linear_dR_forget (lambda 0.998): H_guess = H_base(t) + dH, with the upper triangle of dH = x(t) @ W,
  x(t) = [dR(t) / 1e-3 Angstrom, 1], dR(t) = R(t) - R_base(t), and R_base(t) the same poly4 combination of past geometries.
  W is a ridge least-squares fit on this arm's own past frames: label y(t) = upper triangle of (H_own(t) - H_base(t)),
  where H_own is the Fock matrix of this arm's converged density. After each frame (test-then-train):
  A = lambda*A + x x^T, B = lambda*B + x y^T, W = (A + alpha I)^-1 B. Frames before the first update use W = 0 (plain poly4).
Timing: prediction (extrapolation + x @ W) and the least-squares update are timed (update = training_seconds). Building
H_own is not: in production the last SCF iteration already has it, and here it comes from the post-SCF diagnostics.
A frame is committed only when every arm has finished it; labels (x, y) are saved per frame so a resume rebuilds A and B.
"""
import argparse, gc, json, os, site, socket, time
from math import comb
from pathlib import Path
import numpy as np
import cupy as cp
import gpu4pyscf  # noqa: registers GPU backend with PySCF
site.addsitedir('/scratch/wz2999/envs/qhflow-hres-cu124/lib/python3.12/site-packages')  # same package path as experiment 22
import wandb
from pyscf import gto, dft, lib

ENTITY = 'jl16678-new-york-university'; PROJECT = 'aspirin-poly4-d-loss'; GROUP = 'replay-300-linear-dR'
ARMS = {
    'poly4_ref': dict(name='poly4 (linear-dR job)', run_id='poly4-linear-dr-job', linear=False),
    'linear_dR': dict(name='poly4 + linear dR', run_id='poly4-linear-dr', linear=True, forget=1.0),
    'linear_dR_forget': dict(name='poly4 + linear dR forget0.998', run_id='poly4-linear-dr-forget0998', linear=True, forget=0.998),
}
NAMES = list(ARMS); ORDER = 4; ALPHA = 10.0; DR_SCALE = 1e-3
# Frames 1-4 extrapolate at lower order, so their dR and H errors are far larger; the linear map is fitted on and applied to
# full-order frames only (frame 5 on), and frame 5 itself is plain poly4 (nothing learned yet).

p = argparse.ArgumentParser()
p.add_argument('--output', required=True); p.add_argument('--end', type=int, required=True); p.add_argument('--baseline', required=True)
p.add_argument('--arms', default=None, help='comma-separated subset of arms; resumes only those')
a = p.parse_args()
if a.arms: NAMES = [x for x in a.arms.split(',')]; assert all(x in ARMS for x in NAMES), NAMES
out = Path(a.output); base = Path(a.baseline)
for arm in NAMES: (out / arm).mkdir(parents=True, exist_ok=True)
lib.num_threads(3)
initial = np.load(base / 'frame_000.npz'); z = initial['atomic_numbers']


def molecule(r):
    return gto.M(atom=list(zip(z.tolist(), r)), basis='6-31g*', unit='Angstrom', cart=False, charge=0, spin=0, verbose=0)


def sync():
    cp.cuda.Stream.null.synchronize()


def atomic_json(path, obj):
    tmp = path.with_suffix('.tmp'); tmp.write_text(json.dumps(obj)); tmp.replace(path)


history, geometry = {}, {}


def hamiltonian(frame):
    if frame not in history:
        with np.load(base / f'frame_{frame:03d}.npz') as f:
            assert np.array_equal(f['atomic_numbers'], z)
            history[frame] = f['hamiltonian_hartree'].copy()
    return history[frame]


def coordinates(frame):
    if frame not in geometry:
        with np.load(base / f'frame_{frame:03d}.npz') as f:
            geometry[frame] = f['coordinates_angstrom'].copy()
    return geometry[frame]


nao = molecule(initial['coordinates_angstrom']).nao; iu = np.triu_indices(nao); nfeat = 3 * len(z) + 1
state = {arm: dict(A=np.zeros((nfeat, nfeat)), B=np.zeros((nfeat, len(iu[0]))), W=None, updates=0) for arm in NAMES if ARMS[arm]['linear']}


def update(arm, x, y):
    s = state[arm]; lam = ARMS[arm]['forget']
    s['A'] = lam * s['A'] + np.outer(x, x); s['B'] = lam * s['B'] + np.outer(x, y)
    s['W'] = np.linalg.solve(s['A'] + ALPHA * np.eye(nfeat), s['B']); s['updates'] += 1


def to_matrix(v):
    m = np.zeros((nao, nao)); m[iu] = v; return m + np.triu(m, 1).T


def solve(arm, step, current, train=True):
    spec = ARMS[arm]
    gc.collect(); cp.get_default_memory_pool().free_all_blocks(); sync()
    frame_started = time.perf_counter()
    r = current['coordinates_angstrom']; mol = molecule(r); s = mol.intor('int1e_ovlp')
    n_history = min(ORDER + 1, step)
    wall = time.perf_counter()
    coeff = [(-1)**(j + 1) * comb(n_history, j) for j in range(1, n_history + 1)]
    hbase = np.sum([c * hamiltonian(step - j) for j, c in enumerate(coeff, start=1)], axis=0)
    rbase = np.sum([c * coordinates(step - j) for j, c in enumerate(coeff, start=1)], axis=0)
    x = np.append((r - rbase).ravel() / DR_SCALE, 1.0)
    delta = None
    full_order = n_history == ORDER + 1
    if spec['linear'] and full_order and state[arm]['W'] is not None:
        delta = to_matrix(x @ state[arm]['W'])
    hg = hbase + delta if delta is not None else hbase
    prediction_time = time.perf_counter() - wall
    assert np.isfinite(hg).all() and hg.shape == s.shape

    mf_cpu = dft.RKS(mol); mf_cpu.xc = 'b3lyp'; mf_cpu.grids.level = 3; mf_cpu.max_memory = 6000
    mf_cpu.max_cycle = 100; mf_cpu.conv_tol = 1e-9; mf_cpu.conv_tol_grad = None; mf_cpu.chkfile = None; mf_cpu.verbose = 0
    start = time.perf_counter()
    e, c = mf_cpu.eig(hg, s); dm = mf_cpu.make_rdm1(c, mf_cpu.get_occ(e, c))
    settings = {k: getattr(mf_cpu, k) for k in ['conv_tol', 'conv_tol_grad', 'max_cycle', 'diis_space', 'diis_start_cycle', 'damp', 'level_shift', 'direct_scf', 'direct_scf_tol', 'conv_check']}
    mf = mf_cpu.to_gpu()
    for k, v in settings.items(): setattr(mf, k, v)
    mf.grids.level = 3
    init_time = time.perf_counter() - start
    hist = []; mf.callback = lambda env: hist.append(float(env['e_tot']))
    sync(); wall = time.perf_counter(); energy = mf.kernel(dm0=cp.asarray(dm)); sync(); scf_time = time.perf_counter() - wall
    if not mf.converged:
        atomic_json(out / arm / 'failure.json', dict(step=step, cycles=len(hist)))
        raise RuntimeError(f'SCF failed: {arm} frame {step}; do not train on invalid labels')
    wall = time.perf_counter(); forces = -cp.asnumpy(mf.nuc_grad_method().kernel()); sync(); force_time = time.perf_counter() - wall
    timed_end = time.perf_counter()

    diagnostic_start = time.perf_counter()
    d_gpu = mf.make_rdm1(); h_gpu = mf.get_fock(dm=d_gpu); sync()
    d = cp.asnumpy(d_gpu); h = cp.asnumpy(h_gpu)
    hr = current['hamiltonian_hartree']; dr = current['density']; fr = current['forces_hartree_per_bohr']; er = float(current['energy_hartree'])
    ng = mol.nelectron // 2
    se, sv = np.linalg.eigh(s); sh = (sv * np.sqrt(se)) @ sv.T
    eref, cref = mf_cpu.eig(hr, s)
    overlap = cref[:, :ng].T @ s @ c[:, :ng]; sing = np.linalg.svd(overlap, compute_uv=False)
    mo = cref.T @ hg @ cref; oo = np.linalg.eigvalsh(mo[:ng, :ng]); vv = np.linalg.eigvalsh(mo[ng:, ng:]); order = np.argsort(np.r_[oo, vv])[:ng]
    diagnostic_seconds = time.perf_counter() - diagnostic_start

    training_time = 0.; training = {}
    if spec['linear'] and train and full_order:
        y = (h - hbase)[iu]
        wall = time.perf_counter(); update(arm, x, y); training_time = time.perf_counter() - wall
        pred_after = x @ state[arm]['W']
        training = dict(linear_updates=state[arm]['updates'], label_rms_hartree=float(np.sqrt(np.mean(y**2))),
                        fit_rms_after_hartree=float(np.sqrt(np.mean((y - pred_after)**2))))
        tmp = out / arm / 'label.tmp.npz'; np.savez(tmp, x=x, y=y); tmp.replace(out / arm / f'label_{step:05d}.npz')
    row = dict(
        step=step, method=spec['name'], extrapolation_order=ORDER, effective_order=n_history - 1, comparison_eligible=step >= 5,
        converged=True, cycles=len(hist), prediction_seconds=prediction_time, initialization_seconds=init_time,
        scf_seconds=scf_time, seconds_per_cycle=scf_time / len(hist), force_seconds=force_time, training_seconds=training_time,
        accounted_step_seconds=prediction_time + init_time + scf_time + force_time + training_time,
        wall_step_seconds=timed_end - frame_started + training_time, diagnostic_seconds=diagnostic_seconds,
        dR_rms_angstrom=float(np.sqrt(np.mean((r - rbase)**2))),
        baseline_h_rmse_hartree=float(np.sqrt(np.mean((hbase - hr)**2))),
        correction_rmse_hartree=float(np.sqrt(np.mean(delta**2))) if delta is not None else 0.,
        initial_h_rmse_hartree=float(np.sqrt(np.mean((hg - hr)**2))),
        initial_density_error=float(np.linalg.norm(sh @ (dm - dr) @ sh, 'fro') / mol.nelectron),
        virtual_electron_leakage=float(2 * np.sum(1 - np.clip(sing**2, 0, 1))),
        occupied_subspace_mismatch_count=int(np.sum(sing**2 < .5)), block_diagonal_wrong_occupied_count=int(np.sum(order >= ng)),
        predicted_gap_hartree=float(e[ng] - e[ng - 1]), reference_gap_hartree=float(eref[ng] - eref[ng - 1]),
        energy_error_hartree=abs(float(energy) - er), max_force_error_hartree_per_bohr=float(np.max(np.abs(forces - fr))),
        final_density_error=float(np.linalg.norm(sh @ (d - dr) @ sh, 'fro') / mol.nelectron),
        commutator_max=float(np.max(np.abs(h @ d @ s - s @ d @ h))),
        hostname=socket.gethostname(), job_id=os.environ.get('SLURM_JOB_ID'), shared_gpu_processes=1, scf_energy_history=hist, **training)
    row['consistent'] = bool(row['energy_error_hartree'] < 1e-8 and row['max_force_error_hartree_per_bohr'] < 1e-6 and row['final_density_error'] < 1e-7 and row['commutator_max'] < 1e-6)
    return row


# Resume: the last frame every arm finished; linear state is rebuilt from the saved labels in order.
done = [max([int(f.stem.split('_')[1]) for f in (out / arm).glob('result_*.json')] or [0]) for arm in NAMES]
last = min(done)
for arm in state:
    for frame in range(ORDER + 1, last + 1):
        with np.load(out / arm / f'label_{frame:05d}.npz') as f: update(arm, f['x'], f['y'])
print('RESUME_AFTER_FRAME', last, {arm: state[arm]['updates'] for arm in state}, flush=True)
assert last < a.end <= 10000

gpu_name = cp.cuda.runtime.getDeviceProperties(0)['name'].decode()
config = dict(baseline=str(base), frames=a.end, dt_fs=1.0, comparison_start=5, scf_backend='gpu4pyscf', gpu_name=gpu_name,
              hostname=socket.gethostname(), conv_tol=1e-9, conv_tol_grad=None, extrapolation_order=ORDER, ridge_alpha=ALPHA,
              dR_scale_angstrom=DR_SCALE, features='dR(t)=R(t)-R_base(t) per atom (63) + bias', label='upper triangle of H_own(t) - H_base(t)',
              process_job_id=os.environ.get('SLURM_JOB_ID'), restart_after_frame=last, shared_gpu_processes=1,
              design='same job and GPU; per-frame triples; first-solved arm rotates each frame',
              scope='Teacher-forced chronological replay on existing DFT trajectory; no network-driven MD geometry')
runs = {}
for arm in NAMES:
    spec = ARMS[arm]
    arm_config = dict(config, arm=arm, method='poly4 + online linear dR correction' if spec['linear'] else 'polynomial_H_extrapolation',
                      forgetting_factor=spec.get('forget'))
    run = wandb.init(entity=ENTITY, project=PROJECT, id=spec['run_id'], name=spec['name'], group=GROUP, job_type='full', resume='allow',
                     dir=str(out / arm), config=arm_config, reinit='create_new', settings=wandb.Settings(init_timeout=60))
    run.define_metric('frame'); run.define_metric('*', step_metric='frame'); runs[arm] = run


def log(run, row):
    vals = {'frame': row['step']}; vals.update({k: v for k, v in row.items() if isinstance(v, (int, float, bool)) and k != 'step'})
    run.log(vals, step=row['step'])


started = time.perf_counter(); solve('poly4_ref', 1, dict(np.load(base / 'frame_001.npz')), train=False)
print('WARMUP_DISCARDED seconds', round(time.perf_counter() - started, 2), flush=True)

for step in range(last + 1, a.end + 1):
    current = dict(np.load(base / f'frame_{step:03d}.npz'))
    for j in range(1, min(5, step) + 1): hamiltonian(step - j); coordinates(step - j)  # loaded before any timer starts
    shift = step % len(NAMES); sequence = NAMES[shift:] + NAMES[:shift]
    rows = {}
    for position, arm in enumerate(sequence):
        rows[arm] = solve(arm, step, current); rows[arm]['solve_position'] = position
    for arm in NAMES:
        atomic_json(out / arm / f'result_{step:05d}.json', rows[arm])
        try: log(runs[arm], rows[arm])
        except Exception as exc: print('WANDB_LOG_ERROR', type(exc).__name__, flush=True)
    for frame in [f for f in history if f < step - 4]: del history[frame]
    for frame in [f for f in geometry if f < step - 4]: del geometry[frame]
    print('STEP', step, *[f"{arm} cycles {rows[arm]['cycles']} scf {rows[arm]['scf_seconds']:.2f} train {rows[arm]['training_seconds']:.3f}" for arm in NAMES], flush=True)

for run in runs.values(): run.finish()
print('SEGMENT_COMPLETE', a.end, flush=True)
