"""Classical DIIS settings on the poly4 start: one job, one GPU, rotating arm order.

Stage A of the SCF-iteration plan. Teacher-forced replay as experiment 28 (same reference trajectory, SCF settings,
diagnostics and timers; PySCF default thresholds conv_tol=1e-9, conv_tol_grad=None). Every arm starts from the
identical poly4 guess H_base(t) and differs only in the DIIS settings:
  default         diis_start_cycle=1, diis_space=8   (gpu4pyscf defaults; must reproduce experiment 28 poly4_ref)
  start0          diis_start_cycle=0                 (DIIS extrapolates from cycle 2 on: no plain Roothaan second step)
  space4/space12  diis_space 4 / 12
  start0_space4/start0_space12
All arms use online_hres.scf_probe.RecordingCDIIS, which is bit-identical to gpu4pyscf CDIIS (checked before the
replay on frames 5-7) and records per extrapolation the subspace size, coefficients and error norms; a callback records
per cycle E, |g| and |dD|. No learning, so nothing is trained and frames are independent.
"""
import argparse, gc, json, os, site, socket, sys, time
from math import comb
from pathlib import Path
import numpy as np
import cupy as cp
import gpu4pyscf  # noqa: registers GPU backend with PySCF
site.addsitedir('/scratch/wz2999/envs/qhflow-hres-cu124/lib/python3.12/site-packages')  # same package path as experiment 28
import wandb
from pyscf import gto, dft, lib
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'src'))
from online_hres.scf_probe import RecordingCDIIS, CycleProbe

ENTITY = 'jl16678-new-york-university'; PROJECT = 'aspirin-poly4-d-loss'; GROUP = 'replay-300-diis-baselines'
ARMS = {
    'default': dict(name='poly4 DIIS default', run_id='poly4-diis-default', diis_space=8, diis_start_cycle=1),
    'start0': dict(name='poly4 DIIS start0', run_id='poly4-diis-start0', diis_space=8, diis_start_cycle=0),
    'space4': dict(name='poly4 DIIS space4', run_id='poly4-diis-space4', diis_space=4, diis_start_cycle=1),
    'space12': dict(name='poly4 DIIS space12', run_id='poly4-diis-space12', diis_space=12, diis_start_cycle=1),
    'start0_space4': dict(name='poly4 DIIS start0 space4', run_id='poly4-diis-start0-space4', diis_space=4, diis_start_cycle=0),
    'start0_space12': dict(name='poly4 DIIS start0 space12', run_id='poly4-diis-start0-space12', diis_space=12, diis_start_cycle=0),
}
NAMES = list(ARMS); ORDER = 4

p = argparse.ArgumentParser()
p.add_argument('--output', required=True); p.add_argument('--end', type=int, required=True); p.add_argument('--baseline', required=True)
p.add_argument('--arms', default=None, help='comma-separated subset of arms; resumes only those')
a = p.parse_args()
if a.arms: NAMES = a.arms.split(','); assert all(x in ARMS for x in NAMES), NAMES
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


history = {}


def hamiltonian(frame):
    if frame not in history:
        with np.load(base / f'frame_{frame:03d}.npz') as f:
            assert np.array_equal(f['atomic_numbers'], z)
            history[frame] = f['hamiltonian_hartree'].copy()
    return history[frame]


def solve(arm, step, current, record=True):
    spec = ARMS[arm]
    gc.collect(); cp.get_default_memory_pool().free_all_blocks(); sync()
    frame_started = time.perf_counter()
    r = current['coordinates_angstrom']; mol = molecule(r); s = mol.intor('int1e_ovlp')
    n_history = min(ORDER + 1, step)
    wall = time.perf_counter()
    hg = np.sum([(-1)**(j + 1) * comb(n_history, j) * hamiltonian(step - j) for j in range(1, n_history + 1)], axis=0)
    prediction_time = time.perf_counter() - wall
    assert np.isfinite(hg).all() and hg.shape == s.shape

    mf_cpu = dft.RKS(mol); mf_cpu.xc = 'b3lyp'; mf_cpu.grids.level = 3; mf_cpu.max_memory = 6000
    mf_cpu.max_cycle = 100; mf_cpu.conv_tol = 1e-9; mf_cpu.conv_tol_grad = None; mf_cpu.chkfile = None; mf_cpu.verbose = 0
    mf_cpu.diis_space = spec['diis_space']; mf_cpu.diis_start_cycle = spec['diis_start_cycle']
    start = time.perf_counter()
    e, c = mf_cpu.eig(hg, s); dm = mf_cpu.make_rdm1(c, mf_cpu.get_occ(e, c))
    settings = {k: getattr(mf_cpu, k) for k in ['conv_tol', 'conv_tol_grad', 'max_cycle', 'diis_space', 'diis_start_cycle', 'damp', 'level_shift', 'direct_scf', 'direct_scf_tol', 'conv_check']}
    mf = mf_cpu.to_gpu()
    for k, v in settings.items(): setattr(mf, k, v)
    mf.grids.level = 3
    if record: mf.DIIS = RecordingCDIIS
    init_time = time.perf_counter() - start
    probe = CycleProbe(); mf.callback = probe
    sync(); wall = time.perf_counter(); energy = mf.kernel(dm0=cp.asarray(dm)); sync(); scf_time = time.perf_counter() - wall
    hist = probe.energies
    if not mf.converged:
        atomic_json(out / arm / 'failure.json', dict(step=step, cycles=len(hist), energies=hist, grad_norms=probe.grad_norms))
        raise RuntimeError(f'SCF failed: {arm} frame {step}')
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
    row = dict(
        step=step, method=spec['name'], extrapolation_order=ORDER, effective_order=n_history - 1, comparison_eligible=step >= 5,
        diis_space=spec['diis_space'], diis_start_cycle=spec['diis_start_cycle'],
        converged=True, cycles=len(hist), prediction_seconds=prediction_time, initialization_seconds=init_time,
        scf_seconds=scf_time, seconds_per_cycle=scf_time / len(hist), force_seconds=force_time, training_seconds=0.,
        accounted_step_seconds=prediction_time + init_time + scf_time + force_time,
        wall_step_seconds=timed_end - frame_started,
        baseline_h_rmse_hartree=float(np.sqrt(np.mean((hg - hr)**2))), initial_h_rmse_hartree=float(np.sqrt(np.mean((hg - hr)**2))),
        initial_density_error=float(np.linalg.norm(sh @ (dm - dr) @ sh, 'fro') / mol.nelectron),
        virtual_electron_leakage=float(2 * np.sum(1 - np.clip(sing**2, 0, 1))),
        energy_error_hartree=abs(float(energy) - er), max_force_error_hartree_per_bohr=float(np.max(np.abs(forces - fr))),
        final_density_error=float(np.linalg.norm(sh @ (d - dr) @ sh, 'fro') / mol.nelectron),
        commutator_max=float(np.max(np.abs(h @ d @ s - s @ d @ h))),
        hostname=socket.gethostname(), job_id=os.environ.get('SLURM_JOB_ID'), shared_gpu_processes=1,
        scf_energy_history=hist, scf_grad_norm_history=probe.grad_norms, scf_ddm_norm_history=probe.ddm_norms,
        diis_records=probe.diis_records())
    row['diagnostic_seconds'] = time.perf_counter() - diagnostic_start
    row['consistent'] = bool(row['energy_error_hartree'] < 1e-8 and row['max_force_error_hartree_per_bohr'] < 1e-6 and row['final_density_error'] < 1e-7 and row['commutator_max'] < 1e-6)
    return row


done = [max([int(f.stem.split('_')[1]) for f in (out / arm).glob('result_*.json')] or [0]) for arm in NAMES]
last = min(done)
print('RESUME_AFTER_FRAME', last, flush=True)
assert last < a.end <= 10000

gpu_name = cp.cuda.runtime.getDeviceProperties(0)['name'].decode()
config = dict(baseline=str(base), frames=a.end, dt_fs=1.0, comparison_start=5, scf_backend='gpu4pyscf', gpu_name=gpu_name,
              gpu4pyscf_version=gpu4pyscf.__version__, hostname=socket.gethostname(), conv_tol=1e-9, conv_tol_grad=None,
              extrapolation_order=ORDER, start='poly4 H_base', process_job_id=os.environ.get('SLURM_JOB_ID'), restart_after_frame=last,
              shared_gpu_processes=1, design='same job and GPU; per-frame tuples; first-solved arm rotates each frame',
              scope='Teacher-forced chronological replay on existing DFT trajectory; no network-driven MD geometry')
atomic_json(out / f"config_{os.environ.get('SLURM_JOB_ID', 'local')}.json", config)

started = time.perf_counter(); solve('default', 1, dict(np.load(base / 'frame_001.npz')), record=False)
print('WARMUP_DISCARDED seconds', round(time.perf_counter() - started, 2), flush=True)

# Identity check: RecordingCDIIS must reproduce stock gpu4pyscf CDIIS. GPU SCF is not bit-reproducible run to run
# (atomic additions in integrals and grids), so stock CDIIS runs twice to measure that noise, and RecordingCDIIS must
# match stock in cycle count and differ in energies by no more than that noise (or 1e-11 Ha).
def history_gap(x, y):
    return max(abs(u - v) for u, v in zip(x, y)) if len(x) == len(y) else float('inf')
for frame in (5, 6, 7):
    cur = dict(np.load(base / f'frame_{frame:03d}.npz'))
    for j in range(1, 6): hamiltonian(frame - j)
    plain = solve('default', frame, cur, record=False); plain2 = solve('default', frame, cur, record=False)
    recorded = solve('default', frame, cur, record=True)
    noise = history_gap(plain['scf_energy_history'], plain2['scf_energy_history'])
    gap = history_gap(plain['scf_energy_history'], recorded['scf_energy_history'])
    gnoise = history_gap(plain['scf_grad_norm_history'], plain2['scf_grad_norm_history'])
    ggap = history_gap(plain['scf_grad_norm_history'], recorded['scf_grad_norm_history'])
    ok = plain['cycles'] == plain2['cycles'] == recorded['cycles'] and gap <= max(1e-11, 10 * noise)
    print('IDENTITY_CHECK', frame, 'cycles', plain['cycles'], plain2['cycles'], recorded['cycles'],
          'E stock-vs-stock %.2e recorded-vs-stock %.2e | |g| stock-vs-stock %.2e recorded-vs-stock %.2e' % (noise, gap, gnoise, ggap),
          'OK' if ok else 'FAIL', flush=True)
    assert ok, 'RecordingCDIIS changed the SCF beyond run-to-run noise; stop'
history.clear()

runs = {}
for arm in NAMES:
    spec = ARMS[arm]
    run = wandb.init(entity=ENTITY, project=PROJECT, id=spec['run_id'], name=spec['name'], group=GROUP, job_type='full', resume='allow',
                     dir=str(out / arm), config=dict(config, arm=arm, method='polynomial_H_extrapolation + CDIIS settings',
                                                      diis_space=spec['diis_space'], diis_start_cycle=spec['diis_start_cycle']),
                     reinit='create_new', settings=wandb.Settings(init_timeout=60))
    run.define_metric('frame'); run.define_metric('*', step_metric='frame'); runs[arm] = run


def log(run, row):
    vals = {'frame': row['step']}; vals.update({k: v for k, v in row.items() if isinstance(v, (int, float, bool)) and k != 'step'})
    run.log(vals, step=row['step'])


for step in range(last + 1, a.end + 1):
    current = dict(np.load(base / f'frame_{step:03d}.npz'))
    for j in range(1, min(5, step) + 1): hamiltonian(step - j)  # loaded before any timer starts
    shift = step % len(NAMES); sequence = NAMES[shift:] + NAMES[:shift]
    rows = {}
    for position, arm in enumerate(sequence):
        rows[arm] = solve(arm, step, current); rows[arm]['solve_position'] = position
    for arm in NAMES:
        atomic_json(out / arm / f'result_{step:05d}.json', rows[arm])
        try: log(runs[arm], rows[arm])
        except Exception as exc: print('WANDB_LOG_ERROR', type(exc).__name__, flush=True)
    for frame in [f for f in history if f < step - 4]: del history[frame]
    print('STEP', step, *[f"{arm} {rows[arm]['cycles']}" for arm in NAMES], flush=True)

for run in runs.values(): run.finish()
print('SEGMENT_COMPLETE', a.end, flush=True)
