"""Restarted and adaptive-depth CDIIS (Chupin, Dupuy, Legendre, Sere) on the poly4 start: one job, one GPU.

Stage A addition. Teacher-forced replay as experiment 31 (same reference trajectory, SCF settings, diagnostics,
timers and rotating arm order; PySCF default thresholds conv_tol=1e-9, conv_tol_grad=None, max_cycle 100). Every arm
starts from the identical poly4 guess H_base(t). Arm kinds (online_hres.adaptive_cdiis):
  stock  gpu4pyscf CDIIS, diis_start_cycle=1, space 8 (the setting of all earlier experiments; paired control)
  A      paper depth rule inside gpu4pyscf's SCF kernel, extrapolating KS matrices (one KS build per cycle)
  P      the paper's own scheme, extrapolating densities (KS build of the mixed density, then of the new one)
Paper parameters: tau, delta in {1e-4 (the paper's recommended value), 1e-6}; residual F D S - S D F in the AO basis.
Recorded per frame: cycles, KS builds, E and |g| per cycle, depth m_k, restarts, coefficients, timings.
Before the replay, on frames 5-7: the controller in FD mode (8 stored, Corth-basis residual) must reproduce stock
gpu4pyscf CDIIS (same cycles, energy histories within 1e-9 Ha); this checks the QR least-squares and the plug-in.
"""
import argparse, gc, json, os, site, socket, sys, time
from math import comb
from pathlib import Path
import numpy as np
import cupy as cp
import gpu4pyscf  # noqa: registers GPU backend with PySCF
site.addsitedir('/scratch/wz2999/envs/qhflow-hres-cu124/lib/python3.12/site-packages')
import wandb
from pyscf import gto, dft, lib
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'src'))
from online_hres.scf_probe import CycleProbe
from online_hres.adaptive_cdiis import paper_diis, scf_version_p

ENTITY = 'jl16678-new-york-university'; PROJECT = 'aspirin-poly4-d-loss'; GROUP = 'replay-300-restart-adaptive-cdiis'
ARMS = {
    'default': dict(name='poly4 CDIIS default', kind='stock'),
    'R_A_1e-4': dict(name='poly4 R-CDIIS tau 1e-4 (Fock extrapolation)', kind='A', mode='R', param=1e-4),
    'R_A_1e-6': dict(name='poly4 R-CDIIS tau 1e-6 (Fock extrapolation)', kind='A', mode='R', param=1e-6),
    'AD_A_1e-4': dict(name='poly4 AD-CDIIS delta 1e-4 (Fock extrapolation)', kind='A', mode='AD', param=1e-4),
    'AD_A_1e-6': dict(name='poly4 AD-CDIIS delta 1e-6 (Fock extrapolation)', kind='A', mode='AD', param=1e-6),
    'FD_P_8': dict(name='poly4 FD-CDIIS m 8 (density extrapolation, paper)', kind='P', mode='FD', max_store=9),
    'R_P_1e-4': dict(name='poly4 R-CDIIS tau 1e-4 (density extrapolation, paper)', kind='P', mode='R', param=1e-4),
    'AD_P_1e-4': dict(name='poly4 AD-CDIIS delta 1e-4 (density extrapolation, paper)', kind='P', mode='AD', param=1e-4),
}
ORDER = 4

p = argparse.ArgumentParser()
p.add_argument('--output', required=True); p.add_argument('--end', type=int, required=True); p.add_argument('--baseline', required=True)
p.add_argument('--arms', required=True, help='comma-separated arms of this job (first must be default)')
p.add_argument('--tag', required=True, help='suffix of W&B run ids for this job')
a = p.parse_args()
NAMES = a.arms.split(','); assert NAMES[0] == 'default' and all(x in ARMS for x in NAMES), NAMES
for spec_name, spec in ARMS.items(): spec['run_id'] = f"poly4-cdiis-{spec_name.lower().replace('_', '-')}-{a.tag}"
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


def solve(spec, step, current):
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
    mf_cpu.diis_space = 8; mf_cpu.diis_start_cycle = 1
    start = time.perf_counter()
    e, c = mf_cpu.eig(hg, s); dm = mf_cpu.make_rdm1(c, mf_cpu.get_occ(e, c))
    settings = {k: getattr(mf_cpu, k) for k in ['conv_tol', 'conv_tol_grad', 'max_cycle', 'diis_space', 'diis_start_cycle', 'damp', 'level_shift', 'direct_scf', 'direct_scf_tol', 'conv_check']}
    mf = mf_cpu.to_gpu()
    for k, v in settings.items(): setattr(mf, k, v)
    mf.grids.level = 3
    if spec['kind'] == 'A':
        mf.DIIS = paper_diis(spec['mode'], spec.get('param'), spec.get('max_store', 8), spec.get('basis', 'ao'))
    init_time = time.perf_counter() - start
    probe = CycleProbe(); mf.callback = probe
    sync(); wall = time.perf_counter()
    if spec['kind'] == 'P':
        res = scf_version_p(mf, cp.asarray(dm), spec['mode'], spec.get('param'), spec.get('max_store', 8))
        energy = res['e_tot'] if 'e_tot' in res else mf.e_tot
        hist, grads, records, builds, converged = res['energies'], res['grad_norms'], res['records'], res['ks_builds'], res['converged']
    else:
        energy = mf.kernel(dm0=cp.asarray(dm)); converged = bool(mf.converged)
        hist, grads = probe.energies, probe.grad_norms
        records = list(getattr(probe.diis, 'records', []) or []) if spec['kind'] == 'A' else []
        builds = len(hist) + 1
    sync(); scf_time = time.perf_counter() - wall
    if not converged:
        atomic_json(out / spec['arm'] / f'failure_{step:05d}.json', dict(step=step, cycles=len(hist), energies=hist, grad_norms=grads, records=records))
        print('SCF_NOT_CONVERGED', spec['arm'], step, flush=True)
        return dict(step=step, method=spec['name'], comparison_eligible=step >= 5, converged=False, cycles=len(hist), ks_builds=builds,
                    scf_seconds=scf_time, scf_energy_history=hist, scf_grad_norm_history=grads, depth_records=records,
                    hostname=socket.gethostname(), job_id=os.environ.get('SLURM_JOB_ID'))
    wall = time.perf_counter(); forces = -cp.asnumpy(mf.nuc_grad_method().kernel()); sync(); force_time = time.perf_counter() - wall
    timed_end = time.perf_counter()

    diagnostic_start = time.perf_counter()
    d_gpu = mf.make_rdm1(); h_gpu = mf.get_fock(dm=d_gpu); sync()
    d = cp.asnumpy(d_gpu); h = cp.asnumpy(h_gpu)
    hr = current['hamiltonian_hartree']; dr = current['density']; fr = current['forces_hartree_per_bohr']; er = float(current['energy_hartree'])
    se, sv = np.linalg.eigh(s); sh = (sv * np.sqrt(se)) @ sv.T
    row = dict(
        step=step, method=spec['name'], kind=spec['kind'], mode=spec.get('mode'), param=spec.get('param'),
        extrapolation_order=ORDER, effective_order=n_history - 1, comparison_eligible=step >= 5,
        converged=True, cycles=len(hist), ks_builds=builds, prediction_seconds=prediction_time, initialization_seconds=init_time,
        scf_seconds=scf_time, seconds_per_cycle=scf_time / len(hist), force_seconds=force_time, training_seconds=0.,
        accounted_step_seconds=prediction_time + init_time + scf_time + force_time, wall_step_seconds=timed_end - frame_started,
        initial_h_rmse_hartree=float(np.sqrt(np.mean((hg - hr)**2))),
        initial_density_error=float(np.linalg.norm(sh @ (dm - dr) @ sh, 'fro') / mol.nelectron),
        energy_error_hartree=abs(float(mf.e_tot) - er), max_force_error_hartree_per_bohr=float(np.max(np.abs(forces - fr))),
        final_density_error=float(np.linalg.norm(sh @ (d - dr) @ sh, 'fro') / mol.nelectron),
        commutator_max=float(np.max(np.abs(h @ d @ s - s @ d @ h))),
        hostname=socket.gethostname(), job_id=os.environ.get('SLURM_JOB_ID'), shared_gpu_processes=1,
        scf_energy_history=hist, scf_grad_norm_history=grads, depth_records=records,
        mean_depth=float(np.mean([x['mk'] for x in records])) if records else None,
        restarts=int(sum(x['restart'] for x in records)) if records else 0)
    row['diagnostic_seconds'] = time.perf_counter() - diagnostic_start
    return row


done = [max([int(f.stem.split('_')[1]) for f in (out / arm).glob('result_*.json')] or [0]) for arm in NAMES]
last = min(done)
print('RESUME_AFTER_FRAME', last, flush=True)
assert last < a.end <= 10000

gpu_name = cp.cuda.runtime.getDeviceProperties(0)['name'].decode()
config = dict(baseline=str(base), frames=a.end, dt_fs=1.0, comparison_start=5, scf_backend='gpu4pyscf', gpu_name=gpu_name,
              gpu4pyscf_version=gpu4pyscf.__version__, hostname=socket.gethostname(), conv_tol=1e-9, conv_tol_grad=None, max_cycle=100,
              extrapolation_order=ORDER, start='poly4 H_base', process_job_id=os.environ.get('SLURM_JOB_ID'), restart_after_frame=last,
              shared_gpu_processes=1, design='same job and GPU; per-frame tuples; first-solved arm rotates each frame',
              paper='Chupin, Dupuy, Legendre, Sere, ESAIM M2AN 55 (2021) 2785; code plmlab.math.cnrs.fr/mchupin/restarted-and-adaptive-cdiis',
              scope='Teacher-forced chronological replay on existing DFT trajectory; no network-driven MD geometry')
atomic_json(out / f"config_{os.environ.get('SLURM_JOB_ID', 'local')}.json", config)

started = time.perf_counter(); solve(dict(ARMS['default'], arm='default'), 1, dict(np.load(base / 'frame_001.npz')))
print('WARMUP_DISCARDED seconds', round(time.perf_counter() - started, 2), flush=True)

# Validation: the controller in FD mode with 8 stored iterates and gpu4pyscf's Corth-basis residual is mathematically
# gpu4pyscf's CDIIS; it must give the same cycle counts and energy histories within 1e-9 Ha (QR vs bordered solve).
fd_check = dict(name='FD check', kind='A', mode='FD', max_store=8, basis='orth', arm='default')
for frame in (5, 6, 7):
    cur = dict(np.load(base / f'frame_{frame:03d}.npz'))
    for j in range(1, 6): hamiltonian(frame - j)
    stock = solve(dict(ARMS['default'], arm='default'), frame, cur); mine = solve(fd_check, frame, cur)
    gap = max(abs(u - v) for u, v in zip(stock['scf_energy_history'], mine['scf_energy_history'])) if stock['cycles'] == mine['cycles'] else float('inf')
    ok = stock['cycles'] == mine['cycles'] and gap < 1e-9
    print('FD_CHECK', frame, 'cycles', stock['cycles'], mine['cycles'], 'max E gap %.2e' % gap, 'OK' if ok else 'FAIL', flush=True)
    assert ok, 'FD controller does not reproduce gpu4pyscf CDIIS; stop'
history.clear()

runs = {}
for arm in NAMES:
    spec = ARMS[arm]
    run = wandb.init(entity=ENTITY, project=PROJECT, id=spec['run_id'], name=f"{spec['name']} [{a.tag}]", group=GROUP, job_type='full', resume='allow',
                     dir=str(out / arm), config=dict(config, arm=arm, kind=spec['kind'], mode=spec.get('mode'), param=spec.get('param'),
                                                      max_store=spec.get('max_store'), job_tag=a.tag),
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
        rows[arm] = solve(dict(ARMS[arm], arm=arm), step, current); rows[arm]['solve_position'] = position
    for arm in NAMES:
        atomic_json(out / arm / f'result_{step:05d}.json', rows[arm])
        try: log(runs[arm], rows[arm])
        except Exception as exc: print('WANDB_LOG_ERROR', type(exc).__name__, flush=True)
    for frame in [f for f in history if f < step - 4]: del history[frame]
    print('STEP', step, *[f"{arm} {rows[arm]['cycles']}/{rows[arm]['ks_builds']}" for arm in NAMES], flush=True)

for run in runs.values(): run.finish()
print('SEGMENT_COMPLETE', a.end, flush=True)
